#![cfg(arc_try_new)]

use std::sync::Arc;
use wasmtime::component::{self, Component};
use wasmtime::error::OutOfMemory;
use wasmtime::rr::{OutputSink, ReplayStop, Replayer, Trace, record_output};
use wasmtime::{
    Caller, Config, Engine, Func, Global, GlobalType, Instance, Memory, MemoryType, Module,
    Mutability, Ref, RefType, Result, RrConfig, Store, Table, TableType, Val, ValType,
};
use wasmtime_fuzzing::oom::OomTest;

/// The configuration of the engines that record and replay.
fn config(mode: RrConfig) -> Config {
    let mut config = Config::new();
    config.concurrency_support(false);
    // Traps omit their backtraces, rather than fail, without memory for them.
    config.wasm_backtrace_max_frames(None);
    config.rr(Some(mode));
    config
}

/// Checks that replaying `trace`, whose modules are `wasm`, handles OOM. The
/// replayer is created, and the modules compiled, outside of the OOM test, as
/// compilation is not yet free of infallible allocation.
async fn replay(mut config: Config, trace: Trace, wasm: &[&str]) -> Result<()> {
    config.rr(Some(RrConfig::Replaying));
    let engine = Engine::new(&config)?;
    let trace = Arc::new(trace);
    OomTest::new()
        .allow_alloc_after_oom(true)
        .test_with_reuse_async(
            async || {
                let mut replayer = Replayer::new(&engine, trace.clone())?;
                for wasm in wasm {
                    replayer.add_bytecode(wasm.as_bytes())?;
                }
                replayer.preload_modules()?;
                Ok(replayer)
            },
            async |replayer: &mut Replayer| {
                loop {
                    match replayer.run().await? {
                        ReplayStop::Finished => return Ok(()),
                        _ => {}
                    }
                }
            },
            async |_| Ok(()),
        )
        .await
}

const EXECUTION: &str = r#"
    (module
        (import "" "f" (func $f (param i32) (result i32)))
        (memory (export "memory") 1)
        (func (export "run") (param i32) (result i32)
            (i32.store (i32.const 0) (local.get 0))
            (drop (memory.grow (i32.const 1)))
            (call $f (local.get 0))
        )
    )
"#;

fn record_execution_once(engine: &Engine, module: &Module) -> Result<Trace> {
    let mut store = Store::new_recording(engine, ())?;
    let f = Func::try_wrap(&mut store, |x: i32| x + 1)?;
    let instance = Instance::new(&mut store, module, &[f.into()])?;
    let memory = instance.get_memory(&mut store, "memory").unwrap();
    memory.write(&mut store, 4, &[1, 2, 3])?;
    let run = instance.get_typed_func::<i32, i32>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, 1)?, 2);
    store.finish_recording()
}

#[test]
fn record_execution() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, EXECUTION)?;

    // Errors from libcalls, such as recording a call, allocate traps, which
    // they fall back from if that fails.
    OomTest::new().allow_alloc_after_oom(true).test(|| {
        let _trace = record_execution_once(&engine, &module)?;
        Ok(())
    })
}

#[tokio::test]
async fn replay_execution() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, EXECUTION)?;
    let trace = record_execution_once(&engine, &module)?;
    replay(config(RrConfig::Recording), trace, &[EXECUTION]).await
}

/// A module whose `run` calls the host, which records output.
const PRINTING: &str = r#"
    (module
        (import "" "print" (func $print))
        (func (export "run") (call $print))
    )
"#;

/// Records output both directly and through a sink, in a host call.
fn record_printing(engine: &Engine, module: &Module) -> Result<Trace> {
    let mut store = Store::<Option<OutputSink>>::new_recording(engine, None)?;
    let sink = store.rr_output_sink(1)?;
    *store.data_mut() = Some(sink);
    let print = Func::try_wrap(&mut store, |mut caller: Caller<'_, Option<OutputSink>>| {
        caller.data().as_ref().unwrap().record(b"sunk");
        record_output(&mut caller, 0, b"direct")
    })?;
    let instance = Instance::new(&mut store, module, &[print.into()])?;
    let run = instance.get_typed_func::<(), ()>(&mut store, "run")?;
    run.call(&mut store, ())?;
    store.finish_recording()
}

#[test]
fn record_output_execution() -> Result<()> {
    let mut config = Config::new();
    config.concurrency_support(false);
    config.rr(Some(RrConfig::Recording));
    let engine = Engine::new(&config)?;
    let module = Module::new(&engine, PRINTING)?;

    OomTest::new().allow_alloc_after_oom(true).test(|| {
        let _trace = record_printing(&engine, &module)?;
        Ok(())
    })
}

#[tokio::test]
async fn replay_output() -> Result<()> {
    let mut config = Config::new();
    config.concurrency_support(false);
    config.rr(Some(RrConfig::Recording));
    // A trace of only output, as replaying modules compiles them, which is not
    // yet free of infallible allocation; for the same reason, the replayer,
    // which compiles trampolines, is created outside of the OOM test.
    let mut store = Store::new_recording(&Engine::new(&config)?, ())?;
    record_output(&mut store, 0, b"direct")?;
    store.rr_output_sink(1)?.record(b"sunk");
    let trace = Arc::new(store.finish_recording()?);
    config.rr(Some(RrConfig::Replaying));
    let engine = Engine::new(&config)?;

    OomTest::new()
        .test_with_reuse_async(
            async || Replayer::new(&engine, trace.clone()),
            async |replayer: &mut Replayer| {
                let mut outputs = 0;
                loop {
                    match replayer.run().await? {
                        ReplayStop::Finished => break,
                        ReplayStop::Output { .. } => outputs += 1,
                        stop => panic!("unexpected replay stop: {stop:?}"),
                    }
                }
                assert_eq!(outputs, 2);
                Ok(())
            },
            async |_| Ok(()),
        )
        .await
}

/// Host-created objects, references to functions, a host call back into the
/// guest, and a trap.
const OBJECTS: &str = r#"
    (module
        (import "" "g" (global $g (mut i32)))
        (import "" "m" (memory 1))
        (import "" "t" (table 2 funcref))
        (import "" "f" (func $f (param funcref) (result i32)))
        (func $double (export "double") (param i32) (result i32)
            (i32.mul (local.get 0) (i32.const 2)))
        (elem declare func $double)
        (func (export "run") (result i32)
            (global.set $g (i32.add (global.get $g) (i32.const 1)))
            (i32.store (i32.const 8) (global.get $g))
            (table.set (i32.const 1) (ref.func $double))
            (call $f (ref.func $double)))
        (func (export "trap") unreachable)
    )
"#;

fn record_objects_once(engine: &Engine, module: &Module) -> Result<Trace> {
    let mut store = Store::new_recording(engine, ())?;
    let g = Global::new(
        &mut store,
        GlobalType::new(ValType::I32, Mutability::Var),
        Val::I32(1),
    )?;
    let m = Memory::new(&mut store, MemoryType::new(1, None)?)?;
    let t = Table::new(
        &mut store,
        TableType::new(RefType::FUNCREF, 2, None)?,
        Ref::Func(None),
    )?;
    // Calls the function that it is passed, back in the guest.
    let f = Func::try_wrap(
        &mut store,
        |mut caller: Caller<'_, ()>, f: Option<Func>| -> Result<i32> {
            let f = f.unwrap().typed::<i32, i32>(&caller)?;
            f.call(&mut caller, 21)
        },
    )?;
    let instance = Instance::new(
        &mut store,
        module,
        &[g.into(), m.into(), t.into(), f.into()],
    )?;
    let run = instance.get_typed_func::<(), i32>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, ())?, 42);
    let trap = instance.get_typed_func::<(), ()>(&mut store, "trap")?;
    let err = trap.call(&mut store, ()).unwrap_err();
    if err.is::<OutOfMemory>() {
        return Err(err);
    }
    store.finish_recording()
}

#[test]
fn record_objects() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, OBJECTS)?;
    OomTest::new().allow_alloc_after_oom(true).test(|| {
        let _trace = record_objects_once(&engine, &module)?;
        Ok(())
    })
}

#[tokio::test]
async fn replay_objects() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, OBJECTS)?;
    let trace = record_objects_once(&engine, &module)?;
    replay(config(RrConfig::Recording), trace, &[OBJECTS]).await
}

/// A component that receives a string, which the host writes to its memory,
/// and passes its length to the host. (Lifting strings in the host is not yet
/// free of infallible allocation.)
const COMPONENT: &str = r#"
    (component
        (import "f" (func $f (param "x" u32) (result u32)))
        (core module $libc
            (memory (export "memory") 1)
            (global $next (mut i32) (i32.const 1024))
            (func (export "realloc") (param i32 i32 i32 i32) (result i32)
                (local $ret i32)
                (local.set $ret (global.get $next))
                (global.set $next (i32.add (global.get $next) (local.get 3)))
                (local.get $ret)))
        (core instance $libc (instantiate $libc))
        (core func $f (canon lower (func $f)))
        (core module $m
            (import "" "f" (func $f (param i32) (result i32)))
            (func (export "run") (param i32 i32) (result i32)
                (call $f (local.get 1))))
        (core instance $i (instantiate $m
            (with "" (instance (export "f" (func $f))))))
        (func (export "run") (param "s" string) (result u32)
            (canon lift (core func $i "run")
                (memory (core memory $libc "memory")) (realloc (core func $libc "realloc"))))
    )
"#;

fn record_component_once(engine: &Engine, component: &Component) -> Result<Trace> {
    let mut store = Store::new_recording(engine, ())?;
    let mut linker = component::Linker::<()>::new(engine);
    linker
        .root()
        .func_wrap("f", |_, (x,): (u32,)| Ok((x + 1,)))?;
    let instance = linker.instantiate(&mut store, component)?;
    let run = instance.get_typed_func::<(&str,), (u32,)>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, ("hello",))?, (6,));
    store.finish_recording()
}

#[test]
fn record_component() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let component = Component::new(&engine, COMPONENT)?;
    OomTest::new().allow_alloc_after_oom(true).test(|| {
        let _trace = record_component_once(&engine, &component)?;
        Ok(())
    })
}

#[tokio::test]
async fn replay_component() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let component = Component::new(&engine, COMPONENT)?;
    let trace = record_component_once(&engine, &component)?;
    replay(config(RrConfig::Recording), trace, &[COMPONENT]).await
}
