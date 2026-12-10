#![cfg(arc_try_new)]

use std::sync::Arc;
use wasmtime::component::{self, Component};
use wasmtime::error::OutOfMemory;
use wasmtime::rr::{Checkpoint, OutputSink, ReplayStop, Replayer, Trace, record_output};
use wasmtime::{
    AnyRef, Caller, Collector, Config, Engine, ExternRef, Func, Global, GlobalType, Instance,
    Memory, MemoryType, Module, Mutability, OwnedRooted, Ref, RefType, Result, Rooted, RrConfig,
    Store, Table, TableType, ThrownException, Val, ValType,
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
async fn replay(config: Config, trace: Trace, wasm: &[&str]) -> Result<()> {
    replay_after(config, trace, wasm, 0).await
}

/// Like `replay`, also replaying the first `skip` outputs, which recordings
/// use to mark the end of what is not yet free of infallible allocation (such
/// as creating a GC heap), outside of the OOM test.
async fn replay_after(mut config: Config, trace: Trace, wasm: &[&str], skip: usize) -> Result<()> {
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
                for _ in 0..skip {
                    let stop = replayer.run().await?;
                    assert!(matches!(stop, ReplayStop::Output { .. }), "{stop:?}");
                }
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

/// Checks that recording handles OOM, from the store and instance that
/// `instantiate` creates outside of the OOM test, as creating a GC heap is not
/// yet free of infallible allocation, through what `run` does in the test.
/// `instantiate` records output once it is done, so that replay can do the
/// same with `replay_after`.
fn record_after<C>(
    instantiate: impl Fn() -> Result<C>,
    run: impl Fn(&mut C) -> Result<()>,
) -> Result<()> {
    OomTest::new()
        .allow_alloc_after_oom(true)
        .test_with_reuse(instantiate, run, |_| Ok(()))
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

/// The configuration of the engines that record and replay programs that use
/// GC and exceptions.
fn gc_config(mode: RrConfig) -> Config {
    let mut config = config(mode);
    config
        .wasm_gc(true)
        .wasm_function_references(true)
        .wasm_exceptions(true)
        .collector(Collector::DeferredReferenceCounting);
    config
}

/// GC references and exceptions that cross the boundary.
const GC: &str = r#"
    (module
        (type $s (struct (field (mut i32))))
        (import "" "f" (func $f (param anyref externref) (result anyref)))
        (tag $e (param i32))
        (func (export "run") (param externref) (result i32)
            (struct.get $s 0
                (ref.cast (ref $s)
                    (call $f (struct.new $s (i32.const 41)) (local.get 0)))))
        (func (export "i31") (result anyref) (ref.i31 (i32.const 7)))
        (func (export "throw") (param i32) (throw $e (local.get 0)))
    )
"#;

/// A recording store with an instance of `GC`, and an `externref` that the
/// host created.
type GcContext = (Store<()>, Instance, OwnedRooted<ExternRef>);

/// Creates a recording store with an instance of `GC`, and its GC heap and an
/// `externref` (neither of which are yet free of infallible allocation).
fn instantiate_gc(engine: &Engine, module: &Module) -> Result<GcContext> {
    let mut store = Store::new_recording(engine, ())?;
    // Returns the object that it is passed.
    let f = Func::try_wrap(
        &mut store,
        |_: Caller<'_, ()>, any: Option<Rooted<AnyRef>>, _: Option<Rooted<ExternRef>>| any,
    )?;
    let instance = Instance::new(&mut store, module, &[f.into()])?;
    let externref = ExternRef::new(&mut store, 1_u32)?.to_owned_rooted(&mut store)?;
    record_output(&mut store, 0, b"instantiated")?;
    Ok((store, instance, externref))
}

/// Runs `GC` in `instantiate_gc`'s store, and finishes the recording.
fn run_gc((store, instance, externref): &mut GcContext) -> Result<Trace> {
    let run = instance.get_typed_func::<Option<Rooted<ExternRef>>, i32>(&mut *store, "run")?;
    let externref = externref.to_rooted(&mut *store);
    assert_eq!(run.call(&mut *store, Some(externref))?, 41);
    let i31 = instance.get_typed_func::<(), Option<Rooted<AnyRef>>>(&mut *store, "i31")?;
    assert!(i31.call(&mut *store, ())?.is_some());
    let throw = instance.get_typed_func::<i32, ()>(&mut *store, "throw")?;
    let err = throw.call(&mut *store, 3).unwrap_err();
    if !err.is::<ThrownException>() {
        return Err(err);
    }
    store.finish_recording()
}

#[test]
fn record_gc() -> Result<()> {
    let engine = Engine::new(&gc_config(RrConfig::Recording))?;
    let module = Module::new(&engine, GC)?;
    record_after(|| instantiate_gc(&engine, &module), |c| run_gc(c).map(drop))
}

#[tokio::test]
async fn replay_gc() -> Result<()> {
    let engine = Engine::new(&gc_config(RrConfig::Recording))?;
    let module = Module::new(&engine, GC)?;
    let trace = run_gc(&mut instantiate_gc(&engine, &module)?)?;
    replay_after(gc_config(RrConfig::Recording), trace, &[GC], 1).await
}

/// The host's writes to globals and tables.
const MUTATION: &str = r#"
    (module
        (import "" "g" (global $g (mut i32)))
        (import "" "t" (table 1 funcref))
        (type $f (func (result i32)))
        (func (export "f") (result i32) (i32.const 40))
        (func (export "run") (result i32)
            (i32.add
                (global.get $g)
                (call_indirect (type $f) (i32.const 3))))
    )
"#;

fn record_mutation_once(engine: &Engine, module: &Module) -> Result<Trace> {
    let mut store = Store::new_recording(engine, ())?;
    let g = Global::new(
        &mut store,
        GlobalType::new(ValType::I32, Mutability::Var),
        Val::I32(0),
    )?;
    let t = Table::new(
        &mut store,
        TableType::new(RefType::FUNCREF, 1, None)?,
        Ref::Func(None),
    )?;
    let instance = Instance::new(&mut store, module, &[g.into(), t.into()])?;
    let f = instance.get_func(&mut store, "f").unwrap();
    g.set(&mut store, Val::I32(2))?;
    t.grow(&mut store, 3, Ref::Func(None))?;
    t.set(&mut store, 0, Ref::Func(Some(f)))?;
    t.fill(&mut store, 1, Ref::Func(Some(f)), 1)?;
    Table::copy(&mut store, &t, 3, &t, 0, 1)?;
    let run = instance.get_typed_func::<(), i32>(&mut store, "run")?;
    assert_eq!(run.call(&mut store, ())?, 42);
    store.finish_recording()
}

#[test]
fn record_mutation() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, MUTATION)?;
    OomTest::new().allow_alloc_after_oom(true).test(|| {
        let _trace = record_mutation_once(&engine, &module)?;
        Ok(())
    })
}

#[tokio::test]
async fn replay_mutation() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, MUTATION)?;
    let trace = record_mutation_once(&engine, &module)?;
    replay(config(RrConfig::Recording), trace, &[MUTATION]).await
}

/// Creates the store's GC heap, which is not yet free of infallible
/// allocation, outside of the OOM test.
const GC_HEAP: &str = r#"
    (module
        (type $t (struct))
        (global anyref (struct.new $t)))
"#;

/// Types in recursion groups, which the host uses before instantiating the
/// module that defines them.
const TYPES: &str = r#"
    (module
        (rec
            (type $a (struct (field i32) (field (ref null $b))))
            (type $b (struct (field (ref null $a)))))
        (type $f (func (param (ref null $a)) (result i32)))
        (import "" "g" (global $g (mut (ref null $a))))
        (import "" "f" (func $f (type $f)))
        (func (export "run") (result i32) (call $f (global.get $g))))
"#;

/// Creates a recording store, with its GC heap.
fn new_gc_store(engine: &Engine) -> Result<Store<()>> {
    let mut store = Store::new_recording(engine, ())?;
    let module = Module::new(engine, GC_HEAP)?;
    Instance::new(&mut store, &module, &[])?;
    record_output(&mut store, 0, b"GC heap created")?;
    Ok(store)
}

fn run_types(store: &mut Store<()>, module: &Module) -> Result<Trace> {
    let import = |name: &str| module.imports().find(|i| i.name() == name).unwrap().ty();
    let g_ty = import("g").unwrap_global().clone();
    let f_ty = import("f").unwrap_func().clone();
    let g = Global::new(&mut *store, g_ty, Val::AnyRef(None))?;
    let f = Func::try_new(&mut *store, f_ty, |_, _, results| {
        results[0] = Val::I32(7);
        Ok(())
    })?;
    let instance = Instance::new(&mut *store, module, &[g.into(), f.into()])?;
    let run = instance.get_typed_func::<(), i32>(&mut *store, "run")?;
    assert_eq!(run.call(&mut *store, ())?, 7);
    store.finish_recording()
}

#[test]
fn record_types() -> Result<()> {
    let engine = Engine::new(&gc_config(RrConfig::Recording))?;
    let module = Module::new(&engine, TYPES)?;
    record_after(
        || new_gc_store(&engine),
        |store| run_types(store, &module).map(drop),
    )
}

#[tokio::test]
async fn replay_types() -> Result<()> {
    let engine = Engine::new(&gc_config(RrConfig::Recording))?;
    let module = Module::new(&engine, TYPES)?;
    let trace = run_types(&mut new_gc_store(&engine)?, &module)?;
    replay_after(gc_config(RrConfig::Recording), trace, &[GC_HEAP, TYPES], 1).await
}

/// A guest that writes memory and grows, around host calls that record output,
/// at which replay stops.
const CHECKPOINTS: &str = r#"
    (module
        (import "" "f" (func $f (param i32)))
        (memory (export "memory") 1)
        (table 1 funcref)
        (global $count (mut i32) (i32.const 0))
        (func (export "run")
            (global.set $count (i32.add (global.get $count) (i32.const 1)))
            (i32.store (i32.const 100) (global.get $count))
            (call $f (global.get $count))
            (drop (memory.grow (i32.const 1)))
            (drop (table.grow (ref.null func) (i32.const 1)))
            (i32.store (i32.const 70000) (global.get $count))
            (call $f (global.get $count)))
    )
"#;

fn record_checkpoints_once(engine: &Engine, module: &Module) -> Result<Trace> {
    let mut store = Store::new_recording(engine, ())?;
    let f = Func::try_wrap(&mut store, |mut caller: Caller<'_, ()>, x: i32| {
        record_output(&mut caller, 0, &x.to_le_bytes())
    })?;
    let instance = Instance::new(&mut store, module, &[f.into()])?;
    let run = instance.get_typed_func::<(), ()>(&mut store, "run")?;
    run.call(&mut store, ())?;
    run.call(&mut store, ())?;
    store.finish_recording()
}

/// Replays the rest of a trace, returning the number of outputs it reaches.
async fn replay_rest(replayer: &mut Replayer) -> Result<usize> {
    let mut outputs = 0;
    loop {
        match replayer.run().await? {
            ReplayStop::Finished => return Ok(outputs),
            ReplayStop::Output { .. } => outputs += 1,
            stop => panic!("unexpected replay stop: {stop:?}"),
        }
    }
}

#[tokio::test]
async fn replay_checkpoints() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, CHECKPOINTS)?;
    let trace = Arc::new(record_checkpoints_once(&engine, &module)?);
    let engine = Engine::new(&config(RrConfig::Replaying))?;
    OomTest::new()
        .allow_alloc_after_oom(true)
        .test_with_reuse_async(
            // The first checkpoint creates the GC heap, which is not yet free of
            // infallible allocation.
            async || {
                let mut replayer = Replayer::new(&engine, trace.clone())?;
                replayer.add_bytecode(CHECKPOINTS.as_bytes())?;
                replayer.preload_modules()?;
                let initial = replayer.checkpoint()?;
                Ok((replayer, initial))
            },
            async |(replayer, initial): &mut (Replayer, Checkpoint)| {
                // Checkpoint at the second output, with the guest in a host
                // call after it grew.
                let mut middle = None;
                let mut outputs = 0;
                loop {
                    match replayer.run().await? {
                        ReplayStop::Finished => break,
                        ReplayStop::Output { .. } => {
                            outputs += 1;
                            if outputs == 2 {
                                middle = Some(replayer.checkpoint()?);
                            }
                        }
                        stop => panic!("unexpected replay stop: {stop:?}"),
                    }
                }
                assert_eq!(outputs, 4);
                replayer.restore(middle.as_ref().unwrap())?;
                assert_eq!(replay_rest(replayer).await?, 2);
                replayer.restore(initial)?;
                assert_eq!(replay_rest(replayer).await?, 4);
                Ok(())
            },
            async |_| Ok(()),
        )
        .await
}

#[tokio::test]
async fn replay_reverse() -> Result<()> {
    let engine = Engine::new(&config(RrConfig::Recording))?;
    let module = Module::new(&engine, CHECKPOINTS)?;
    let trace = Arc::new(record_checkpoints_once(&engine, &module)?);
    let mut config = config(RrConfig::Replaying);
    config.guest_debug(true);
    let engine = Engine::new(&config)?;
    OomTest::new()
        .allow_alloc_after_oom(true)
        .test_with_reuse_async(
            // Enabling reverse execution creates the GC heap and edits
            // breakpoints, which are not yet free of infallible allocation.
            async || {
                let mut replayer = Replayer::new(&engine, trace.clone())?;
                replayer.add_bytecode(CHECKPOINTS.as_bytes())?;
                replayer.preload_modules()?;
                replayer.enable_reverse_execution(1000)?;
                Ok(replayer)
            },
            async |replayer: &mut Replayer| {
                assert_eq!(replay_rest(replayer).await?, 4);
                // Each of these replays from a snapshot, so this test is kept
                // short.
                assert_eq!(replayer.reverse_step().await?, ReplayStop::Breakpoint);
                assert_eq!(replayer.reverse_continue().await?, ReplayStop::Beginning);
                Ok(())
            },
            async |_| Ok(()),
        )
        .await
}
