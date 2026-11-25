//! Recording concrete types.
//!
//! The identity of a type depends on its whole recursion group, so that is the
//! unit in which types are recorded, in the encoding of a `rectype` in the Wasm
//! binary format. The trace's types are the index space of types, so together
//! these records are a type section.

use super::*;
use crate::type_registry::RegisteredType;
use crate::{ContType, HeapType, ValType};
use wasmtime_environ::{
    EngineOrModuleTypeIndex, TypeTrace, VMSharedTypeIndex, WasmCompositeInnerType, WasmFieldType,
    WasmStorageType, WasmSubType,
};

impl Session {
    /// Records the definition of a concrete type that a value type refers to.
    pub(super) fn record_type(&mut self, ty: &ValType) -> Result<()> {
        match ty {
            ValType::Ref(ty) => self.record_heap_type(ty.heap_type()),
            _ => Ok(()),
        }
    }

    /// Records the recursion group of a concrete type, and all those that it
    /// refers to, if they have not been recorded.
    pub(super) fn record_heap_type(&mut self, ty: &HeapType) -> Result<()> {
        // Replay adds all types when it reaches the first.
        let (Some(ty), Mode::Recording(_)) = (ty.as_registered_type(), &self.mode) else {
            return Ok(());
        };
        // The guest chooses how deeply types refer to each other.
        let mut pending = TryVec::new();
        pending.push(ty.index())?;
        while let Some(&index) = pending.last() {
            if self.objects.has_type(index) {
                pending.pop();
                continue;
            }
            // Types keep those that they refer to alive.
            let ty = RegisteredType::try_root(ty.engine(), index)
                .ok_or_else(|| format_err!("unregistered type"))?;
            let group = ty.rec_group_types()?;
            let is_member = |index| group.iter().any(|(member, _)| *member == index);
            let pending_before = pending.len();
            for (_, ty) in &group {
                ty.trace(&mut |index| {
                    if let EngineOrModuleTypeIndex::Engine(index) = index
                        && !is_member(index)
                        && !self.objects.has_type(index)
                    {
                        pending.push(index)?;
                    }
                    Ok::<_, Error>(())
                })?;
            }
            // Groups come after those that they refer to.
            if pending.len() == pending_before {
                self.record_rec_group(ty.engine(), &group)?;
                pending.pop();
            }
        }
        Ok(())
    }

    fn record_rec_group(
        &mut self,
        engine: &Engine,
        group: &[(VMSharedTypeIndex, Arc<WasmSubType>)],
    ) -> Result<()> {
        for (index, _) in group {
            self.objects.add_type(heap_type(engine, *index)?)?;
        }
        self.record(Tag::Type, |w, refs| {
            if group.len() != 1 {
                w.u8(0x4e)?;
                w.leb128(u32::try_from(group.len())?)?;
            }
            group
                .iter()
                .try_for_each(|(_, ty)| sub_type(w, ty, refs.objects))
        })
    }
}

/// Writes a type in the encoding of a `subtype` in the Wasm binary format.
fn sub_type(w: &mut Writer<'_>, ty: &WasmSubType, objects: &Objects) -> Result<()> {
    ensure!(
        !ty.composite_type.shared,
        "record/replay does not support shared types"
    );
    if !ty.is_final || ty.supertype.is_some() {
        w.u8(if ty.is_final { 0x4f } else { 0x50 })?;
        match ty.supertype {
            Some(supertype) => {
                w.u8(1)?;
                w.leb128(objects.type_id(supertype)?.as_u32())?;
            }
            None => w.u8(0)?,
        }
    }
    match &ty.composite_type.inner {
        WasmCompositeInnerType::Func(ty) => {
            w.u8(0x60)?;
            for types in [ty.params(), ty.results()] {
                w.leb128(u32::try_from(types.len())?)?;
                for ty in types {
                    w.wasm_val_type(ty, objects)?;
                }
            }
        }
        WasmCompositeInnerType::Struct(ty) => {
            w.u8(0x5f)?;
            w.leb128(u32::try_from(ty.fields.len())?)?;
            for field in &ty.fields {
                field_type(w, field, objects)?;
            }
        }
        WasmCompositeInnerType::Array(ty) => {
            w.u8(0x5e)?;
            field_type(w, &ty.0, objects)?;
        }
        WasmCompositeInnerType::Cont(ty) => {
            w.u8(0x5d)?;
            w.signed_leb128(objects.type_id(ty.type_index())?.as_u32())?;
        }
        // Wasm has no such types.
        WasmCompositeInnerType::Exn(_) => bail!("exception type in recursion group"),
    }
    Ok(())
}

/// Writes a type in the encoding of a `fieldtype` in the Wasm binary format.
fn field_type(w: &mut Writer<'_>, ty: &WasmFieldType, objects: &Objects) -> Result<()> {
    match &ty.element_type {
        WasmStorageType::I8 => w.u8(0x78)?,
        WasmStorageType::I16 => w.u8(0x77)?,
        WasmStorageType::Val(ty) => w.wasm_val_type(ty, objects)?,
    }
    w.bool(ty.mutable)
}

fn heap_type(engine: &Engine, index: VMSharedTypeIndex) -> Result<HeapType> {
    use crate::{ArrayType, FuncType, StructType};
    FuncType::from_shared_type_index(engine, index)
        .map(HeapType::ConcreteFunc)
        .or_else(|| StructType::from_shared_type_index(engine, index).map(HeapType::ConcreteStruct))
        .or_else(|| ArrayType::from_shared_type_index(engine, index).map(HeapType::ConcreteArray))
        .or_else(|| ContType::from_shared_type_index(engine, index).map(HeapType::ConcreteCont))
        .ok_or_else(|| format_err!("unsupported type in record/replay"))
}

/// Reads all of the types in a trace.
#[cfg(any(feature = "cranelift", feature = "winch"))]
pub(super) fn read_types(engine: &Engine, trace: &[u8]) -> Result<TryVec<HeapType>> {
    use wasmtime_environ::{ModuleEnvironment, ModuleTypesBuilder, StaticModuleIndex};

    let mut types = TryVec::new();
    let mut count = 0;
    let mut reader = Reader::at(trace, codec::HEADER_LEN);
    // If the trace is malformed then replay fails when it gets there.
    while let Ok((tag, mut body)) = reader.record() {
        if tag == Tag::Type {
            types.extend_from_slice(body.rest())?;
            count += 1;
        }
    }
    let mut section = TryVec::new();
    Writer::new(&mut section).leb128(count)?;
    section.extend_from_slice(&types)?;
    let mut wasm = TryVec::new();
    let mut w = Writer::new(&mut wasm);
    w.bytes(b"\0asm\x01\0\0\0\x01")?;
    w.leb128(u32::try_from(section.len())?)?;
    w.bytes(&section)?;

    // This is a module, so it can be validated and its types registered as any
    // other's are. No code needs to be compiled for it.
    //
    // The host can create non-final function types regardless of the engine's
    // features.
    let features = engine.features() | wasmparser::WasmFeatures::GC;
    let mut parser = wasmparser::Parser::new(0);
    parser.set_features(features);
    let mut validator = wasmparser::Validator::new_with_features(features);
    let mut types = ModuleTypesBuilder::new(&validator);
    let module = StaticModuleIndex::from_u32(0);
    let mut module = ModuleEnvironment::new(engine.tunables(), &mut validator, &mut types, module)
        .translate(parser, &wasm)
        .context("invalid types in trace")?
        .module;
    let mut types = types.finish();
    ensure!(
        engine.gc_runtime().is_some() || types.wasm_types().all(|(_, ty)| ty.is_func()),
        "invalid types in trace"
    );
    // This keeps the types registered until the results do.
    let registered =
        engine.register_and_canonicalize_types(&mut types, core::iter::once(&mut module))?;
    let types = module.types.values().map(|ty| {
        let ty = match *ty {
            EngineOrModuleTypeIndex::Engine(index) => Some(index),
            EngineOrModuleTypeIndex::Module(index) => registered.shared_type(index),
            EngineOrModuleTypeIndex::RecGroup(_) => None,
        };
        heap_type(engine, ty.ok_or_else(|| format_err!("unregistered type"))?)
    });
    types.try_collect()
}

#[cfg(not(any(feature = "cranelift", feature = "winch")))]
pub(super) fn read_types(_engine: &Engine, _trace: &[u8]) -> Result<TryVec<HeapType>> {
    bail!("replay requires a compiler")
}
