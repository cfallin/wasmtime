//! Replaying core object construction. Host functions become stubs. (Modules
//! are compiled by the replay, which can also preload them.)

use super::super::*;
use super::Trampolines;
use crate::{
    ArrayType, Extern, FuncType, Global, GlobalType, HeapType, Instance, MemoryType, Module,
    Mutability, Ref, StoreContextMut, StructType, Table, TableType, ValType,
};
use objects::{EntityId, GlobalId, MemoryId, RecordedInstance, RecordedModule, TableId};
use wasmtime_environ::{EntityIndex, Initializer, TypeIndex, VMSharedTypeIndex};

/// Replays records of object construction, each with the method for its tag.
pub(super) struct Init<'a> {
    pub store: StoreContextMut<'a, ()>,
    pub trampolines: &'a Trampolines,
}

impl Init<'_> {
    fn objects(&self) -> &Objects {
        self.store.0.rr_objects()
    }

    /// Replays a `HOST` record, creating a stub for the host function.
    pub fn host(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let n = body.u32()?;
        let codec::FuncTypeKind::Inline = body.decode()?;
        let params = body.val_types(self.objects())?;
        let results = body.val_types(self.objects())?;
        body.end()?;
        check_id(FuncId::Host(n), self.objects().next_host())?;
        let ty = FuncType::try_new(self.store.engine(), params, results)?;
        let func = self.trampolines.host_stub(self.store.0, ty)?;
        self.store
            .0
            .rr_with_session(|store, session| session.objects.add_host_func(store, func))?;
        Ok(())
    }

    /// Replays a `TYPE` record.
    pub fn ty(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let id = body.decode()?;
        let module: RecordedModule = body.decode()?;
        let index = TypeIndex::from_u32(body.u32()?);
        body.end()?;
        check_id(id, self.objects().types.next_key())?;
        let ty = self
            .objects()
            .modules
            .get(module)
            .and_then(|module| super::super::init::module_type(module, index))
            .and_then(|index| heap_type(self.store.engine(), index))
            .ok_or_else(|| format_err!("invalid type in trace"))?;
        self.store.0.rr_session().objects.types.push(ty)?;
        Ok(())
    }

    /// Replays a `GLOBAL` record.
    pub fn global(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let (n, ty, value) = self.global_record(body)?;
        check_id(EntityId::Host(n), self.objects().globals.next_host())?;
        // `Global::new` registers the global, as it did when recorded.
        Global::new(&mut self.store, ty, value)?;
        Ok(())
    }

    /// Replays a `GLOBAL` record of a global that already exists, as replay
    /// was rewound to before its creation, by setting its initial value again.
    /// This does what creating it did to the GC heap, which a checkpoint from
    /// before then did not include.
    pub fn global_again(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let (n, _, value) = self.global_record(body)?;
        let global = self.objects().globals.get_recorded(EntityId::Host(n))?;
        // SAFETY: the value has the global's type, as when it was created, and
        // this initializes the global again.
        unsafe { global.set_unchecked(self.store.0, &value) }
    }

    /// Reads a `GLOBAL` record: the global's `n`, type, and initial value.
    fn global_record(&mut self, body: &mut Reader<'_>) -> Result<(u32, GlobalType, Val)> {
        let n = body.u32()?;
        let ty = body.val_type(self.objects())?;
        let mutability = if body.bool()? {
            Mutability::Var
        } else {
            Mutability::Const
        };
        let value = body.value(&ty, self.store.0)?;
        body.end()?;
        Ok((n, GlobalType::new(ty, mutability), value))
    }

    /// Replays a `MEMORY` record.
    pub fn memory(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let n = body.u32()?;
        let memory64 = body.bool()?;
        let page_size_log2 = body.u8()?;
        let (min, max) = body.limits()?;
        body.end()?;
        check_id(EntityId::Host(n), self.objects().memories.next_host())?;
        let ty = MemoryType::builder()
            .memory64(memory64)
            .min(min)
            .max(max)
            .page_size_log2(page_size_log2)
            .build()?;
        // `Memory::new` registers the memory, as it did when recorded.
        Memory::new(&mut self.store, ty)?;
        Ok(())
    }

    /// Replays a `TABLE` record.
    pub fn table(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let n = body.u32()?;
        let ValType::Ref(element) = body.val_type(self.objects())? else {
            bail!("invalid table type in trace");
        };
        let table64 = body.bool()?;
        let (min, max) = body.limits()?;
        let init = match self.objects().decode_ref(body.decode()?)? {
            Some(func) => Ref::Func(Some(func)),
            None => Ref::null(element.heap_type()),
        };
        body.end()?;
        check_id(EntityId::Host(n), self.objects().tables.next_host())?;
        let ty = if table64 {
            TableType::new64(element, min, max)?
        } else {
            TableType::new(
                element,
                u32::try_from(min)?,
                max.map(u32::try_from).transpose()?,
            )?
        };
        // `Table::new` registers the table, as it did when recorded.
        Table::new(&mut self.store, ty, init)?;
        Ok(())
    }

    /// Replays an `INSTANCE` record, returning the instance and the ID of its
    /// startup function, if it needs startup, which a separate activation
    /// runs.
    pub fn instance(&mut self, body: &mut Reader<'_>) -> Result<(Instance, Option<FuncId>)> {
        let id: RecordedInstance = body.decode()?;
        check_id(id, self.objects().instances.next_key())?;
        let objects = self.objects();
        let module = objects
            .modules
            .get(body.decode()?)
            .ok_or_else(|| format_err!("invalid module ID in trace"))?
            .clone();
        let mut imports = TryVec::new();
        for initializer in &module.env_module().initializers {
            let Initializer::Import { index, .. } = *initializer;
            imports.push(match index {
                EntityIndex::Function(_) => Extern::Func(objects.referable_func(body.decode()?)?),
                EntityIndex::Memory(_) => {
                    Extern::Memory(objects.memories.get_recorded(body.decode::<MemoryId>()?)?)
                }
                EntityIndex::Table(_) => {
                    Extern::Table(objects.tables.get_recorded(body.decode::<TableId>()?)?)
                }
                EntityIndex::Global(_) => {
                    Extern::Global(objects.globals.get_recorded(body.decode::<GlobalId>()?)?)
                }
                EntityIndex::Tag(_) => bail!("unsupported import in trace"),
            })?;
        }
        body.end()?;
        // This registers the instance, as when it was recorded. Its startup is
        // recorded as a call, which is replayed as any other.
        let (instance, needs_startup) =
            Instance::new_unstarted(&mut self.store, &module, &imports)?;
        Ok((instance, needs_startup.then_some(FuncId::Startup(id))))
    }
}

/// The concrete type with the given index.
fn heap_type(engine: &Engine, index: VMSharedTypeIndex) -> Option<HeapType> {
    FuncType::from_shared_type_index(engine, index)
        .map(HeapType::ConcreteFunc)
        .or_else(|| StructType::from_shared_type_index(engine, index).map(HeapType::ConcreteStruct))
        .or_else(|| ArrayType::from_shared_type_index(engine, index).map(HeapType::ConcreteArray))
}

fn check_id<T: PartialEq>(recorded: T, actual: T) -> Result<()> {
    ensure!(recorded == actual, "invalid object ID in trace");
    Ok(())
}

#[cfg(any(feature = "cranelift", feature = "winch"))]
pub(super) fn compile_module(engine: &Engine, wasm: &[u8]) -> Result<Module> {
    Module::from_binary(engine, wasm)
}

#[cfg(not(any(feature = "cranelift", feature = "winch")))]
pub(super) fn compile_module(_engine: &Engine, _wasm: &[u8]) -> Result<Module> {
    bail!("replay requires a compiler")
}
