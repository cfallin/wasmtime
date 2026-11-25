//! Recording core object construction. Modules are recorded as the checksums of their
//! Wasm bytecode, and host functions as their signatures.

use super::*;
use crate::{Global, HeapType, Instance, Module, Val, ValType};
use objects::{EntityId, GlobalId, MemoryId, TableId};
use wasmtime_environ::packed_option::ReservedValue;
use wasmtime_environ::{
    DefinedGlobalIndex, DefinedMemoryIndex, DefinedTableIndex, EngineOrModuleTypeIndex,
    EntityIndex, TypeIndex, VMSharedTypeIndex,
};

/// The type at `index` in a module's type section.
pub(super) fn module_type(module: &Module, index: TypeIndex) -> Option<VMSharedTypeIndex> {
    match *module.env_module().types.get(index)? {
        EngineOrModuleTypeIndex::Engine(index) => Some(index),
        EngineOrModuleTypeIndex::Module(index) => module.signatures().shared_type(index),
        EngineOrModuleTypeIndex::RecGroup(_) => None,
    }
}

impl Session {
    /// Records a type's definition if it is a reference to a concrete type that
    /// has not been recorded.
    fn record_type(&mut self, ty: &ValType) -> Result<()> {
        let ValType::Ref(ty) = ty else {
            return Ok(());
        };
        let ty = ty.heap_type();
        let target = match ty {
            HeapType::ConcreteFunc(t) => t.type_index(),
            HeapType::ConcreteStruct(t) => t.type_index(),
            HeapType::ConcreteArray(t) => t.type_index(),
            _ => return Ok(()),
        };
        if self.objects.find_type(ty).is_ok() {
            return Ok(());
        }
        let found = self.objects.modules.iter().find_map(|(module_id, module)| {
            let mut indices = module.env_module().types.keys();
            let index = indices.find(|index| module_type(module, *index) == Some(target))?;
            Some((module_id, index))
        });
        let Some((module_id, index)) = found else {
            bail!("record/replay does not support types that are not in a module")
        };
        let id = self.objects.types.push(ty.clone())?;
        self.record(Tag::Type, |w, _| {
            w.encode(&id)?;
            w.encode(&module_id)?;
            w.u32(index.as_u32())
        })
    }

    /// The ID of a function that a host import or reference introduces,
    /// defining it as the next host function if it is a host function that
    /// has not been registered yet.
    pub(super) fn import_func(&mut self, store: &StoreOpaque, func: Func) -> Result<FuncId> {
        if let Some(id) = self.objects.lookup_func(store, func) {
            return Ok(id);
        }
        let n = self.objects.add_host_func(store, func)?;
        let ty = func.load_ty(store);
        for ty in ty.params().chain(ty.results()) {
            self.record_type(&ty)?;
        }
        self.record(Tag::Host, |w, refs| {
            w.u32(n)?;
            w.encode(&codec::FuncTypeKind::Inline)?;
            w.val_types(ty.params(), refs.objects)?;
            w.val_types(ty.results(), refs.objects)
        })?;
        Ok(FuncId::Host(n))
    }

    /// The ID of a global that a host import introduces, defining it as the
    /// next host global if it has not been registered yet.
    fn import_global(&mut self, store: &mut StoreOpaque, global: Global) -> Result<GlobalId> {
        if let Some(id) = self.objects.find_global(store, global) {
            return Ok(id);
        }
        let ty = global._ty(store);
        let kind = Kind::new(ty.content());
        ensure!(
            kind != Kind::Unsupported,
            "record/replay does not support globals of continuation references"
        );
        self.record_type(ty.content())?;
        let value = global._get(store);
        // Host globals are only recorded at their creation, when they can't
        // yet refer to objects that the guest has seen.
        if let Val::AnyRef(Some(_)) | Val::ExternRef(Some(_)) | Val::ExnRef(Some(_)) = value {
            bail!("record/replay does not support host globals that refer to GC objects");
        }
        self.import_refs(store, core::slice::from_ref(&value))?;
        let n = self.objects.add_host_global(store, global)?;
        self.record(Tag::Global, |w, refs| {
            w.u32(n)?;
            w.val_type(ty.content(), refs.objects)?;
            w.bool(ty.mutability() == crate::Mutability::Var)?;
            w.value(&value, store, refs)
        })?;
        Ok(EntityId::Host(n))
    }

    /// Records the construction of `instance` from `module`: the checksum of
    /// the module's bytecode, the first time it is instantiated, and the
    /// instance's imports.
    fn record_instance(
        &mut self,
        store: &mut StoreOpaque,
        instance: Instance,
        module: &Module,
    ) -> Result<()> {
        let module_id = match self
            .objects
            .modules
            .iter()
            .find(|(_, m)| Module::same(m, module))
        {
            Some((id, _)) => id,
            None => {
                let id = self.objects.modules.push(module.clone())?;
                self.record(Tag::Module, |w, _| {
                    w.encode(&id)?;
                    w.encode(&**module.checksum())?;
                    let compiled = module.compiled_module();
                    if compiled.generated() {
                        // Recording engines keep the bytecode of the modules
                        // that Wasmtime generated.
                        let Some(wasm) = compiled.bytecode() else {
                            crate::bail_bug!("generated module without its bytecode");
                        };
                        w.encode(&codec::ModuleSource::Embedded)?;
                        w.blob(|w| w.bytes(wasm))
                    } else {
                        w.encode(&codec::ModuleSource::Provided)
                    }
                })?;
                id
            }
        };
        // Register the imports first, which may record their definitions.
        let mut imports = TryVec::new();
        for initializer in &module.env_module().initializers {
            let wasmtime_environ::Initializer::Import { index: ty, .. } = *initializer;
            imports.push(match ty {
                EntityIndex::Function(index) => {
                    let store_id = store.id();
                    let (inst, registry) = instance.id.get_mut_and_module_registry(store);
                    // SAFETY: the new instance and its imports belong to store.
                    let func = unsafe { inst.get_exported_func(registry, store_id, index) };
                    Import::Func(self.import_func(store, func)?)
                }
                EntityIndex::Memory(index) => {
                    let memory = store[instance.id]
                        .get_exported_memory(store.id(), index)
                        .unshared()
                        .ok_or_else(|| format_err!("shared memory import in recording"))?;
                    Import::Memory(
                        self.objects
                            .find_memory(store, memory)
                            .ok_or_else(|| format_err!("unregistered imported memory"))?,
                    )
                }
                EntityIndex::Table(index) => {
                    let table = store[instance.id].get_exported_table(store.id(), index);
                    Import::Table(
                        self.objects
                            .find_table(store, table)
                            .ok_or_else(|| format_err!("unregistered imported table"))?,
                    )
                }
                EntityIndex::Global(index) => {
                    let global = store[instance.id].get_exported_global(store.id(), index);
                    Import::Global(self.import_global(store, global)?)
                }
                EntityIndex::Tag(_) => bail!("record/replay does not support importing tags"),
            })?;
        }
        // The instance's ID, which `Objects::register_instance` assigns next.
        let id = self.objects.instances.next_key();
        self.record(Tag::Instance, |w, _| {
            w.encode(&id)?;
            w.encode(&module_id)?;
            imports.iter().try_for_each(|import| match import {
                Import::Func(id) => w.encode(id),
                Import::Memory(id) => w.encode(id),
                Import::Table(id) => w.encode(id),
                Import::Global(id) => w.encode(id),
            })
        })
    }
}

/// The ID of an instance's import.
enum Import {
    Func(FuncId),
    Memory(MemoryId),
    Table(TableId),
    Global(GlobalId),
}

impl StoreOpaque {
    // Detach metadata while enumerating runtime objects; no guest code or
    // embedder callbacks run in these closures. Always restore it on error.
    fn rr_register(&mut self, f: impl FnOnce(&mut Self, &mut Session) -> Result<()>) -> Result<()> {
        if !self.rr.active() {
            return Ok(());
        }
        self.rr_flush()?;
        let mut session = self.rr.session.take().unwrap();
        let result = f(self, &mut session);
        if let Err(e) = &result {
            session.fail_because("failed to record object construction", e);
        }
        self.rr.session = Some(session);
        result
    }

    pub(crate) fn rr_created_global(&mut self, global: Global) -> Result<()> {
        self.rr_register(|store, session| {
            session.import_global(store, global)?;
            Ok(())
        })
    }

    pub(crate) fn rr_created_memory(&mut self, memory: Memory) -> Result<()> {
        self.rr_register(|store, session| {
            let ty = memory.wasmtime_ty(store);
            let n = session.objects.add_host_memory(store, memory)?;
            session.record(Tag::Memory, |w, _| {
                w.u32(n)?;
                w.bool(ty.idx_type == wasmtime_environ::IndexType::I64)?;
                w.u8(ty.page_size_log2)?;
                w.limits(ty.limits.min, ty.limits.max)
            })
        })
    }

    pub(crate) fn rr_created_table(&mut self, table: crate::Table, init: crate::Ref) -> Result<()> {
        self.rr_register(|store, session| {
            let ty = table.ty_(store);
            let element = ValType::Ref(ty.element().clone());
            session.record_type(&element)?;
            // Host tables are only recorded at their creation, when they can't
            // yet refer to objects that the guest has seen.
            let init = match init {
                crate::Ref::Func(func) => func,
                init if init.is_null() => None,
                _ => bail!("record/replay does not support host tables that refer to GC objects"),
            };
            let init = init
                .map(|func| session.import_func(store, func))
                .transpose()?;
            let n = session.objects.add_host_table(store, table)?;
            session.record(Tag::Table, |w, refs| {
                w.u32(n)?;
                w.val_type(&element, refs.objects)?;
                w.bool(ty.is_64())?;
                w.limits(ty.minimum(), ty.maximum())?;
                w.encode(&init)
            })
        })
    }

    pub(crate) fn rr_created_instance(
        &mut self,
        instance: Instance,
        module: &Module,
    ) -> Result<()> {
        self.rr_register(|store, session| {
            if matches!(session.mode, Mode::Recording(_)) {
                session.record_instance(store, instance, module)?;
            }
            session.objects.register_instance(store, instance)?;
            Ok(())
        })
    }
}

impl Objects {
    /// Registers a new instance and the objects that it defines, which are
    /// identified by the instance and their defined indices.
    ///
    /// Only functions that have a `VMFuncRef` are registered, which every
    /// function that can cross the record/replay boundary has, and their IDs
    /// do not depend on which other functions have one.
    fn register_instance(&mut self, store: &mut StoreOpaque, instance: Instance) -> Result<()> {
        let recorded = self.instances.push(instance)?;
        let id = instance.id;
        let mut functions = TryVec::new();
        let module = store[id].env_module();
        for (index, _) in module
            .functions
            .iter()
            .filter(|(_, f)| !f.func_ref.is_reserved_value())
        {
            if let Some(defined) = module.defined_func_index(index) {
                functions.push((index, defined))?;
            }
        }
        for (index, defined) in functions {
            let store_id = store.id();
            let (inst, registry) = id.get_mut_and_module_registry(store);
            // SAFETY: this instance belongs to store.
            let func = unsafe { inst.get_exported_func(registry, store_id, index) };
            self.add_func(store, func, FuncId::Defined(recorded, defined))?;
        }
        if let Some(startup) = instance.startup_func(store) {
            self.add_func(store, startup, FuncId::Startup(recorded))?;
        }
        for i in 0..store[id].env_module().num_defined_memories() {
            let index = DefinedMemoryIndex::from_u32(u32::try_from(i)?);
            // SAFETY: shared memories have been rejected before allocation.
            let memory = unsafe { Memory::from_raw(id, index) };
            let key = memory.hash_key(store);
            self.memories
                .add(EntityId::Defined(recorded, index), key, memory)?;
        }
        for i in 0..store[id].env_module().num_defined_tables() {
            let index = DefinedTableIndex::from_u32(u32::try_from(i)?);
            let table = crate::Table::from_raw(id, index);
            let key = table.hash_key(store);
            self.tables
                .add(EntityId::Defined(recorded, index), key, table)?;
        }
        for i in 0..store[id].env_module().num_defined_globals() {
            let index = DefinedGlobalIndex::from_u32(u32::try_from(i)?);
            let global = Global::new_instance(store, id.instance(), index);
            let key = global.hash_key(store);
            self.globals
                .add(EntityId::Defined(recorded, index), key, global)?;
        }
        Ok(())
    }
}
