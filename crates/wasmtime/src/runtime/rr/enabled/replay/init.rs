//! Replaying core object construction. Host functions become stubs. (Modules
//! are compiled by the replay, which can also preload them.)

use super::super::*;
use super::Trampolines;
use crate::{
    ArrayType, Extern, Finality, FuncType, Global, GlobalType, HeapType, Instance, MemoryType,
    Module, Mutability, StoreContextMut, StructType, Table, TableType, Tag, TagType, Val, ValType,
};
use objects::{
    EntityId, GlobalId, MemoryId, RecordedInstance, RecordedModule, RecordedType, TableId, TagId,
};
use wasmtime_environ::{EntityIndex, Initializer, TypeIndex, VMSharedTypeIndex};

/// Replays records of object construction, each with the method for its tag.
pub(super) struct Init<'a> {
    pub store: StoreContextMut<'a, ()>,
    pub trampolines: &'a Trampolines,
}

impl Init<'_> {
    /// Runs `f` in a scope for the GC references that it roots.
    fn rooting<R>(
        &mut self,
        f: impl FnOnce(&mut StoreContextMut<'_, ()>) -> Result<R>,
    ) -> Result<R> {
        let scope = self.store.0.enter_gc_lifo_scope();
        let result = f(&mut self.store);
        self.store.0.exit_gc_lifo_scope(scope);
        result
    }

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
        check_id(id, self.objects().types.next_key())?;
        let ty = replay_type(self.store.0, body)?;
        body.end()?;
        self.store.0.rr_session().objects.types.push(ty)?;
        Ok(())
    }

    /// Replays a `TAG` record.
    pub fn tag(&mut self, body: &mut Reader<'_>) -> Result<()> {
        let n = body.u32()?;
        let ty: RecordedType = body.decode()?;
        body.end()?;
        let objects = self.objects();
        check_id(EntityId::Host(n), objects.tags.next_host())?;
        let Some(HeapType::ConcreteFunc(ty)) = objects.types.get(ty).cloned() else {
            bail!("invalid tag type in trace");
        };
        ensure!(ty.results().len() == 0, "invalid tag type in trace");
        // `Tag::new` registers the tag, as it did when recorded.
        Tag::new(&mut self.store, &TagType::new(ty))?;
        Ok(())
    }

    /// Replays a `GLOBAL` record.
    ///
    /// If the global already `exists`, as replay was rewound to before its
    /// creation, this sets its initial value again instead (see `checkpoint`).
    /// This does what creating the global did to the GC heap, which a
    /// checkpoint from before then did not include.
    pub fn global(&mut self, body: &mut Reader<'_>, exists: bool) -> Result<()> {
        let n = body.u32()?;
        let ty = body.val_type(self.objects())?;
        let mutability = if body.bool()? {
            Mutability::Var
        } else {
            Mutability::Const
        };
        let id = EntityId::Host(n);
        let existing = match exists {
            true => Some(self.objects().globals.get_recorded(id)?),
            false => {
                check_id(id, self.objects().globals.next_host())?;
                None
            }
        };
        self.rooting(|store| {
            let value = value(store.0, body, &ty)?;
            body.end()?;
            match existing {
                // SAFETY: the value has the global's type, as when it was
                // created, and this initializes the global again.
                Some(global) => unsafe { global.set_unchecked(store.0, &value) },
                // `Global::new` registers the global, as it did when recorded.
                None => Global::new(store, GlobalType::new(ty, mutability), value).map(drop),
            }
        })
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
    ///
    /// If the table already `exists`, as replay was rewound to before its
    /// creation, this fills it with its initial value again instead, as
    /// [`Init::global`] sets a global's.
    pub fn table(&mut self, body: &mut Reader<'_>, exists: bool) -> Result<()> {
        let n = body.u32()?;
        let ValType::Ref(element) = body.val_type(self.objects())? else {
            bail!("invalid table type in trace");
        };
        let table64 = body.bool()?;
        let (min, max) = body.limits()?;
        let id = EntityId::Host(n);
        let existing = match exists {
            true => Some(self.objects().tables.get_recorded(id)?),
            false => {
                check_id(id, self.objects().tables.next_host())?;
                None
            }
        };
        self.rooting(|store| {
            let element_type = ValType::Ref(element.clone());
            let init = value(store.0, body, &element_type)?;
            let init = init.ref_().unwrap();
            body.end()?;
            if let Some(table) = existing {
                // Its initial state is null (see `checkpoint`), as a new
                // table's is before it is filled.
                if !init.is_null() {
                    table._fill(store.0, 0, init, min)?;
                }
                return Ok(());
            }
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
            Table::new(store, ty, init)?;
            Ok(())
        })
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
                EntityIndex::Tag(_) => {
                    Extern::Tag(objects.tags.get_recorded(body.decode::<TagId>()?)?)
                }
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

/// Reads a value, which is rooted in the current scope.
pub(super) fn value(store: &mut StoreOpaque, body: &mut Reader<'_>, ty: &ValType) -> Result<Val> {
    let value = body.value(ty, store)?;
    // Rooting it while it is still valid.
    use crate::MaybeRooted::Rooted;
    Ok(match value {
        Val::AnyRef(Some(r)) => Val::AnyRef(Some(Rooted(r.to_rooted_(store)?))),
        Val::ExternRef(Some(r)) => Val::ExternRef(Some(Rooted(r.to_rooted_(store)?))),
        Val::ExnRef(Some(r)) => Val::ExnRef(Some(Rooted(r.to_rooted_(store)?))),
        value => value,
    })
}

/// Reads the definition of a type in a `TYPE` record.
fn replay_type(store: &StoreOpaque, body: &mut Reader<'_>) -> Result<HeapType> {
    let engine = store.engine();
    let objects = store.rr_objects();
    let kind: codec::TypeKind = body.decode()?;
    if kind == codec::TypeKind::Module {
        let module: RecordedModule = body.decode()?;
        let index = TypeIndex::from_u32(body.u32()?);
        return objects
            .modules
            .get(module)
            .and_then(|module| super::super::init::module_type(module, index))
            .and_then(|index| heap_type(engine, index))
            .ok_or_else(|| format_err!("invalid type in trace"));
    }
    let finality = if body.bool()? {
        Finality::Final
    } else {
        Finality::NonFinal
    };
    let supertype = body.u32()?.checked_sub(1).map(|id| {
        let ty = objects.types.get(RecordedType::from_u32(id));
        ty.ok_or_else(|| format_err!("invalid type ID in trace"))
    });
    let supertype = supertype.transpose()?;
    let invalid_supertype = || format_err!("invalid supertype in trace");
    Ok(match kind {
        codec::TypeKind::Func => {
            let params = body.val_types(objects)?;
            let results = body.val_types(objects)?;
            let supertype = match supertype {
                None => None,
                Some(HeapType::ConcreteFunc(ty)) => Some(ty),
                Some(_) => return Err(invalid_supertype()),
            };
            HeapType::ConcreteFunc(FuncType::with_finality_and_supertype(
                engine, finality, supertype, params, results,
            )?)
        }
        codec::TypeKind::Struct => {
            let len = body.u32()?;
            let mut fields = TryVec::new();
            for _ in 0..len {
                fields.push(body.field_type(objects)?)?;
            }
            let supertype = match supertype {
                None => None,
                Some(HeapType::ConcreteStruct(ty)) => Some(ty),
                Some(_) => return Err(invalid_supertype()),
            };
            HeapType::ConcreteStruct(StructType::with_finality_and_supertype(
                engine, finality, supertype, fields,
            )?)
        }
        codec::TypeKind::Array => {
            let field = body.field_type(objects)?;
            let supertype = match supertype {
                None => None,
                Some(HeapType::ConcreteArray(ty)) => Some(ty),
                Some(_) => return Err(invalid_supertype()),
            };
            HeapType::ConcreteArray(ArrayType::with_finality_and_supertype(
                engine, finality, supertype, field,
            )?)
        }
        codec::TypeKind::Module => unreachable!("handled above"),
    })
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
