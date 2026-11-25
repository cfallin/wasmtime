//! Recording the host's operations on GC objects, so that it can pass any
//! object to the guest.
//!
//! The objects that the host allocates have handles from the beginning. Reading
//! a reference out of the guest's state needs only shared access to the store,
//! and gives an unrooted reference, which the host can do nothing with but read
//! further until it roots it. So the recorder notes where references were read
//! from, and records the read if the reference is rooted.

use super::*;
use crate::rr::{Allocation, GcSource};
use crate::runtime::epoch_state::EpochStateHandle;
use crate::runtime::vm::{GcHeap, VMGcRef};
use crate::{GcRef, HeapType, Rooted, Val};
use objects::{GlobalId, RecordedType, TableId};
use wasmtime_environ::VMGcKind;
use wasmtime_environ::collections::TryBTreeMap;

type HeapVersion = EpochStateHandle<Box<dyn GcHeap>>;

/// A read to record.
enum Read {
    Global(GlobalId),
    Table(TableId, u64),
    /// A field or element of the object with a handle.
    Object(u32, u32),
}

/// Where the host read references from, by their raw values, in the current
/// version of the GC heap.
#[derive(Default)]
pub(super) struct Reads {
    heap: Option<HeapVersion>,
    sources: TryBTreeMap<u32, GcSource>,
    /// Allocation failure in noting a read, which can't return it, and
    /// instead fails the recording when the host next roots an object.
    oom: Option<OutOfMemory>,
}

impl StoreOpaque {
    /// Notes that the host read `gc_ref` from `source`.
    pub(crate) fn rr_note_read(&self, gc_ref: Option<&VMGcRef>, source: GcSource) {
        let Some(gc_ref) = gc_ref.filter(|r| !r.is_i31() && self.rr.recording()) else {
            return;
        };
        // Registering objects reads them with the session detached, and the
        // host does not see what they read then.
        let Some(session) = &self.rr.session else {
            return;
        };
        let heap = self.unwrap_gc_store().gc_heap.handle();
        let mut reads = session.reads.write();
        if reads.heap != Some(heap) {
            reads.heap = Some(heap);
            reads.sources.clear();
        }
        // Keep the first source, so that sources do not form cycles.
        if let Err(oom) = reads.sources.entry(gc_ref.as_raw_u32()).or_insert(source) {
            reads.oom.get_or_insert(oom);
        }
    }

    /// Creates a handle for an object that the host is rooting, if it read the
    /// reference in version `heap` of the GC heap.
    pub(crate) fn rr_rooting(&mut self, raw: u32, heap: HeapVersion) {
        if !self.rr.recording() {
            return;
        }
        let mut reads = core::mem::take(&mut *self.rr_session().reads.write());
        if let Some(oom) = reads.oom.take() {
            let _ = self.rr_poison_on_err::<()>(Err(oom.into()));
        } else if reads.heap == Some(heap) {
            let result = self.rr_record_read(raw, &mut reads.sources);
            let _ = self.rr_poison_on_err(result);
        }
        *self.rr_session().reads.write() = reads;
    }

    fn rr_record_read(&mut self, raw: u32, sources: &mut TryBTreeMap<u32, GcSource>) -> Result<()> {
        // Objects that lead to this one need handles first.
        let mut path = TryVec::new();
        path.push(raw)?;
        while let Some(&raw) = path.last() {
            let source = match self.rr_handles().find(raw) {
                None => sources.remove(raw),
                Some(_) => None,
            };
            let Some(source) = source else {
                path.pop();
                continue;
            };
            let read = match source {
                GcSource::Global(global) => {
                    let id = self.rr_objects().find_global(self, global);
                    Read::Global(id.ok_or_else(|| format_err!("read of an unregistered global"))?)
                }
                GcSource::Table(table, index) => {
                    let id = self.rr_objects().find_table(self, table);
                    let id = id.ok_or_else(|| format_err!("read of an unregistered table"))?;
                    Read::Table(id, index)
                }
                GcSource::Object { object, offset } => {
                    let Some(handle) = self.rr_handles().find(object) else {
                        if !sources.contains_key(object) {
                            // The host got the object in some way that is not
                            // recorded, so it can't be passed to the guest.
                            path.pop();
                            continue;
                        }
                        sources.insert(raw, GcSource::Object { object, offset })?;
                        path.push(object)?;
                        continue;
                    };
                    Read::Object(handle, self.rr_field_index(object, offset)?)
                }
            };
            self.rr_create_handle(raw)?;
            self.rr_session().record(Tag::Read, |w, _| match read {
                Read::Global(id) => {
                    w.encode(&codec::ReadKind::Global)?;
                    w.encode(&id)
                }
                Read::Table(id, index) => {
                    w.encode(&codec::ReadKind::Table)?;
                    w.encode(&id)?;
                    w.u64(index)
                }
                Read::Object(handle, index) => {
                    w.encode(&codec::ReadKind::Object)?;
                    w.u32(handle)?;
                    w.u32(index)
                }
            })?;
            path.pop();
        }
        Ok(())
    }

    /// The index of the field or element at `offset`, which depends on the
    /// collector, in an object.
    fn rr_field_index(&self, raw: u32, offset: u32) -> Result<u32> {
        let gc_ref = VMGcRef::from_raw_u32(raw).ok_or_else(|| format_err!("read of null"))?;
        let header = self.require_gc_store()?.header(&gc_ref)?;
        let ty = header
            .ty()
            .ok_or_else(|| format_err!("object without a type"))?;
        if header.matches_kind(VMGcKind::ArrayRef) {
            let layout = crate::runtime::gc::gc_array_layout(self.engine(), ty)?;
            return Ok((offset - layout.base_size) / layout.elem_size);
        }
        let layout = crate::runtime::gc::gc_struct_layout(self.engine(), ty)?;
        let index = layout.fields.iter().position(|f| f.offset == offset);
        let index = index.ok_or_else(|| format_err!("read of an invalid field"))?;
        Ok(u32::try_from(index)?)
    }

    /// Records the host's allocation of `object`.
    pub(crate) fn rr_allocated<T: GcRef>(
        &mut self,
        object: &Rooted<T>,
        allocation: Allocation<'_>,
    ) -> Result<()> {
        if !self.rr.recording() {
            return Ok(());
        }
        let result = (|| {
            self.rr_check()?;
            let ty = match &allocation {
                Allocation::Extern | Allocation::Exn(..) => None,
                Allocation::Struct(ty, _) => {
                    Some(self.rr_type(HeapType::ConcreteStruct((*ty).clone()))?)
                }
                Allocation::Array(ty, ..) | Allocation::Bytes(ty, _) => {
                    Some(self.rr_type(HeapType::ConcreteArray((*ty).clone()))?)
                }
            };
            let tag = match &allocation {
                Allocation::Exn(tag, _) => Some(
                    self.rr_objects()
                        .find_tag(tag)
                        .ok_or_else(|| format_err!("unregistered tag"))?,
                ),
                _ => None,
            };
            let raw = object.try_gc_ref(self)?.as_raw_u32();
            self.rr_create_handle(raw)?;
            self.rr_with_session(|store, session| {
                let values = match &allocation {
                    Allocation::Struct(_, values)
                    | Allocation::Array(_, _, values)
                    | Allocation::Exn(_, values) => values,
                    Allocation::Extern | Allocation::Bytes(..) => &[][..],
                };
                session.import_refs(store, values)?;
                session.record(Tag::Alloc, |w, refs| {
                    match &allocation {
                        Allocation::Extern => w.encode(&codec::AllocKind::Extern)?,
                        Allocation::Struct(..) => w.encode(&codec::AllocKind::Struct)?,
                        Allocation::Array(_, len, _) => {
                            w.encode(&codec::AllocKind::Array)?;
                            w.encode(&ty.unwrap())?;
                            w.u32(*len)?;
                            w.u32(u32::try_from(values.len())?)?;
                            return w.values(values, store, refs);
                        }
                        Allocation::Bytes(_, bytes) => {
                            w.encode(&codec::AllocKind::Bytes)?;
                            w.encode(&ty.unwrap())?;
                            return w.bytes(bytes);
                        }
                        Allocation::Exn(..) => {
                            w.encode(&codec::AllocKind::Exn)?;
                            w.encode(&tag.unwrap())?;
                            return w.values(values, store, refs);
                        }
                    }
                    if let Some(ty) = ty {
                        w.encode(&ty)?;
                    }
                    w.values(values, store, refs)
                })
            })
        })();
        self.rr_poison_on_err(result)
    }

    /// Records the host's write to a field or element of the object whose raw
    /// reference is `object`.
    pub(crate) fn rr_object_written(&mut self, object: u32, index: u32, value: &Val) -> Result<()> {
        if !self.rr.recording() {
            return Ok(());
        }
        let result = (|| {
            self.rr_check()?;
            let handle = self.rr_handles().find(object);
            let handle = handle.ok_or_else(|| format_err!(handles::NO_HANDLE))?;
            self.rr_with_session(|store, session| {
                session.import_refs(store, core::slice::from_ref(value))?;
                session.record(Tag::ObjectWrite, |w, refs| {
                    w.u32(handle)?;
                    w.u32(index)?;
                    w.value(value, store, refs)
                })
            })
        })();
        self.rr_poison_on_err(result)
    }

    fn rr_type(&mut self, ty: HeapType) -> Result<RecordedType> {
        self.rr_register(|_, session| session.record_heap_type(&ty))?;
        self.rr_objects().find_type(&ty)
    }
}
