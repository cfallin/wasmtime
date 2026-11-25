//! Recording the host's writes to globals and tables, and parts in common with
//! its writes to objects.
//!
//! Unlike its writes to memories, these are recorded as they happen. Later
//! records, such as of references that the host reads, may depend on them.

use super::*;
use crate::{Global, Ref, Table, Val};
use objects::TableId;

impl StoreOpaque {
    /// Records a mutation that just took place, which stores `values`, which
    /// must be rooted: `f` writes its record.
    pub(super) fn rr_mutated(
        &mut self,
        tag: Tag,
        values: &[Val],
        f: impl FnOnce(&mut Writer<'_>, &StoreOpaque, codec::Refs<'_>) -> Result<()>,
    ) -> Result<()> {
        if !self.rr.recording() {
            return Ok(());
        }
        let result = (|| {
            self.rr_check()?;
            self.rr_with_session(|store, session| {
                session.import_refs(store, values)?;
                session.record(tag, |w, refs| f(w, store, refs))
            })
        })();
        self.rr_poison_on_err(result)
    }

    /// Records that the host set `global` to `value`.
    pub(crate) fn rr_global_written(&mut self, global: Global, value: &Val) -> Result<()> {
        let value = core::slice::from_ref(value);
        self.rr_mutated(Tag::GlobalWrite, value, |w, store, refs| {
            let id = refs.objects.find_global(store, global);
            let id = id.ok_or_else(|| format_err!("host modified an unregistered global"))?;
            w.encode(&id)?;
            w.values(value, store, refs)
        })
    }

    /// Records that the host set the `len` elements of `table` from `start` to
    /// `value`.
    pub(crate) fn rr_table_filled(
        &mut self,
        table: Table,
        start: u64,
        len: u64,
        value: Ref,
    ) -> Result<()> {
        let value = [value.into()];
        self.rr_mutated(Tag::TableFill, &value, |w, store, refs| {
            w.encode(&table_id(store, refs, table)?)?;
            w.u64(start)?;
            w.u64(len)?;
            w.values(&value, store, refs)
        })
    }

    /// Records that the host grew `table`, whose new elements are `init`.
    pub(crate) fn rr_table_grown(&mut self, table: Table, init: Ref) -> Result<()> {
        let init = [init.into()];
        self.rr_mutated(Tag::TableGrow, &init, |w, store, refs| {
            w.encode(&table_id(store, refs, table)?)?;
            w.u64(table.size_(store))?;
            w.values(&init, store, refs)
        })
    }

    /// Records that the host copied `len` elements between tables.
    pub(crate) fn rr_table_copied(
        &mut self,
        dst: (Table, u64),
        src: (Table, u64),
        len: u64,
    ) -> Result<()> {
        self.rr_mutated(Tag::TableCopy, &[], |w, store, refs| {
            for (table, index) in [dst, src] {
                w.encode(&table_id(store, refs, table)?)?;
                w.u64(index)?;
            }
            w.u64(len)
        })
    }
}

fn table_id(store: &StoreOpaque, refs: codec::Refs<'_>, table: Table) -> Result<TableId> {
    let id = refs.objects.find_table(store, table);
    id.ok_or_else(|| format_err!("host modified an unregistered table"))
}
