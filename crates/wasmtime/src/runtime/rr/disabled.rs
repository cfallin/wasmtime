//! The record/replay API without the `rr` feature: no store ever records.

use crate::prelude::*;
use crate::rr::{GcSource, Growable};

/// A guest growth that a store that records or replays is carrying out, of
/// which there are none without record/replay.
pub(crate) enum PendingGrowth {}

impl PendingGrowth {
    pub(crate) fn replays_failure(&self) -> bool {
        match *self {}
    }
}
use crate::runtime::vm::{VMFuncRef, VMGcRef};
use crate::store::{InstanceId, StoreOpaque};
use crate::{
    AsContextMut, Global, Instance, Memory, Module, Ref, Store, StoreContextMut, Table, Tag, Val,
    ValRaw, bail_bug,
};
use core::convert::Infallible;
use core::ops::Range;
use core::ptr::NonNull;
use wasmtime_environ::RrCallKind;

#[derive(Default)]
pub(crate) struct State {}

impl State {
    #[inline]
    pub(crate) fn poison(&mut self, _operation: &'static str) {}

    #[inline]
    pub(crate) fn reject(&mut self, _operation: &'static str) -> Result<()> {
        Ok(())
    }
}

impl StoreOpaque {
    #[inline]
    pub(crate) fn rr_flush(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_track_memory(&mut self, _memory: Memory, _range: Range<usize>) {}

    #[inline]
    #[cfg(feature = "component-model")]
    pub(crate) fn rr_flags_written(
        &mut self,
        _flags: NonNull<crate::runtime::vm::VMGlobalDefinition>,
    ) {
    }

    #[inline]
    #[cfg(feature = "gc")]
    pub(crate) fn rr_trace_parked_roots(
        &self,
        _roots: &mut crate::vm::GcRootsList,
    ) -> Result<(), crate::OutOfMemory> {
        Ok(())
    }

    #[inline]
    #[cfg(feature = "gc")]
    pub(crate) fn rr_trace_handles(
        &mut self,
        _roots: &mut crate::vm::GcRootsList,
    ) -> Result<(), crate::OutOfMemory> {
        Ok(())
    }

    #[inline]
    #[cfg(feature = "gc")]
    pub(crate) fn rr_rooting(
        &mut self,
        _raw: u32,
        _heap: crate::runtime::epoch_state::EpochStateHandle<Box<dyn crate::vm::GcHeap>>,
    ) {
    }

    #[inline]
    #[cfg(feature = "gc")]
    pub(crate) fn rr_allocated<T: crate::GcRef>(
        &mut self,
        _object: &crate::Rooted<T>,
        _allocation: crate::rr::Allocation<'_>,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    #[cfg(feature = "gc")]
    pub(crate) fn rr_object_written(
        &mut self,
        _object: u32,
        _index: u32,
        _value: &crate::Val,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_note_read(&self, _gc_ref: Option<&VMGcRef>, _source: GcSource) {}

    #[inline]
    pub(crate) fn rr_global_written(&mut self, _global: Global, _value: &Val) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_table_filled(
        &mut self,
        _table: Table,
        _start: u64,
        _len: u64,
        _value: Ref,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_table_grown(&mut self, _table: Table, _init: Ref) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_table_copied(
        &mut self,
        _dst: (Table, u64),
        _src: (Table, u64),
        _len: u64,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_created_tag(&mut self, _tag: Tag) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_memory_grown(&mut self, _memory: Memory) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_created_global(&mut self, _global: Global) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_created_memory(&mut self, _memory: Memory) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_created_table(&mut self, _table: Table, _init: Ref) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_created_instance(
        &mut self,
        _instance: Instance,
        _module: &Module,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    #[cfg(feature = "debug")]
    pub(crate) fn rr_breakpoints_edited(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline]
    #[cfg(feature = "debug")]
    pub(crate) fn rr_stop_at_breakpoint(&mut self) -> bool {
        false
    }

    #[inline]
    #[cfg(feature = "debug")]
    pub(crate) fn rr_stop_at_raise(&mut self) {}

    #[inline]
    #[cfg(feature = "debug")]
    pub(crate) fn rr_hides_instance(&self, _instance: crate::Instance) -> bool {
        false
    }

    #[inline]
    #[cfg(feature = "debug")]
    pub(crate) fn rr_stop_at_watchpoint(&mut self, _hit: crate::WatchpointHit) -> bool {
        false
    }

    #[inline]
    #[cfg(target_has_atomic = "64")]
    pub(crate) fn rr_replay_epoch(&mut self) -> Option<u64> {
        None
    }

    #[inline]
    pub(crate) fn rr_replay_fuel(&mut self) -> Result<bool> {
        Ok(false)
    }

    #[inline]
    pub(crate) fn rr_memory_written(
        &mut self,
        _memory: Memory,
        _range: Range<usize>,
    ) -> Result<()> {
        Ok(())
    }

    #[inline]
    pub(crate) fn rr_growth_begin(
        &mut self,
        _object: Growable,
        _delta: u64,
    ) -> Result<Option<PendingGrowth>> {
        Ok(None)
    }

    pub(crate) fn rr_growth_succeeded(&mut self, growth: PendingGrowth) {
        match growth {}
    }

    pub(crate) fn rr_growth_failed(&mut self, growth: PendingGrowth) -> Result<()> {
        match growth {}
    }

    /// See the enabled version's safety contract.
    pub(crate) unsafe fn rr_enter(
        &mut self,
        _caller: InstanceId,
        _func: NonNull<VMFuncRef>,
        _raw: *const ValRaw,
        _kind: RrCallKind,
    ) -> Result<u32> {
        bail_bug!("recording without record/replay support")
    }

    /// See the enabled version's safety contract.
    pub(crate) unsafe fn rr_leave(
        &mut self,
        _call: u32,
        _raw: *const ValRaw,
        _kind: RrCallKind,
        _succeeded: bool,
    ) -> Result<()> {
        bail_bug!("recording without record/replay support")
    }
}

/// A handle through which code without access to the store records output on
/// one channel of a store's recording. Without the `rr` feature, no store
/// records, so there are none.
#[derive(Clone)]
pub struct OutputSink(Infallible);

impl OutputSink {
    /// Records `bytes` on this sink's channel.
    pub fn record(&self, _bytes: &[u8]) {
        match self.0 {}
    }
}

impl<T: 'static> StoreContextMut<'_, T> {
    /// Creates a sink for output on `channel` of this store's recording, which
    /// fails without the `rr` feature, as no store records.
    pub fn rr_output_sink(&mut self, _channel: u32) -> Result<OutputSink> {
        bail!("support for record/replay was disabled at compile time")
    }
}

impl<T: 'static> Store<T> {
    /// Creates a sink for output on `channel` of this store's recording, which
    /// fails without the `rr` feature, as no store records.
    pub fn rr_output_sink(&mut self, channel: u32) -> Result<OutputSink> {
        self.as_context_mut().rr_output_sink(channel)
    }
}
