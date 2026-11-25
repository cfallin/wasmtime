use crate::prelude::*;
use crate::runtime::vm::VMFuncRef;
use crate::store::{AutoAssertNoGc, InstanceId, StoreOpaque};
use crate::{AsContextMut, Engine, Func, Memory, Store, Val, ValRaw, ValType};
use alloc::sync::Arc;
use core::ops::Range;
use core::ptr::NonNull;
use wasmtime_core::undo::Undo;
use wasmtime_environ::RrCallKind;

mod codec;
#[cfg(feature = "component-model")]
mod component;
mod growth;
mod handles;
mod host_gc;
mod init;
mod mutation;
mod objects;
mod output;
mod replay;
mod types;

pub(crate) use codec::Failure;
use codec::{Codec, Kind, Reader, Tag, Writer};
pub(crate) use growth::PendingGrowth;
use handles::Handles;
use objects::{FuncId, MemoryId, Objects, RecordedCall, RecordedType};
use output::OutputReceiver;
pub use output::{OutputSink, record_output};
#[cfg(feature = "debug")]
pub use replay::Position;
pub use replay::{Checkpoint, Replay, ReplayStop};
pub(crate) use replay::{History, Image};

/// The call ID with which `rr_enter` reports a call that is not recorded.
const NOT_RECORDED: u32 = u32::MAX;

/// The SHA-256 checksum of a core module's bytecode, by which traces
/// identify the modules they instantiate.
pub type Checksum = [u8; 32];

/// Returns the core modules that `code` compiles, with their checksums: a core
/// module as is, or a component's modules, those nested in it at any depth.
/// The adapter modules that Wasmtime generates for a component are not
/// included, as traces embed them.
///
/// A trace refers to the modules it instantiates by these checksums, so this
/// can be used to find or package the bytecode that replaying it requires.
#[cfg(any(feature = "cranelift", feature = "winch"))]
pub fn core_modules(code: &crate::CodeBuilder<'_>) -> Result<Vec<(Checksum, Vec<u8>)>> {
    Ok(with_checksums(code.core_modules()?))
}

/// Returns the core modules that `engine` compiles from `wasm`, a core module
/// or a component in the binary or (with the `wat` feature) text format; see
/// [`core_modules`].
fn core_modules_of(engine: &crate::Engine, wasm: &[u8]) -> Result<Vec<(Checksum, Vec<u8>)>> {
    // Find the modules as compilation does, which handles the text format and
    // generates a component's adapter modules.
    #[cfg(any(feature = "cranelift", feature = "winch"))]
    {
        let mut code = crate::CodeBuilder::new(engine);
        code.wasm_binary_or_text(wasm, None)?;
        core_modules(&code)
    }
    #[cfg(not(any(feature = "cranelift", feature = "winch")))]
    {
        let _ = engine;
        ensure!(
            wasmparser::Parser::is_core_wasm(wasm),
            "finding the core modules of anything but a binary core module requires a compiler"
        );
        Ok(with_checksums(vec![wasm.to_vec()]))
    }
}

fn with_checksums(modules: Vec<Vec<u8>>) -> Vec<(Checksum, Vec<u8>)> {
    let checksum = |wasm: &[u8]| *wasmtime_environ::WasmChecksum::from_binary(wasm, true);
    modules
        .into_iter()
        .map(|wasm| (checksum(&wasm), wasm))
        .collect()
}

/// Formats a checksum as hexadecimal, as in file names and messages.
pub fn checksum_hex(checksum: &Checksum) -> String {
    checksum.iter().map(|b| format!("{b:02x}")).collect()
}

/// A complete execution trace, including object construction and startup.
///
/// Traces refer to the modules they instantiate only by [`Checksum`]; see
/// [`Trace::module_checksums`].
#[derive(Clone)]
pub struct Trace {
    bytes: Vec<u8>,
}

impl Trace {
    /// Returns the serialized trace.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Takes ownership of a serialized trace, checking that this version of
    /// Wasmtime reads its version of the format. Its contents are checked as
    /// they are read, such as during replay, which rejects records from newer
    /// versions of the format.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Reader::new(&bytes).header()?;
        Ok(Self { bytes })
    }

    /// Returns the checksums of the core modules that the trace instantiates,
    /// in the order in which they are first instantiated, without duplicates,
    /// other than those whose bytecode it embeds (the modules that Wasmtime
    /// generates, such as a component's adapter modules). Replaying the trace
    /// requires their bytecode.
    ///
    /// This reads the whole trace, and fails if it is truncated or otherwise
    /// malformed.
    pub fn module_checksums(&self) -> Result<Vec<Checksum>> {
        let mut reader = Reader::new(&self.bytes);
        reader.header()?;
        let mut checksums = Vec::new();
        loop {
            let (tag, mut body) = reader.record()?;
            match tag {
                Tag::End => {
                    body.end()?;
                    reader.end()?;
                    return Ok(checksums);
                }
                Tag::Module => {
                    body.u32()?;
                    let checksum = body.decode()?;
                    let source: codec::ModuleSource = body.decode()?;
                    if source == codec::ModuleSource::Provided && !checksums.contains(&checksum) {
                        checksums.push(checksum);
                    }
                }
                _ => {}
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct State {
    session: Option<Box<Session>>,
}

struct Session {
    objects: Objects,
    handles: Handles,
    reads: crate::sync::RwLock<host_gc::Reads>,
    mode: Mode,
    failure: Option<Error>,
}

/// A range of a memory that the host may have written, through the memory
/// APIs, since the last flush.
///
/// The APIs hand out `&mut [u8]` slices, so individual writes are invisible to
/// the recorder: it notes the ranges that were made writable instead, and at
/// the next point at which the guest could observe memory (see
/// `StoreOpaque::rr_flush`) records their contents at that point.
struct DirtyRange {
    memory: MemoryId,
    /// The byte range within that memory.
    bytes: Range<usize>,
}

/// The direction of a call or return between the host and Wasm.
#[derive(Clone, Copy)]
enum Direction {
    ToWasm,
    ToHost,
}

enum Mode {
    Recording(Recording),
    Replaying(Replaying),
}

/// The state of a store that is recording.
#[derive(Default)]
struct Recording {
    bytes: TryVec<u8>,
    /// Calls, and the called functions, that have not yet returned.
    outstanding: TryVec<(RecordedCall, FuncId)>,
    next_call: u32,
    /// Memory ranges that the host may have written since the last flush.
    dirty_ranges: TryVec<DirtyRange>,
    /// Where the store's [`OutputSink`]s buffer output, once one is created.
    output: Option<OutputReceiver>,
}

/// The state of a store that is replaying that the rest of the runtime needs;
/// the [`Replay`] owns everything else.
struct Replaying {
    trace: Arc<Trace>,
    /// The offset of the next record in the trace, which both the replay
    /// and guest code that is running read records from.
    offset: usize,
    /// The Wasm frames of the activations that are suspended at host calls,
    /// other than the running one, for the garbage collector to trace (see
    /// `StoreOpaque::rr_trace_parked_roots`). The `Replay` owns the
    /// activations themselves, so it copies their frames here
    /// (`Replay::publish_parked`) before running anything that may collect
    /// garbage.
    parked: TryVec<ExitState>,
    /// Why the running activation stopped.
    stop: Option<replay::Stop>,
    /// Set by the embedder to interrupt replay at the next epoch check.
    interrupt: replay::InterruptFlag,
    /// The memory written since each checkpoint.
    histories: replay::Histories,
    /// The number of instances that have been created at the current point of
    /// the replay. After it was rewound, the store may hold more, which
    /// debugging hides (see `StoreOpaque::rr_hides_instance`).
    created_instances: usize,
    /// Counts debug events, if reverse execution is enabled.
    #[cfg(feature = "debug")]
    counter: Option<replay::EventCounter>,
}

impl Replaying {
    /// Reads the next record of the trace.
    fn next_record(&mut self) -> Result<(Tag, Reader<'_>)> {
        let mut reader = Reader::at(&self.trace.bytes, self.offset);
        let record = reader.record()?;
        self.offset = reader.position();
        Ok(record)
    }
}

/// The Wasm frames of a suspended activation, from its `VMStoreContext` state.
#[derive(Clone, Copy)]
struct ExitState {
    pc: usize,
    trampoline_fp: usize,
    entry_fp: usize,
}

impl ExitState {
    /// # Safety
    ///
    /// The activation's stack must be intact.
    #[cfg(feature = "debug")]
    unsafe fn activation(self) -> crate::runtime::vm::Activation {
        // SAFETY: inherited from this function's contract.
        unsafe {
            crate::runtime::vm::Activation::from_exit(self.pc, self.trampoline_fp, self.entry_fp)
        }
    }
}

impl Mode {
    fn recording(&mut self) -> &mut Recording {
        match self {
            Mode::Recording(recording) => recording,
            Mode::Replaying(_) => unreachable!("the store is not recording"),
        }
    }

    fn replaying(&mut self) -> &mut Replaying {
        match self {
            Mode::Replaying(replaying) => replaying,
            Mode::Recording(_) => unreachable!("the store is not replaying"),
        }
    }
}

impl State {
    pub(crate) fn active(&self) -> bool {
        self.session.is_some()
    }

    pub(crate) fn recording(&self) -> bool {
        matches!(
            self.session.as_deref().map(|s| &s.mode),
            Some(Mode::Recording(_))
        )
    }

    pub(crate) fn replaying(&self) -> bool {
        self.active() && !self.recording()
    }

    /// Records that an active session cannot represent `operation`, which
    /// still takes place. The recording can then only be discarded.
    pub(crate) fn poison(&mut self, operation: &'static str) {
        if let Some(session) = &mut self.session {
            session.fail(format_err!("record/replay does not support {operation}"));
        }
    }

    /// Like `poison`, but also fails the operation.
    pub(crate) fn reject(&mut self, operation: &'static str) -> Result<()> {
        if self.active() {
            self.poison(operation);
            bail!("record/replay does not support {operation}");
        }
        Ok(())
    }
}

impl Session {
    fn refs(&self) -> codec::Refs<'_> {
        codec::Refs {
            objects: &self.objects,
            handles: &self.handles,
        }
    }

    /// Keeps the first failure of a session; later ones are its consequences.
    fn fail(&mut self, error: Error) {
        self.failure.get_or_insert(error);
    }

    /// Fails the session because of `error`, described with `context`.
    ///
    /// Running out of memory is kept as it is, without allocating anything.
    fn fail_because(&mut self, context: &str, error: &Error) {
        if self.failure.is_some() {
            return;
        }
        self.failure = Some(match error.downcast_ref::<OutOfMemory>() {
            Some(oom) => OutOfMemory::new(oom.requested_allocation_size()).into(),
            None if context.is_empty() => format_err!("{error:#}"),
            None => format_err!("{context}: {error}"),
        });
    }

    /// Appends a record, whose payload `body` writes, when recording.
    fn record(
        &mut self,
        tag: Tag,
        body: impl FnOnce(&mut Writer<'_>, codec::Refs<'_>) -> Result<()>,
    ) -> Result<()> {
        let Mode::Recording(recording) = &mut self.mode else {
            return Ok(());
        };
        let refs = codec::Refs {
            objects: &self.objects,
            handles: &self.handles,
        };
        Writer::new(&mut recording.bytes).record(tag, |w| body(w, refs))
    }

    /// Registers the host functions that function references among `values`
    /// refer to, if they have not been registered yet, so that they can be
    /// encoded.
    fn import_refs(&mut self, store: &StoreOpaque, values: &[Val]) -> Result<()> {
        for value in values {
            if let Val::FuncRef(Some(func)) = value {
                self.import_func(store, *func)?;
            }
        }
        Ok(())
    }
}

fn validate_recording_engine(engine: &Engine) -> Result<()> {
    ensure!(
        engine.is_recording(),
        "recording requires RrConfig::Recording"
    );
    // A debug handler could run arbitrary host code that the trace does not
    // record.
    ensure!(
        !engine.tunables().debug_guest,
        "record/replay does not support recording with guest debugging"
    );
    ensure!(
        !engine
            .features()
            .contains(wasmparser::WasmFeatures::STACK_SWITCHING),
        "record/replay does not support Wasm stack switching"
    );
    Ok(())
}

impl<T: 'static> Store<T> {
    /// Creates a store that records its execution, including object
    /// construction and startup, until [`Store::finish_recording`].
    ///
    /// See [`crate::rr`] for the restrictions on the recorded execution.
    ///
    /// # Errors
    ///
    /// Returns an error if `engine` is not configured with
    /// [`crate::RrConfig::Recording`], if its configuration is incompatible
    /// with recording, or on allocation failure.
    pub fn new_recording(engine: &Engine, data: T) -> Result<Self> {
        validate_recording_engine(engine)?;
        let mut recording = Recording::default();
        Writer::new(&mut recording.bytes).header()?;
        let session = try_new::<Box<_>>(Session {
            objects: Objects::default(),
            handles: Handles::default(),
            reads: Default::default(),
            mode: Mode::Recording(recording),
            failure: None,
        })?;
        let mut this = Store::try_new(engine, data)?;
        let store = this.as_context_mut().0;
        store.rr.session = Some(session);
        store.vm_store_context_mut().recording = 1;
        Ok(this)
    }

    /// Finishes a recording, flushing pending memory writes. Returns an error
    /// for a poisoned recording; such a trace cannot be replayed. A failed
    /// recording is discarded and recording is disabled on the store.
    ///
    /// A recording may end while guest calls are unfinished, for example with
    /// component-model tasks suspended in host calls or after a host panic;
    /// replay then ends with them suspended.
    pub fn finish_recording(&mut self) -> Result<Trace> {
        let store = self.as_context_mut().0;
        ensure!(store.rr.recording(), "store is not recording");
        let flushed = store.rr_flush();
        store.rr_release_all_handles();
        let mut session = store.rr.session.take().unwrap();
        store.vm_store_context_mut().recording = 0;
        if let Some(e) = session.failure {
            return Err(e);
        }
        flushed?;
        let mut bytes = core::mem::take(&mut session.mode.recording().bytes);
        Writer::new(&mut bytes).record(Tag::End, |_| Ok(()))?;
        Ok(Trace {
            bytes: bytes.into(),
        })
    }
}

impl StoreOpaque {
    fn rr_session(&mut self) -> &mut Session {
        self.rr.session.as_deref_mut().unwrap()
    }

    fn rr_objects(&self) -> &Objects {
        &self.rr.session.as_deref().unwrap().objects
    }

    /// Whether `instance` has not been created at the current point of a
    /// replay that was rewound to before its creation, so that debugging should
    /// not show it.
    #[cfg(feature = "debug")]
    pub(crate) fn rr_hides_instance(&self, instance: crate::Instance) -> bool {
        let Some(session) = self.rr.session.as_deref() else {
            return false;
        };
        let Mode::Replaying(replaying) = &session.mode else {
            return false;
        };
        let created = replaying.created_instances;
        session
            .objects
            .instances
            .values()
            .skip(created)
            .any(|i| *i == instance)
    }

    fn rr_handles(&self) -> &Handles {
        &self.rr.session.as_deref().unwrap().handles
    }

    fn rr_refs(&self) -> codec::Refs<'_> {
        self.rr.session.as_deref().unwrap().refs()
    }

    /// Fails replay if a replayed operation failed. This is for operations
    /// in code that runs on an activation, whose errors are raised in the
    /// guest, from where the replay cannot tell them apart from guest traps.
    fn rr_fail_on_err<R>(&mut self, result: Result<R>) -> Result<R> {
        if let Err(e) = &result {
            self.rr_session().fail_because("", e);
        }
        result
    }

    /// Poisons an active session if recording failed, so that the trace can
    /// never be finalized with a partial record or a missing effect.
    fn rr_poison_on_err<R>(&mut self, result: Result<R>) -> Result<R> {
        if let (Err(e), Some(session)) = (&result, &mut self.rr.session) {
            session.fail_because("failed to record execution", e);
        }
        result
    }

    /// The ID of a memory written by the host, poisoning the recording if
    /// the memory was never registered.
    fn rr_memory_id(&mut self, memory: Memory) -> Option<MemoryId> {
        let id = self
            .rr
            .session
            .as_ref()
            .unwrap()
            .objects
            .find_memory(self, memory);
        if id.is_none() {
            self.rr_session()
                .fail(format_err!("host modified an unregistered memory"));
        }
        id
    }

    pub(crate) fn rr_memory_grown(&mut self, memory: Memory) -> Result<()> {
        if !self.rr.recording() {
            return Ok(());
        }
        let Some(id) = self.rr_memory_id(memory) else {
            bail!("host grew an unregistered memory");
        };
        let new_size = memory.internal_data_size(self);
        let result = (|| {
            let new_size = u64::try_from(new_size)?;
            self.rr_session().record(Tag::MemoryResize, |w, _| {
                w.encode(&id)?;
                w.u64(new_size)
            })
        })();
        self.rr_poison_on_err(result)
    }

    fn rr_check(&self) -> Result<()> {
        if let Some(session) = &self.rr.session {
            if let Some(e) = &session.failure {
                bail!("recording has failed; discard it with finish_recording: {e}");
            }
        }
        Ok(())
    }

    /// Records what the host has done since the last flush that the trace
    /// cannot capture as it happens: the output recorded through
    /// [`OutputSink`]s, and then the contents of the memory ranges that the
    /// host may have written (including through forgotten guards).
    ///
    /// This runs while the store is exclusively borrowed and before the guest
    /// can observe memory again: at every call or return between the host and
    /// Wasm, and when the recording finishes. Output that a sink records while
    /// Wasm runs, for example from a host task writing asynchronously, thus
    /// appears in the trace at the next such boundary, not where in the guest's
    /// execution it was written. Guest writes to standard output and error
    /// are synchronous in practice (the guest waits for each to complete), so
    /// the boundary is the return of the host call that performed it.
    pub(crate) fn rr_flush(&mut self) -> Result<()> {
        self.rr_check()?;
        if !self.rr.recording() {
            return Ok(());
        }
        let result = self.rr_flush_writes();
        self.rr_poison_on_err(result)
    }

    /// Prepares to record a call or return between the host and Wasm.
    fn rr_cross_boundary(&mut self, direction: Direction) -> Result<()> {
        self.rr_flush()?;
        if let Direction::ToHost = direction {
            let pruned = self.rr_prune_handles();
            self.rr_poison_on_err(pruned)?;
        }
        Ok(())
    }

    fn rr_flush_writes(&mut self) -> Result<()> {
        // Detach the dirty ranges and the trace while reading memories; this
        // never runs guest or embedder code.
        let recording = self.rr_session().mode.recording();
        let mut dirty = core::mem::take(&mut recording.dirty_ranges);
        let mut bytes = core::mem::take(&mut recording.bytes);
        // Merge overlapping and adjacent ranges, so that each byte is recorded
        // once. Sorting enables the merge and does not change the trace's
        // meaning: the merged ranges are disjoint, and each record carries the
        // range's current contents.
        dirty.sort_unstable_by_key(|r| (r.memory, r.bytes.start));
        dirty.dedup_by(|next, prev| {
            let overlaps = next.memory == prev.memory && next.bytes.start <= prev.bytes.end;
            if overlaps {
                prev.bytes.end = prev.bytes.end.max(next.bytes.end);
            }
            overlaps
        });
        let result = (|| {
            if let Some(receiver) = &self.rr.session.as_mut().unwrap().mode.recording().output {
                receiver.drain(&mut bytes)?;
            }
            for DirtyRange {
                memory: id,
                bytes: range,
            } in &dirty
            {
                let memory = self.rr.session.as_ref().unwrap().objects.memories[*id];
                let data = memory
                    .data_in_store(self)
                    .get(range.clone())
                    .ok_or_else(|| format_err!("tracked memory range is no longer valid"))?;
                let offset = u64::try_from(range.start)?;
                Writer::new(&mut bytes).record(Tag::MemoryWrite, |w| {
                    w.encode(id)?;
                    w.u64(offset)?;
                    w.bytes(data)
                })?;
            }
            Ok(())
        })();
        dirty.clear();
        let recording = self.rr_session().mode.recording();
        recording.dirty_ranges = dirty;
        recording.bytes = bytes;
        result
    }

    pub(crate) fn rr_track_memory(&mut self, memory: Memory, range: Range<usize>) {
        if !self.rr.recording() || range.is_empty() {
            return;
        }
        let Some(id) = self.rr_memory_id(memory) else {
            return;
        };
        let dirty_ranges = &mut self.rr_session().mode.recording().dirty_ranges;
        // Writes are usually sequential, so coalesce with the previous range
        // here, in constant time; the flush merges any other overlaps.
        if let Some(last) = dirty_ranges.last_mut()
            && last.memory == id
            && range.start <= last.bytes.end
            && last.bytes.start <= range.end
        {
            last.bytes.start = last.bytes.start.min(range.start);
            last.bytes.end = last.bytes.end.max(range.end);
            return;
        }
        if let Err(oom) = dirty_ranges.push(DirtyRange {
            memory: id,
            bytes: range,
        }) {
            self.rr_session().fail(oom.into());
        }
    }

    /// Reads the values of a call to or return from `func`: its parameters,
    /// or if `results` its results. If they pass to the host, then this first
    /// creates handles for the GC objects among them.
    ///
    /// This is how record/replay reads every value that crosses the boundary
    /// between the host and Wasm from the array calling convention's storage.
    /// GC references are unrooted; see `rr_gc_val`.
    ///
    /// # Safety
    ///
    /// `raw` must point to initialized slots of the parameter or result types
    /// of `func`, whose references this store owns.
    unsafe fn rr_values_from_raw(
        &mut self,
        func: FuncId,
        raw: *const ValRaw,
        results: bool,
        direction: Direction,
    ) -> Result<TryVec<Val>> {
        let ty = self.rr_objects().funcs[func].func.load_ty(self);
        let types = if results {
            ty.results().try_collect::<TryVec<_>, OutOfMemory>()?
        } else {
            ty.params().try_collect::<TryVec<_>, OutOfMemory>()?
        };
        // Creating handles mutates the GC heap, which would invalidate the
        // unrooted references among the values, so do it first.
        if let Direction::ToHost = direction {
            for (i, ty) in types.iter().enumerate() {
                if let Kind::GcRef { .. } = Kind::new(ty) {
                    // SAFETY: the caller guarantees that this slot is
                    // initialized with a GC reference, and all GC references
                    // have the same representation.
                    self.rr_create_handle(unsafe { (*raw.add(i)).get_anyref() })?;
                }
            }
        }
        let is_gc = |ty: &ValType| matches!(Kind::new(ty), Kind::GcRef { .. });
        // Converting other values enters a no-GC scope, which also invalidates
        // unrooted references, so convert those first.
        let mut values = TryVec::with_capacity(types.len())?;
        {
            let mut store = AutoAssertNoGc::new(self);
            for (i, ty) in types.iter().enumerate() {
                values.push(if is_gc(ty) {
                    Val::I32(0)
                } else {
                    // SAFETY: the caller guarantees that this slot is
                    // initialized with a value of this type that this store
                    // owns.
                    unsafe { Val::_from_raw(&mut store, *raw.add(i), ty)? }
                })?;
            }
        }
        for (i, ty) in types.iter().enumerate() {
            if let ValType::Ref(ref_ty) = ty
                && is_gc(ty)
            {
                // SAFETY: as above.
                let raw = unsafe { (*raw.add(i)).get_anyref() };
                let gc_ref = crate::vm::VMGcRef::from_raw_u32(raw);
                values[i] = self.rr_gc_val(ref_ty, gc_ref.as_ref())?;
            }
        }
        Ok(values)
    }

    /// Writes values, which were just decoded, to the array calling
    /// convention's storage for Wasm, exposing their GC objects to it.
    fn rr_values_to_raw(
        &mut self,
        values: &[Val],
        slots: &mut [core::mem::MaybeUninit<ValRaw>],
    ) -> Result<()> {
        ensure!(slots.len() >= values.len(), "not enough value slots");
        // Take the raw references while the unrooted values are valid, before
        // converting other values enters a no-GC scope, and only then expose
        // them, which mutates the GC heap.
        let mut gc_raws = TryVec::new();
        for (value, slot) in values.iter().zip(slots.iter_mut()) {
            if let Val::AnyRef(_) | Val::ExternRef(_) | Val::ExnRef(_) = value {
                let raw = codec::gc_val_raw(value, self)?;
                gc_raws.push(raw)?;
                slot.write(ValRaw::anyref(raw));
            }
        }
        let mut store = AutoAssertNoGc::new(self);
        for (value, slot) in values.iter().zip(slots.iter_mut()) {
            if !matches!(value, Val::AnyRef(_) | Val::ExternRef(_) | Val::ExnRef(_)) {
                slot.write(value.to_raw_(&mut store)?);
            }
        }
        drop(store);
        self.rr_expose_raw_refs(&gc_raws)
    }

    /// Runs `f` with the session detached from the store, so that it can
    /// encode values, which requires shared access to both.
    fn rr_with_session<R>(
        &mut self,
        f: impl FnOnce(&mut Self, &mut Session) -> Result<R>,
    ) -> Result<R> {
        let session = self.rr.session.take().unwrap();
        // If `f` panics then the session may be inconsistent, so it is put
        // back failed.
        let mut guard = Undo::new((self, session), |(store, mut session)| {
            session.fail(format_err!("record/replay panicked"));
            store.rr.session = Some(session);
        });
        let (store, session) = &mut *guard;
        let result = f(store, session);
        let (store, session) = Undo::commit(guard);
        store.rr.session = Some(session);
        result
    }

    /// The `rr_enter` builtin, which the trampolines of record/replay engines
    /// call while the store records, where `caller` is the calling instance.
    /// Returns the call's ID, or [`NOT_RECORDED`].
    ///
    /// # Safety
    ///
    /// `func` must be a valid function reference that this store owns, and
    /// `raw` must point to initialized slots of its parameter types, whose
    /// function references this store owns.
    pub(crate) unsafe fn rr_enter(
        &mut self,
        caller: InstanceId,
        func: NonNull<VMFuncRef>,
        raw: *const ValRaw,
        kind: RrCallKind,
    ) -> Result<u32> {
        // The host calls component functions with the store's dummy instance
        // as their caller, which is not a call by Wasm.
        let host_to_host = kind == RrCallKind::WasmToHost && self.instance_is_dummy(caller);
        if !self.rr.recording() || host_to_host {
            return Ok(NOT_RECORDED);
        }
        // SAFETY: inherited from this function's contract.
        let result = unsafe { self.rr_record_enter(func, raw, kind) };
        self.rr_poison_on_err(result)
    }

    /// # Safety
    ///
    /// As for [`StoreOpaque::rr_enter`].
    unsafe fn rr_record_enter(
        &mut self,
        func: NonNull<VMFuncRef>,
        raw: *const ValRaw,
        kind: RrCallKind,
    ) -> Result<u32> {
        // SAFETY: inherited from this function's contract.
        let func = unsafe { func.as_ref() };
        let direction = match kind {
            RrCallKind::HostToWasm => Direction::ToWasm,
            RrCallKind::WasmToHost => Direction::ToHost,
        };
        self.rr_cross_boundary(direction)?;
        let id = self.rr_session().objects.find_func_ref(func)?;
        // SAFETY: inherited from this function's contract.
        let args = unsafe { self.rr_values_from_raw(id, raw, false, direction)? };
        self.rr_with_session(|store, session| {
            session.import_refs(store, &args)?;
            let recording = session.mode.recording();
            let call = recording.next_call;
            recording.next_call = call
                .checked_add(1)
                .filter(|c| *c != NOT_RECORDED)
                .ok_or_else(|| format_err!("too many recorded calls"))?;
            let call = RecordedCall::from_u32(call);
            let tag = match kind {
                RrCallKind::WasmToHost => Tag::EnterHost,
                RrCallKind::HostToWasm => Tag::EnterWasm,
            };
            session.record(tag, |w, refs| {
                w.encode(&id)?;
                w.encode(&call)?;
                w.values(&args, store, refs)
            })?;
            session.mode.recording().outstanding.push((call, id))?;
            Ok(call.as_u32())
        })
    }

    /// The `rr_leave` builtin, which records the return of `call` from
    /// [`StoreOpaque::rr_enter`]. If not `succeeded` then the call fails with
    /// the error that is being raised.
    ///
    /// # Safety
    ///
    /// `call` must be what `rr_enter` returned for this call in this store. If
    /// `succeeded` then `raw` must point to initialized slots of the result
    /// types of the function that was passed to `rr_enter`, whose function
    /// references this store owns.
    pub(crate) unsafe fn rr_leave(
        &mut self,
        call: u32,
        raw: *const ValRaw,
        kind: RrCallKind,
        succeeded: bool,
    ) -> Result<()> {
        if call == NOT_RECORDED {
            return Ok(());
        }
        let call = RecordedCall::from_u32(call);
        if succeeded {
            // SAFETY: inherited from this function's contract.
            let recorded = unsafe { self.rr_record_leave(call, raw, Ok(()), kind) };
            return self.rr_poison_on_err(recorded);
        }
        // A host panic is not recorded; it propagates through the recording.
        let Some(failure) = crate::runtime::vm::pending_unwind_failure() else {
            return Ok(());
        };
        // SAFETY: inherited from this function's contract.
        let recorded =
            failure.and_then(|f| unsafe { self.rr_record_leave(call, raw, Err(&f), kind) });
        // A failing call keeps its own error; the poisoned recording reports
        // this one.
        let _ = self.rr_poison_on_err(recorded);
        Ok(())
    }

    /// # Safety
    ///
    /// As for [`StoreOpaque::rr_leave`], where the call succeeded if `result`
    /// is `Ok`.
    unsafe fn rr_record_leave(
        &mut self,
        call: RecordedCall,
        raw: *const ValRaw,
        result: Result<(), &Failure>,
        kind: RrCallKind,
    ) -> Result<()> {
        // The recording may have ended while this call was unfinished.
        if !self.rr.recording() {
            return Ok(());
        }
        let direction = match kind {
            RrCallKind::HostToWasm => Direction::ToHost,
            RrCallKind::WasmToHost => Direction::ToWasm,
        };
        self.rr_cross_boundary(direction)?;
        let outstanding = &self.rr_session().mode.recording().outstanding;
        let position = outstanding
            .iter()
            .position(|(c, _)| *c == call)
            .ok_or_else(|| format_err!("return without recorded call"))?;
        let func = outstanding[position].1;
        // An exception that a call threw passes in the same direction as its
        // results would have.
        let exception = match result {
            Err(Failure::Exception(_)) => self.peek_pending_exception_raw(),
            _ => 0,
        };
        let results = match result {
            // SAFETY: inherited from this function's contract, as `func` is
            // the function that was passed to `rr_enter`.
            Ok(()) => Ok(unsafe { self.rr_values_from_raw(func, raw, true, direction)? }),
            Err(failure) => Err(match direction {
                Direction::ToWasm => failure,
                Direction::ToHost => failure.returned_to_host(),
            }),
        };
        if let Direction::ToHost = direction {
            self.rr_create_handle(exception)?;
        }
        self.rr_with_session(|store, session| {
            if let Ok(results) = &results {
                session.import_refs(store, results)?;
            }
            let tag = match kind {
                RrCallKind::WasmToHost => Tag::LeaveHost,
                RrCallKind::HostToWasm => Tag::LeaveWasm,
            };
            session.record(tag, |w, refs| {
                w.encode(&call)?;
                let results = results.as_ref().map(|r| &r[..]).map_err(|f| *f);
                w.outcome(results, exception, store, refs)
            })?;
            session.mode.recording().outstanding.swap_remove(position);
            Ok(())
        })
    }
}
