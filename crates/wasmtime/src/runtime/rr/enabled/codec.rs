//! Wire format. All lengths and numbers are little endian.
//!
//! A trace begins with a header, `WTRR` and the format's [`VERSION`] as a
//! `u32`, and then is a sequence of records, each with a one-byte [`Tag`] and
//! a four-byte payload length.
//!
//! Traces are written with a [`Writer`] and read with a [`Reader`], whose
//! methods correspond to each other. Types with an encoding implement
//! [`Codec`], which pairs their encoding and decoding. The kinds of things in
//! traces, such as records, are enums whose variants are encoded as one byte
//! each (see `byte_enum!`).
//!
//! # Compatibility
//!
//! A trace that an older version of Wasmtime recorded must always replay
//! correctly in a newer one. So once released, the encodings of records, and
//! of everything in them, must not change. The format evolves as the core Wasm
//! binary format does, by giving meaning to what was previously invalid:
//!
//! * A new kind of record, or a new variant of anything that a byte encodes,
//!   gets a new tag value.
//! * An encoding that must change gets a new tag value; the old one is then still
//!   read in a compatible way.
//! * Tag values are never reused for something else.
//!
//! Readers reject everything that they do not know, such as a record with a
//! tag from a newer version of Wasmtime, so that newer traces fail cleanly
//! rather than replaying incorrectly. None of this changes [`VERSION`].

use super::{Checksum, Handles, Objects, RecordedType};
use crate::prelude::*;
use crate::store::StoreOpaque;
use crate::{
    FieldType, Func, HeapTopType, HeapType, Mutability, OutOfMemory, RefType, StorageType, Trap,
    Val, ValType,
};
use core::fmt;

/// The first bytes of a trace.
const MAGIC: &[u8; 4] = b"WTRR";

/// The version of the format.
///
/// This changes only if the format must be redesigned in a way that the rules
/// above can't accommodate, so that older versions of Wasmtime reject newer
/// traces up front. Newer versions must then still replay traces of every
/// older version.
pub(super) const VERSION: u32 = 14;

/// The length of a trace's header.
pub(super) const HEADER_LEN: usize = MAGIC.len() + 4;

/// Defines a field-less enum, each of whose variants is encoded as its
/// discriminant, one byte. Decoding rejects any other byte, as from a newer
/// version of the format. These bytes must not change once released.
macro_rules! byte_enum {
    (
        $(#[$attr:meta])*
        pub(super) enum $name:ident ($what:literal) {
            $($(#[$vattr:meta])* $variant:ident = $byte:literal,)*
        }
    ) => {
        $(#[$attr])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub(super) enum $name {
            $($(#[$vattr])* $variant = $byte,)*
        }

        impl Codec for $name {
            fn encode(&self, writer: &mut Writer<'_>) -> Result<()> {
                writer.u8(*self as u8)
            }

            fn decode(reader: &mut Reader<'_>) -> Result<Self> {
                match reader.u8()? {
                    $($byte => Ok(Self::$variant),)*
                    byte => bail!(
                        "unknown {} {byte} in record/replay trace, which may be from a newer \
                         version of Wasmtime",
                        $what,
                    ),
                }
            }
        }
    };
}
pub(super) use byte_enum;

byte_enum! {
    /// The kind of a record.
    pub(super) enum Tag("record") {
        /// The end of the trace.
        End = 0,
        /// A call from the host into Wasm: `[function ID, call ID, arguments]`.
        EnterWasm = 1,
        /// The return of a call into Wasm: `[call ID, outcome]`.
        LeaveWasm = 2,
        /// A call from Wasm to the host: `[function ID, call ID, arguments]`.
        EnterHost = 3,
        /// The return of a call to the host: `[call ID, outcome]`.
        LeaveHost = 4,
        /// A write to a memory by the host: `[memory ID, offset, bytes]`.
        MemoryWrite = 5,
        /// A memory's growth by the host: `[memory ID, new size in bytes]`.
        MemoryResize = 6,
        /// A host function's definition: `[n, kind]`, and then its type as
        /// [`FuncTypeKind`] describes. This defines `FuncId::Host(n)`, where `n`
        /// is the number of host functions that the trace defined before it.
        Host = 7,
        /// A module's first instantiation: `[id, SHA-256 of its bytecode, source]`,
        /// and then as [`ModuleSource`] describes.
        Module = 8,
        /// An instance's creation: `[id, module id, imports]`, where `id` is the
        /// number of instances created before it, and each import is the
        /// `FuncId` or `EntityId` of its object.
        Instance = 9,
        /// A global that the host created: `[n, type, mutability, value]`. Like
        /// `Host`, this defines `EntityId::Host(n)` among globals.
        Global = 10,
        /// A memory that the host created: `[n, type]`. Like `Host`, this
        /// defines `EntityId::Host(n)` among memories.
        Memory = 11,
        /// A table that the host created: `[n, type, initial element]`. Like
        /// `Host`, this defines `EntityId::Host(n)` among tables.
        Table = 12,
        /// A guest's `memory.grow` or `table.grow`: `[growth, succeeded]`; see
        /// `growth::Growth`. These come between the records of the guest's
        /// calls to and returns from the host, where the guest grew.
        GuestGrowth = 13,
        /// The host's write to a global: `[global ID, value]`.
        GlobalWrite = 14,
        /// Output that the embedder recorded: `[channel, bytes]`. The
        /// embedder chooses the channels and what their bytes mean.
        Output = 15,
        /// A concrete type of GC object or function: `[id, kind]`, and then as
        /// [`TypeKind`] describes. These form the index space of types in the
        /// trace's value types.
        Type = 16,
        /// The host's allocation of an object, for the next handle: `[kind]`, and
        /// then as [`AllocKind`] describes.
        Alloc = 17,
        /// The release of a GC handle: `[handle]`.
        Release = 18,
        /// A tag that the host created: `[n of its ID, type]`.
        ExceptionTag = 19,
        /// The host's read of a reference to an object, for the next handle:
        /// `[kind]`, and then as [`ReadKind`] describes.
        Read = 20,
        /// The host's write to a field or element: `[handle, index, value]`.
        ObjectWrite = 21,
        /// The host's write of one value to a table: `[table ID, start, length,
        /// value]`.
        TableFill = 22,
        /// A table's growth by the host: `[table ID, new size, value of new
        /// elements]`.
        TableGrow = 23,
        /// The host's copy between tables: `[destination table ID, start, source
        /// table ID, start, length]`.
        TableCopy = 24,
    }
}

byte_enum! {
    /// The kind of a [`Tag::Type`] record.
    pub(super) enum TypeKind("kind of type") {
        /// `[module ID, index of a type in it]`.
        Module = 0,
        /// `[finality, supertype, params, results]`, where the supertype is
        /// zero, or one more than its ID, as for the others.
        Func = 1,
        /// `[finality, supertype, fields]`.
        Struct = 2,
        /// `[finality, supertype, field]`.
        Array = 3,
    }
}

byte_enum! {
    /// The kind of a [`Tag::Alloc`] record.
    pub(super) enum AllocKind("kind of allocation") {
        /// An `externref`, with nothing more, as the guest can't observe host
        /// data.
        Extern = 0,
        /// `[type, fields]`.
        Struct = 1,
        /// `[type, length, value of all elements or of each]`.
        Array = 2,
        /// `[type, bytes]`.
        Bytes = 3,
        /// `[tag ID, fields]`.
        Exn = 4,
    }
}

byte_enum! {
    /// The kind of a [`Tag::Read`] record.
    pub(super) enum ReadKind("kind of read") {
        /// `[global ID]`.
        Global = 0,
        /// `[table ID, index]`.
        Table = 1,
        /// `[handle, index of a field or element]`.
        Object = 2,
    }
}

byte_enum! {
    /// How a [`Tag::Host`] record gives the function's type.
    pub(super) enum FuncTypeKind("kind of function type") {
        /// As `[parameter types, result types]`.
        Inline = 0,
    }
}

byte_enum! {
    /// Where the bytecode of a module in a [`Tag::Module`] record comes from.
    pub(super) enum ModuleSource("module source") {
        /// The embedder provides it, by its checksum; see
        /// `Trace::module_checksums`.
        Provided = 0,
        /// The trace embeds it, as `[length, bytecode]`. Traces embed the
        /// modules that Wasmtime generates, such as a component's adapter
        /// modules, which another version of Wasmtime may generate
        /// differently.
        Embedded = 1,
    }
}

pub(super) const UNSUPPORTED: &str =
    "record/replay does not support continuation references at boundaries";

/// A type that has an encoding in traces.
pub(super) trait Codec: Sized {
    fn encode(&self, writer: &mut Writer<'_>) -> Result<()>;
    fn decode(reader: &mut Reader<'_>) -> Result<Self>;
}

/// The types of values that cross the record/replay boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    I32,
    I64,
    F32,
    F64,
    V128,
    /// A function reference.
    FuncRef {
        nullable: bool,
    },
    /// A reference to a GC object, or an `i31ref`.
    GcRef {
        nullable: bool,
    },
    /// Continuation references, which functions may use internally but which
    /// cannot cross the record/replay boundary.
    Unsupported,
}

impl Kind {
    pub fn new(ty: &ValType) -> Self {
        match ty {
            ValType::I32 => Self::I32,
            ValType::I64 => Self::I64,
            ValType::F32 => Self::F32,
            ValType::F64 => Self::F64,
            ValType::V128 => Self::V128,
            ValType::Ref(r) => {
                let nullable = r.is_nullable();
                match r.heap_type().top() {
                    HeapTopType::Func => Self::FuncRef { nullable },
                    HeapTopType::Any | HeapTopType::Extern | HeapTopType::Exn => {
                        Self::GcRef { nullable }
                    }
                    HeapTopType::Cont => Self::Unsupported,
                }
            }
        }
    }
}

/// Abstract heap types, as encoded in the Wasm binary format.
fn abstract_heap_types() -> [(u8, HeapType); 12] {
    [
        (0x70, HeapType::Func),
        (0x6f, HeapType::Extern),
        (0x6e, HeapType::Any),
        (0x6d, HeapType::Eq),
        (0x6c, HeapType::I31),
        (0x6b, HeapType::Struct),
        (0x6a, HeapType::Array),
        (0x69, HeapType::Exn),
        (0x73, HeapType::NoFunc),
        (0x72, HeapType::NoExtern),
        (0x71, HeapType::None),
        (0x74, HeapType::NoExn),
    ]
}

impl Codec for Checksum {
    fn encode(&self, writer: &mut Writer<'_>) -> Result<()> {
        writer.bytes(self)
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(reader.take(32)?.try_into().unwrap())
    }
}

/// Appends to a trace, or to a buffer in the format of part of one.
pub(super) struct Writer<'a> {
    bytes: &'a mut TryVec<u8>,
}

impl<'a> Writer<'a> {
    pub fn new(bytes: &'a mut TryVec<u8>) -> Self {
        Self { bytes }
    }

    /// Appends raw bytes.
    pub fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.bytes.extend_from_slice(bytes)?;
        Ok(())
    }

    pub fn u8(&mut self, value: u8) -> Result<()> {
        self.bytes.push(value)?;
        Ok(())
    }

    pub fn u32(&mut self, value: u32) -> Result<()> {
        self.bytes(&value.to_le_bytes())
    }

    pub fn u64(&mut self, value: u64) -> Result<()> {
        self.bytes(&value.to_le_bytes())
    }

    pub fn bool(&mut self, value: bool) -> Result<()> {
        self.u8(u8::from(value))
    }

    pub fn encode<T: Codec>(&mut self, value: &T) -> Result<()> {
        value.encode(self)
    }

    /// Writes a length-prefixed sequence of bytes that `body` writes.
    pub fn blob(&mut self, body: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let start = self.bytes.len();
        self.u32(0)?;
        let result = body(self).and_then(|()| {
            let len = u32::try_from(self.bytes.len() - start - 4)?;
            self.bytes[start..start + 4].copy_from_slice(&len.to_le_bytes());
            Ok(())
        });
        if result.is_err() {
            self.bytes.truncate(start);
        }
        result
    }

    /// Writes a record, whose payload `body` writes. On error, nothing is
    /// written.
    pub fn record(&mut self, tag: Tag, body: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let start = self.bytes.len();
        self.encode(&tag)?;
        let result = self.blob(body);
        if result.is_err() {
            self.bytes.truncate(start);
        }
        result
    }

    /// Writes a trace's header.
    pub fn header(&mut self) -> Result<()> {
        self.bytes(MAGIC)?;
        self.u32(VERSION)
    }

    /// Writes a memory's or table's limits.
    pub fn limits(&mut self, min: u64, max: Option<u64>) -> Result<()> {
        self.u64(min)?;
        self.bool(max.is_some())?;
        self.u64(max.unwrap_or_default())
    }

    /// Writes a value type in the encoding of a `valtype` in the Wasm binary
    /// format, in which the trace's concrete types are the index space of
    /// types.
    pub fn val_type(&mut self, ty: &ValType, objects: &Objects) -> Result<()> {
        let ty = match ty {
            ValType::I32 => return self.u8(0x7f),
            ValType::I64 => return self.u8(0x7e),
            ValType::F32 => return self.u8(0x7d),
            ValType::F64 => return self.u8(0x7c),
            ValType::V128 => return self.u8(0x7b),
            ValType::Ref(ty) => ty,
        };
        let abstract_ = abstract_heap_types()
            .into_iter()
            .find(|(_, abstract_)| HeapType::eq(abstract_, ty.heap_type()));
        if let Some((code, _)) = abstract_ {
            if !ty.is_nullable() {
                self.u8(0x64)?;
            }
            return self.u8(code);
        }
        let mut id = objects.find_type(ty.heap_type())?.as_u32();
        self.u8(if ty.is_nullable() { 0x63 } else { 0x64 })?;
        // Signed LEB128, of a nonnegative number.
        while id >= 0x40 {
            self.u8(u8::try_from(id & 0x7f)? | 0x80)?;
            id >>= 7;
        }
        self.u8(u8::try_from(id)?)
    }

    /// Writes a field type in the encoding of a `fieldtype` in the Wasm binary
    /// format.
    pub fn field_type(&mut self, ty: &FieldType, objects: &Objects) -> Result<()> {
        match ty.element_type() {
            StorageType::I8 => self.u8(0x78)?,
            StorageType::I16 => self.u8(0x77)?,
            StorageType::ValType(ty) => self.val_type(ty, objects)?,
        }
        self.bool(ty.mutability().is_var())
    }

    /// Writes a list of value types.
    pub fn val_types(
        &mut self,
        types: impl ExactSizeIterator<Item = ValType>,
        objects: &Objects,
    ) -> Result<()> {
        self.u32(u32::try_from(types.len())?)?;
        for ty in types {
            self.val_type(&ty, objects)?;
        }
        Ok(())
    }

    /// Writes a value, of a type that [`Kind`] supports, whose references are
    /// registered in `refs`.
    pub fn value(&mut self, value: &Val, store: &StoreOpaque, refs: Refs<'_>) -> Result<()> {
        match value {
            Val::I32(v) => self.u32(*v as u32),
            Val::I64(v) => self.u64(*v as u64),
            Val::F32(bits) => self.u32(*bits),
            Val::F64(bits) => self.u64(*bits),
            Val::V128(v) => self.bytes(&v.as_u128().to_le_bytes()),
            Val::FuncRef(func) => {
                let id = func.map(|f| refs.objects.find_func(store, f)).transpose()?;
                self.encode(&id)
            }
            Val::AnyRef(_) | Val::ExternRef(_) | Val::ExnRef(_) => {
                self.u64(refs.handles.encode(gc_val_raw(value, store)?)?)
            }
            Val::ContRef(_) => bail!(UNSUPPORTED),
        }
    }

    pub fn values(&mut self, values: &[Val], store: &StoreOpaque, refs: Refs<'_>) -> Result<()> {
        values
            .iter()
            .try_for_each(|value| self.value(value, store, refs))
    }

    /// Writes how a call returned: whether it succeeded, then its results
    /// or its [`Failure`].
    ///
    /// `exception` is the raw reference to the exception that a call threw,
    /// which has a handle, or zero if the host did not see it.
    pub fn outcome(
        &mut self,
        outcome: Result<&[Val], &Failure>,
        exception: u32,
        store: &StoreOpaque,
        refs: Refs<'_>,
    ) -> Result<()> {
        self.bool(outcome.is_ok())?;
        match outcome {
            Ok(results) => self.values(results, store, refs),
            // An exception that the host saw has a handle.
            Err(Failure::Exception(None)) if exception != 0 => {
                let handle = refs.handles.encode(exception)?;
                self.encode(&Failure::Exception((handle != 0).then_some(handle)))
            }
            Err(failure) => self.encode(failure),
        }
    }
}

/// How a call failed, as far as traces reproduce it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    Trap(Trap),
    /// Any other error, of which only the root cause's message is reproduced:
    /// context, such as a Wasm backtrace, depends on the activation's callers
    /// and runtime configuration.
    Error(String),
    /// An exception that is being thrown (a `ThrownException`), with the
    /// handle of the exception if the host saw it, which [`Writer::outcome`]
    /// fills in. Replay gives the exception a handle only if the recording
    /// did, as it is otherwise unreachable from the host.
    Exception(Option<u64>),
}

impl Failure {
    pub fn new(e: &Error) -> Result<Self> {
        Ok(if e.is::<crate::ThrownException>() {
            Self::Exception(None)
        } else if let Some(trap) = e.downcast_ref::<Trap>() {
            Self::Trap(*trap)
        } else {
            Self::error(e.root_cause())?
        })
    }

    pub fn error(message: &dyn fmt::Display) -> Result<Self> {
        struct Message {
            text: String,
            oom: Option<OutOfMemory>,
        }
        impl fmt::Write for Message {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                if self.text.try_reserve(s.len()).is_err() {
                    self.oom = Some(OutOfMemory::new(self.text.len() + s.len()));
                    return Err(fmt::Error);
                }
                self.text.push_str(s);
                Ok(())
            }
        }
        let mut m = Message {
            text: String::new(),
            oom: None,
        };
        match fmt::write(&mut m, format_args!("{message}")) {
            Ok(()) => Ok(Self::Error(m.text)),
            Err(e) => Err(match m.oom {
                Some(oom) => Error::new(oom),
                None => Error::new(e),
            }),
        }
    }

    /// This failure as a trace records it for a call into Wasm that returns to
    /// the host.
    ///
    /// Traces record execution at the level of core Wasm. In calls
    /// into core Wasm, an uncaught exception is simply returned as
    /// such into the host.
    ///
    /// When making a call into the component, Wasmtime's runtime
    /// translates an uncaught exception at the boundary into a trap.
    ///
    /// Since we record the "lowered" execution into core Wasm, we
    /// record the exception here, undoing the
    /// translation-to-trap. That lets replay (which happens at the
    /// core Wasm level) match the execution without divergence.
    pub fn returned_to_host(&self) -> &Self {
        const EXCEPTION: &Failure = &Failure::Exception(None);
        match self {
            Self::Trap(Trap::UncaughtException) => EXCEPTION,
            failure => failure,
        }
    }
}

byte_enum! {
    /// The kind of a [`Failure`].
    pub(super) enum FailureKind("kind of failure") {
        /// Details: the trap's code, as in the C API's `wasmtime_trap_code_t`,
        /// which is stable.
        Trap = 0,
        /// Details: the error's message.
        Error = 1,
        /// An exception that the host did not see, and so has no handle: no
        /// details.
        Exception = 2,
        /// An exception that the host saw. Details: its handle.
        ExceptionRef = 3,
    }
}

/// A failure is encoded as its [`FailureKind`], then its details.
impl Codec for Failure {
    fn encode(&self, writer: &mut Writer<'_>) -> Result<()> {
        match self {
            Self::Trap(trap) => {
                writer.encode(&FailureKind::Trap)?;
                writer.u8(*trap as u8)
            }
            Self::Error(message) => {
                writer.encode(&FailureKind::Error)?;
                writer.blob(|w| w.bytes(message.as_bytes()))
            }
            Self::Exception(None) => writer.encode(&FailureKind::Exception),
            Self::Exception(Some(handle)) => {
                writer.encode(&FailureKind::ExceptionRef)?;
                writer.u64(*handle)
            }
        }
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.decode()? {
            FailureKind::Trap => Self::Trap(
                Trap::from_u8(reader.u8()?)
                    .ok_or_else(|| format_err!("invalid trap code in trace"))?,
            ),
            FailureKind::Error => Self::Error(core::str::from_utf8(reader.blob()?.rest())?.into()),
            FailureKind::Exception => Self::Exception(None),
            FailureKind::ExceptionRef => {
                let handle = reader.u64()?;
                ensure!(handle != 0, "null exception handle in trace");
                Self::Exception(Some(handle))
            }
        })
    }
}

/// The raw bits of a GC reference value, or zero for null.
pub(super) fn gc_val_raw(value: &Val, store: &StoreOpaque) -> Result<u32> {
    let gc_ref = match value {
        Val::AnyRef(r) => r.as_ref().map(|r| r.try_gc_ref(store)).transpose()?,
        Val::ExternRef(r) => r.as_ref().map(|r| r.try_gc_ref(store)).transpose()?,
        Val::ExnRef(r) => r.as_ref().map(|r| r.try_gc_ref(store)).transpose()?,
        _ => unreachable!("not a GC reference"),
    };
    Ok(gc_ref.map_or(0, |r| r.as_raw_u32()))
}

/// Encodes references in values.
#[derive(Clone, Copy)]
pub(super) struct Refs<'a> {
    pub objects: &'a Objects,
    pub handles: &'a Handles,
}

/// How a call returned, as read from the trace.
pub(super) enum Outcome {
    Returned(TryVec<Val>),
    Failed(Error),
    /// It threw the exception with this handle, or one that the host did not
    /// see.
    Threw(u64),
}

/// A cursor over the bytes of a trace or of a record.
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self::at(bytes, 0)
    }

    pub fn at(bytes: &'a [u8], position: usize) -> Self {
        Self { bytes, position }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    /// All bytes, regardless of what has been read.
    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Reads all remaining bytes.
    pub fn rest(&mut self) -> &'a [u8] {
        let rest = &self.bytes[self.position..];
        self.position = self.bytes.len();
        rest
    }

    /// The tag of the next record, if any.
    pub fn peek_tag(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .ok_or_else(|| format_err!("trace length overflow"))?;
        let result = self.bytes.get(self.position..end).ok_or_else(|| {
            format_err!("truncated record/replay trace at byte {}", self.position)
        })?;
        self.position = end;
        Ok(result)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => bail!("invalid boolean in trace"),
        }
    }

    pub fn decode<T: Codec>(&mut self) -> Result<T> {
        T::decode(self)
    }

    /// Reads a [`Writer::blob`].
    pub fn blob(&mut self) -> Result<Reader<'a>> {
        let len = usize::try_from(self.u32()?)?;
        Ok(Reader::new(self.take(len)?))
    }

    /// Reads a [`Writer::header`], checking that this reads its version.
    pub fn header(&mut self) -> Result<()> {
        ensure!(
            self.take(MAGIC.len()).ok() == Some(MAGIC),
            "not a record/replay trace"
        );
        let version = self.u32()?;
        ensure!(
            version == VERSION,
            "unsupported record/replay trace format version {version}: this version of \
             Wasmtime replays version {VERSION}"
        );
        Ok(())
    }

    /// Reads a [`Writer::record`]: its tag and a reader of its payload.
    pub fn record(&mut self) -> Result<(Tag, Reader<'a>)> {
        let tag = self.decode()?;
        let body = self.blob()?;
        Ok((tag, body))
    }

    pub fn end(&self) -> Result<()> {
        ensure!(
            self.position == self.bytes.len(),
            "unexpected trailing trace data"
        );
        Ok(())
    }

    /// Reads [`Writer::limits`].
    pub fn limits(&mut self) -> Result<(u64, Option<u64>)> {
        let min = self.u64()?;
        let has_max = self.bool()?;
        let max = self.u64()?;
        Ok((min, has_max.then_some(max)))
    }

    /// Reads [`Writer::val_type`].
    pub fn val_type(&mut self, objects: &Objects) -> Result<ValType> {
        let ref_type = |nullable, heap| ValType::Ref(RefType::new(nullable, heap));
        let find_abstract = |code| {
            let mut types = abstract_heap_types().into_iter();
            types.find_map(|(c, ty)| (c == code).then_some(ty))
        };
        let code = self.u8()?;
        Ok(match code {
            0x7f => ValType::I32,
            0x7e => ValType::I64,
            0x7d => ValType::F32,
            0x7c => ValType::F64,
            0x7b => ValType::V128,
            0x63 | 0x64 => {
                let next = self.u8()?;
                if let Some(heap) = find_abstract(next) {
                    ensure!(code == 0x64, "invalid value type in trace");
                    return Ok(ref_type(false, heap));
                }
                let mut byte = next;
                let mut id = u32::from(byte & 0x7f);
                let mut shift = 0;
                while byte & 0x80 != 0 {
                    byte = self.u8()?;
                    shift += 7;
                    let bits = u32::from(byte & 0x7f);
                    ensure!(shift < 28 || bits < 8, "invalid value type in trace");
                    id |= bits.checked_shl(shift).unwrap_or(0);
                }
                let ty = objects.types.get(RecordedType::from_u32(id));
                let ty = ty.ok_or_else(|| format_err!("invalid type ID in trace"))?;
                ref_type(code == 0x63, ty.clone())
            }
            code => match find_abstract(code) {
                Some(heap) => ref_type(true, heap),
                None => bail!("invalid value type in trace"),
            },
        })
    }

    /// Reads [`Writer::field_type`].
    pub fn field_type(&mut self, objects: &Objects) -> Result<FieldType> {
        let storage = match self.peek_tag() {
            Some(0x78) => StorageType::I8,
            Some(0x77) => StorageType::I16,
            _ => StorageType::ValType(self.val_type(objects)?),
        };
        if !matches!(storage, StorageType::ValType(_)) {
            self.u8()?;
        }
        let mutability = if self.bool()? {
            Mutability::Var
        } else {
            Mutability::Const
        };
        Ok(FieldType::new(mutability, storage))
    }

    /// Reads [`Writer::val_types`].
    pub fn val_types(&mut self, objects: &Objects) -> Result<TryVec<ValType>> {
        let len = self.u32()?;
        let mut types = TryVec::new();
        for _ in 0..len {
            types.push(self.val_type(objects)?)?;
        }
        Ok(types)
    }

    /// Reads [`Writer::value`], of type `ty`. A GC reference is unrooted.
    pub fn value(&mut self, ty: &ValType, store: &StoreOpaque) -> Result<Val> {
        let objects = store.rr_objects();
        let value = match Kind::new(ty) {
            Kind::I32 => Val::I32(self.u32()? as i32),
            Kind::I64 => Val::I64(self.u64()? as i64),
            Kind::F32 => Val::F32(self.u32()?),
            Kind::F64 => Val::F64(self.u64()?),
            Kind::V128 => Val::V128(u128::from_le_bytes(self.take(16)?.try_into().unwrap()).into()),
            Kind::FuncRef { .. } => {
                let func: Option<Func> = objects.decode_ref(self.decode()?)?;
                Val::FuncRef(func)
            }
            Kind::GcRef { .. } => {
                let ValType::Ref(ref_ty) = ty else {
                    unreachable!()
                };
                let gc_ref = store.rr_handles().decode(self.u64()?)?;
                store.rr_gc_val(ref_ty, gc_ref.as_ref())?
            }
            Kind::Unsupported => bail!(UNSUPPORTED),
        };
        value
            .ensure_matches_ty(store, ty)
            .context("value of the wrong type in trace")?;
        Ok(value)
    }

    /// Reads [`Writer::values`], of types `types`.
    pub fn values(&mut self, types: &[ValType], store: &StoreOpaque) -> Result<TryVec<Val>> {
        let mut values = TryVec::with_capacity(types.len())?;
        for ty in types {
            values.push(self.value(ty, store)?)?;
        }
        Ok(values)
    }

    /// Reads the [`Failure`] of a [`Writer::outcome`], or `None` if the call
    /// succeeded, without reading its results.
    pub fn failure(&mut self) -> Result<Option<Failure>> {
        if self.bool()? {
            return Ok(None);
        }
        Ok(Some(self.decode()?))
    }

    /// Reads [`Writer::outcome`], whose results have types `types`, which
    /// must be the rest of the record.
    pub fn outcome(&mut self, types: &[ValType], store: &StoreOpaque) -> Result<Outcome> {
        let outcome = if self.bool()? {
            Outcome::Returned(self.values(types, store)?)
        } else {
            match self.decode()? {
                Failure::Trap(trap) => Outcome::Failed(trap.into()),
                Failure::Error(message) => Outcome::Failed(format_err!("{message}")),
                Failure::Exception(handle) => Outcome::Threw(handle.unwrap_or(0)),
            }
        };
        self.end()?;
        Ok(outcome)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types_use_the_wasm_binary_encoding() -> Result<()> {
        use wasmparser::{RefType as R, ValType as V};

        let objects = Objects::default();
        for (ty, wasm) in [
            (ValType::I32, V::I32),
            (ValType::I64, V::I64),
            (ValType::F32, V::F32),
            (ValType::F64, V::F64),
            (ValType::V128, V::V128),
            (ValType::FUNCREF, V::FUNCREF),
            (
                ValType::Ref(RefType::new(false, HeapType::Func)),
                V::Ref(R::FUNC),
            ),
            (ValType::EXTERNREF, V::EXTERNREF),
            (ValType::ANYREF, V::Ref(R::ANYREF)),
            (
                ValType::Ref(RefType::new(false, HeapType::Struct)),
                V::Ref(R::STRUCT),
            ),
            (ValType::EXNREF, V::EXNREF),
            (ValType::NULLREF, V::Ref(R::NULLREF)),
        ] {
            let mut bytes = TryVec::new();
            Writer::new(&mut bytes).val_type(&ty, &objects)?;
            let mut reader = Reader::new(&bytes);
            let decoded = reader.val_type(&objects)?;
            reader.end()?;
            assert!(ValType::eq(&decoded, &ty));
            let mut reader = wasmparser::BinaryReader::new(&bytes, 0);
            assert_eq!(reader.read::<V>()?, wasm);
            assert!(reader.eof());
        }
        Ok(())
    }
}
