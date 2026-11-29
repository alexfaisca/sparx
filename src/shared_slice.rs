use crossbeam::utils::CachePadded;
use memmap2::{Mmap, MmapMut, MmapOptions};
use std::{
    fmt::Debug,
    fs::{File, OpenOptions},
    mem::{ManuallyDrop, size_of},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Writes a map's changes back to its file. `msync` of 0 bytes is a no-op on Linux but `EINVAL`
/// on macOS, and an empty map has nothing to write, so it's skipped.
pub(crate) fn flush_mmap(mmap: &MmapMut) -> std::io::Result<()> {
    if mmap.is_empty() {
        Ok(())
    } else {
        mmap.flush()
    }
}

/// [`flush_mmap`], without waiting for the writes to finish.
pub(crate) fn flush_mmap_async(mmap: &MmapMut) -> std::io::Result<()> {
    if mmap.is_empty() {
        Ok(())
    } else {
        mmap.flush_async()
    }
}

/// Where an algorithm keeps its working memory: arrays rewritten as it runs (*HyperBall*'s
/// counters, say), as opposed to the graph, which is always memory mapped from its cache files.
///
/// [`Disk`](Self::Disk) maps them from files in the graph's cache, as the graph: they may be larger
/// than RAM, but whatever the algorithm rewrites is written back to the disk again and again (the
/// kernel flushes a shared mapping's dirty pages within seconds, and throttles the writing threads
/// once there are too many), so its speed is the disk's once they don't fit the kernel's dirty
/// page limits. [`Ram`](Self::Ram) keeps them in anonymous memory, never written back (but
/// swapped out under memory pressure, and so slower than [`Disk`](Self::Disk) when they don't fit
/// RAM). Results kept in the cache are written to it once, at the end, either way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryPolicy {
    /// [`Ram`](Self::Ram) when the working memory takes at most half the memory available (see
    /// [`fits_in_memory`]), [`Disk`](Self::Disk) otherwise, or when the memory available is
    /// unknown.
    #[default]
    Auto,
    /// Anonymous memory, whatever its size.
    Ram,
    /// Memory mapped files in the graph's cache.
    Disk,
}

impl MemoryPolicy {
    /// Whether working memory of `bytes` is kept in RAM: under [`Auto`](Self::Auto), whether
    /// it fits what's left of the RAM working memory may take (see [`ram_left`]).
    pub fn in_ram(self, bytes: usize) -> bool {
        match self {
            MemoryPolicy::Ram => true,
            MemoryPolicy::Disk => false,
            MemoryPolicy::Auto => ram_left().is_some_and(|left| bytes <= left),
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            MemoryPolicy::Auto => 0,
            MemoryPolicy::Ram => 1,
            MemoryPolicy::Disk => 2,
        }
    }

    const fn from_u8(value: u8) -> Self {
        match value {
            1 => MemoryPolicy::Ram,
            2 => MemoryPolicy::Disk,
            _ => MemoryPolicy::Auto,
        }
    }
}

impl std::str::FromStr for MemoryPolicy {
    type Err = String;

    /// `auto`, `ram` or `disk` (in any case).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(MemoryPolicy::Auto),
            "ram" => Ok(MemoryPolicy::Ram),
            "disk" => Ok(MemoryPolicy::Disk),
            _ => Err(format!(
                "unknown memory policy {s:?}: expected 'auto', 'ram' or 'disk'"
            )),
        }
    }
}

/// The policy set by [`set_memory_policy`], if any (`u8::MAX` if none).
static MEMORY_POLICY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// The environment variable [`memory_policy`] defaults to, when set: `auto`, `ram` or `disk`.
pub const MEMORY_POLICY_VAR: &str = "SPARX_MEMORY";

/// The [`MemoryPolicy`] every algorithm follows (but those given one, as
/// [`HyperBallInner::new_with_memory`](crate::centralities::hyper_ball::HyperBallInner::new_with_memory)):
/// the last one [`set_memory_policy`] set, or else [`MEMORY_POLICY_VAR`]'s (`SPARX_MEMORY`), or
/// else [`Auto`](MemoryPolicy::Auto). An invalid `SPARX_MEMORY` is reported (once, on standard
/// error) and ignored.
pub fn memory_policy() -> MemoryPolicy {
    let set = MEMORY_POLICY.load(Ordering::Relaxed);
    if set != u8::MAX {
        return MemoryPolicy::from_u8(set);
    }
    static FROM_ENV: std::sync::OnceLock<MemoryPolicy> = std::sync::OnceLock::new();
    *FROM_ENV.get_or_init(|| match std::env::var(MEMORY_POLICY_VAR) {
        Ok(value) => value.parse().unwrap_or_else(|e| {
            eprintln!("sparx: ignoring {MEMORY_POLICY_VAR}: {e}");
            MemoryPolicy::Auto
        }),
        Err(_) => MemoryPolicy::Auto,
    })
}

/// Sets the [`MemoryPolicy`] every algorithm follows from now on, in place of `SPARX_MEMORY`'s
/// (see [`memory_policy`]). Process wide: algorithms already running keep the memory they have.
pub fn set_memory_policy(policy: MemoryPolicy) {
    MEMORY_POLICY.store(policy.to_u8(), Ordering::Relaxed);
}

/// The working memory kept in RAM (anonymous memory, under any policy), and the most it may take
/// under [`MemoryPolicy::Auto`]: half the [`available_memory`] when it was last none (see
/// [`ram_left`]).
struct RamUse {
    in_use: usize,
    budget: Option<usize>,
}

static RAM_USE: std::sync::Mutex<RamUse> = std::sync::Mutex::new(RamUse {
    in_use: 0,
    budget: None,
});

fn ram_use() -> std::sync::MutexGuard<'static, RamUse> {
    // (the counts stay consistent whatever panicked while they were held)
    RAM_USE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes more working memory may take in RAM under [`MemoryPolicy::Auto`], if known: half
/// the [`available_memory`] (see [`fits_in_memory`]), less the working memory already in RAM.
///
/// One budget for every algorithm running (nested ones, those on other threads): taken from the
/// memory available when none was in RAM, as anonymous memory is only counted as used by the
/// system once written, so that the memory available then is still the one to share. Known only
/// if the memory available is.
pub fn ram_left() -> Option<usize> {
    let mut ram = ram_use();
    if ram.in_use == 0 {
        ram.budget = available_memory().map(|available| available / 2);
    }
    ram.budget.map(|budget| budget.saturating_sub(ram.in_use))
}

/// Counts `bytes` of working memory in RAM (until [`release_ram`]).
fn reserve_ram(bytes: usize) {
    let mut ram = ram_use();
    if ram.in_use == 0 {
        ram.budget = available_memory().map(|available| available / 2);
    }
    ram.in_use = ram.in_use.saturating_add(bytes);
}

fn release_ram(bytes: usize) {
    let mut ram = ram_use();
    ram.in_use = ram.in_use.saturating_sub(bytes);
}

/// The memory the system can give out without swapping (Linux's `MemAvailable`: free memory and
/// the page cache it can reclaim; an approximation on other systems), in bytes, if known. Note
/// that it ignores containers' memory limits (cgroups), which can be lower.
pub fn available_memory() -> Option<usize> {
    sys_info::mem_info()
        .ok()
        .map(|m| (m.avail as usize).saturating_mul(1024))
}

/// Whether `bytes` take at most half of the `available` memory (see [`available_memory`]): the
/// other half is left to the graph's own pages (read every iteration, and only fast while
/// cached), other programs, and changes in the memory available while an algorithm runs. Unknown
/// available memory fits nothing.
pub fn fits_in_memory(bytes: usize, available: Option<usize>) -> bool {
    available.is_some_and(|available| bytes <= available / 2)
}

/// Types whose value with every byte zero is valid: what the working memory constructors
/// ([`SharedSliceMut::working_mem`], [`abst_mem_mut`](SharedSliceMut::abst_mem_mut), ...) hand
/// out, zeroed (a new file's bytes, or fresh anonymous memory), without writing each element.
///
/// # Safety
///
/// The all-zero bit pattern must be a valid value of `Self` (like [`bytemuck::Zeroable`]'s
/// contract): not true of references, `NonNull`, `NonZero*`, `String`, `Vec`, `Box` or `Arc`,
/// and of enums with no variant whose discriminant is 0, for instance.
pub unsafe trait ZeroInit {}

macro_rules! zero_init {
    ($($t:ty),* $(,)?) => {
        // SAFETY: integers, floats, `bool` (zero is `false`), `()` and the atomics wrapping them
        // (same representation as the value they wrap) are all valid all zeros.
        $(unsafe impl ZeroInit for $t {})*
    };
}

zero_init!(
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    f32,
    f64,
    bool,
    (),
    std::sync::atomic::AtomicU8,
    std::sync::atomic::AtomicU16,
    std::sync::atomic::AtomicU32,
    std::sync::atomic::AtomicU64,
    std::sync::atomic::AtomicUsize,
    std::sync::atomic::AtomicI8,
    std::sync::atomic::AtomicI16,
    std::sync::atomic::AtomicI32,
    std::sync::atomic::AtomicI64,
    std::sync::atomic::AtomicIsize,
    std::sync::atomic::AtomicBool,
    portable_atomic::AtomicU8,
    portable_atomic::AtomicU16,
    portable_atomic::AtomicU32,
    portable_atomic::AtomicU64,
    portable_atomic::AtomicU128,
    portable_atomic::AtomicUsize,
    portable_atomic::AtomicI8,
    portable_atomic::AtomicI16,
    portable_atomic::AtomicI32,
    portable_atomic::AtomicI64,
    portable_atomic::AtomicI128,
    portable_atomic::AtomicIsize,
    portable_atomic::AtomicBool,
    portable_atomic::AtomicF32,
    portable_atomic::AtomicF64,
);

// SAFETY: an array of all-zero-valid elements is all zeros elementwise (no padding of its own).
unsafe impl<T: ZeroInit, const L: usize> ZeroInit for [T; L] {}

macro_rules! zero_init_tuple {
    ($($t:ident),+) => {
        // SAFETY: a tuple is valid when each field is (zeroed padding bytes are never read).
        unsafe impl<$($t: ZeroInit),+> ZeroInit for ($($t,)+) {}
    };
}
zero_init_tuple!(A);
zero_init_tuple!(A, B);
zero_init_tuple!(A, B, C);
zero_init_tuple!(A, B, C, D);

// SAFETY: a `MaybeUninit` is valid whatever its bytes, zeros included.
unsafe impl<T> ZeroInit for std::mem::MaybeUninit<T> {}

/// A read-only memmapped file's `T`s. Clones share the map (an `Arc`), which the view points
/// into, so it lives as long as any of them.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct AbstractedProceduralMemory<T> {
    slice: SharedSlice<T>,
    mmap: Arc<Mmap>,
}

#[derive(Debug)]
pub struct AbstractedProceduralMemoryMut<T> {
    slice: SharedSliceMut<T>,
    mmap: MmapMut,
    _vec: Vec<T>,
    mmapped: bool,
    /// The bytes of anonymous memory it counts in RAM (see [`ram_left`]), released when dropped.
    ram_bytes: usize,
    /// Working memory's cache file (see [`SharedSliceMut::working_mem`]), where
    /// [`persist`](Self::persist) saves it.
    file: Option<String>,
}

impl<T> Drop for AbstractedProceduralMemoryMut<T> {
    fn drop(&mut self) {
        if self.ram_bytes != 0 {
            release_ram(self.ram_bytes);
        }
    }
}

impl<T> AbstractedProceduralMemoryMut<T> {
    /// Whether it's (nonempty) anonymous memory, counted as working memory in RAM (see
    /// [`ram_left`]), rather than a file's.
    pub fn in_ram(&self) -> bool {
        self.ram_bytes != 0
    }

    /// Saves a result computed in working memory (see [`SharedSliceMut::working_mem`]) to the
    /// cache file it was allocated with, for whoever reads it from there (as `get_or_compute`s
    /// do): kept in RAM, it's written there now, once (in a new file: whoever maps the old one
    /// keeps it); kept in the file, its changes are flushed (without waiting). Its elements must
    /// be plain data.
    pub fn persist(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.mmapped {
            self.flush_async()
        } else {
            let file = self
                .file
                .as_ref()
                .ok_or("error only working memory can be persisted to its cache file")?;
            write_new_file_raw(file, self.as_slice())?;
            Ok(())
        }
    }
}

/// A read-only view of `len` `T`s at `ptr`, copied freely across threads (see
/// [`SharedSliceMut`]'s contract, which it shares but for writes).
#[derive(Copy, Debug)]
pub(crate) struct SharedSlice<T> {
    ptr: *const T,
    len: usize,
}

/// A view of `len` `T`s at `ptr`, copied freely across threads, for parallel loops to read and
/// write without bounds checks or locks.
///
/// # Contract
///
/// The unsafe code using these views relies on the following, referred to as the *shared slice
/// contract* in its `SAFETY` comments. Constructors establish 1 and 2; callers keep 3 and 4.
///
/// 1. **Valid memory.** `ptr` points to `len` initialized `T`s (or is dangling, for `len == 0`),
///    aligned for `T`: a slice, a `Vec` or an allocation the view was made from.
/// 2. **Lifetime.** That memory outlives every copy of the view: the owner (e.g. an
///    [`AbstractedProceduralMemoryMut`], or a `Vec` borrowed for a `thread::scope`) is kept alive
///    while views of it are used, by its callers (views carry no lifetime).
/// 3. **Disjoint writes.** While several threads hold copies, an element written by one is
///    neither read nor written by any other until they synchronize (join, or a barrier), unless
///    every access to it is atomic (`T` an atomic type). Typically each thread owns a range of
///    indices.
/// 4. **Bounds.** The unchecked accessors' (`get`, `get_mut`, raw pointer arithmetic) indices are
///    below `len`: callers derive them from the same sizes the view was allocated with (e.g.
///    node and edge counts, under the graph's CSR invariants).
#[derive(Copy, Debug)]
pub struct SharedSliceMut<T> {
    pub ptr: *mut T,
    len: usize,
}

/// A queue over a [`SharedSliceMut`]'s memory (its contract applies), with atomic indices:
/// pushes claim slots with `write`, pops with `read`, and `len` counts pushed elements.
///
/// Pushes may run concurrently with each other, and pops with each other, but **not pushes with
/// pops**: a push claims its slot, writes it, then counts it in `len`, so with pushes finishing
/// out of order `len` may cover a slot claimed but not yet written, which a concurrent pop would
/// read. The types enforce it, which keeps push and pop free of any per-element synchronization
/// (a hot loop's cost): one thread owning a [`SharedQueueMut`] pushes and pops in any order
/// (`&mut self`), and threads sharing one hold a [`Pushing`] or a [`Popping`] handle each, all
/// switching phase together at the queue's barrier.
pub(crate) struct SharedQueueMut<T> {
    core: QueueCore<T>,
}

/// A [`SharedQueueMut`]'s memory and indices. Its unsafe methods' callers keep pushes and pops
/// from running concurrently.
struct QueueCore<T> {
    ptr: *mut T,
    max: usize,
    // (on lines of their own: pushes contend for `write` and `len`, pops for `read`)
    read: CachePadded<AtomicUsize>,
    write: CachePadded<AtomicUsize>,
    len: CachePadded<AtomicUsize>,
}

/// A queue shared by a fixed number of threads, each holding one [`Pushing`] or [`Popping`]
/// handle: the barrier counts them all.
struct PhasedQueue<T> {
    core: QueueCore<T>,
    barrier: PhaseBarrier,
}

/// A thread's handle on a shared [`SharedQueueMut`] in its push phase: no thread pops it until
/// every handle has become a [`Popping`] one ([`into_popping`](Self::into_popping)). Not `Clone`:
/// the queue's barrier counts the handles made.
pub(crate) struct Pushing<T> {
    q: Arc<PhasedQueue<T>>,
    /// Whether dropping it aborts the queue's barrier: but when it's changing phase (see
    /// [`Aborted`]). Never read by pushes.
    armed: bool,
}

/// A thread's handle on a shared [`SharedQueueMut`] in its pop phase: no thread pushes to it
/// until every handle has become a [`Pushing`] one ([`into_pushing`](Self::into_pushing), which
/// empties it). Not `Clone`: the queue's barrier counts the handles made.
pub(crate) struct Popping<T> {
    q: Arc<PhasedQueue<T>>,
    /// As [`Pushing`]'s. Never read by pops.
    armed: bool,
}

// A thread's handle dropped other than by changing phase (it stopped, early or not): the others
// mustn't wait for it at the queue's barrier.
impl<T> Drop for Pushing<T> {
    fn drop(&mut self) {
        if self.armed {
            self.q.barrier.abort();
        }
    }
}

impl<T> Drop for Popping<T> {
    fn drop(&mut self) {
        if self.armed {
            self.q.barrier.abort();
        }
    }
}

/// A barrier of `parties` threads (sleeping, as [`std::sync::Barrier`]), whose last thread in
/// runs a closure before any is let out, and which a thread stopping early aborts (see
/// [`Aborted`]) rather than leave the others waiting for it forever.
struct PhaseBarrier {
    parties: usize,
    state: std::sync::Mutex<BarrierState>,
    all_in: std::sync::Condvar,
}

struct BarrierState {
    /// Threads waiting, and the generation they wait in.
    waiting: usize,
    generation: usize,
    aborted: bool,
}

/// A barrier's wait failed: one of the threads sharing it stopped early (an error of its own, or
/// a panic), and won't come. The others are let out, to stop too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Aborted;

impl std::fmt::Display for Aborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "error another thread stopped early")
    }
}

impl std::error::Error for Aborted {}

/// Joins threads sharing barriers (see [`Aborted`]): their results, or the error of the one that
/// stopped early (an error, or a panic), rather than an [`Aborted`] of the others it stopped.
pub(crate) fn join_all<T>(
    handles: Vec<crossbeam::thread::ScopedJoinHandle<'_, ThreadResult<T>>>,
) -> ThreadResult<Vec<T>> {
    let mut results = Vec::with_capacity(handles.len());
    let mut aborted = None;
    let mut error = None;
    for handle in handles {
        match handle.join() {
            Ok(Ok(r)) => results.push(r),
            Ok(Err(e)) if e.is::<Aborted>() => aborted = aborted.or(Some(e)),
            Ok(Err(e)) => error = error.or(Some(e)),
            Err(panic) => {
                let message = panic
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "a panic".to_string());
                error = error.or(Some(format!("error a thread panicked: {message}").into()));
            }
        }
    }
    match error.or(aborted) {
        Some(e) => Err(e),
        None => Ok(results),
    }
}

/// A worker thread's result.
pub(crate) type ThreadResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

impl PhaseBarrier {
    fn new(parties: usize) -> Self {
        Self {
            parties,
            state: std::sync::Mutex::new(BarrierState {
                waiting: 0,
                generation: 0,
                aborted: false,
            }),
            all_in: std::sync::Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BarrierState> {
        // (a thread panicking under the lock poisons it; the state is still consistent)
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for all `parties` threads, the last one in running `last` first. Everything each
    /// thread did before waiting happens before what any does after (the mutex orders them).
    /// [`Aborted`] if a thread [`abort`](Self::abort)s it before all are in (`last` isn't run).
    fn wait(&self, last: impl FnOnce()) -> Result<(), Aborted> {
        let mut state = self.lock();
        if state.aborted {
            return Err(Aborted);
        }
        let generation = state.generation;
        state.waiting += 1;
        if state.waiting == self.parties {
            last();
            state.waiting = 0;
            state.generation = generation.wrapping_add(1);
            self.all_in.notify_all();
            return Ok(());
        }
        loop {
            state = self.all_in.wait(state).unwrap_or_else(|e| e.into_inner());
            if state.generation != generation {
                return Ok(());
            }
            if state.aborted {
                return Err(Aborted);
            }
        }
    }

    /// One of the threads won't wait again: lets every thread waiting out, and every later wait,
    /// with [`Aborted`].
    #[cold]
    #[inline(never)]
    fn abort(&self) {
        self.lock().aborted = true;
        self.all_in.notify_all();
    }
}

/// A thread's handle on a barrier shared by a fixed number of threads, each holding one: like
/// [`std::sync::Barrier`], but dropping a handle (a thread stopping, early or not) aborts it, so
/// that threads waiting for one that stopped early get [`Aborted`] rather than wait forever. Not
/// `Clone`: the barrier counts the handles made.
pub(crate) struct BarrierHandle {
    barrier: Arc<PhaseBarrier>,
}

impl BarrierHandle {
    /// A barrier of `threads` threads: a handle for each.
    pub(crate) fn new(threads: usize) -> Vec<Self> {
        let barrier = Arc::new(PhaseBarrier::new(threads.max(1)));
        (0..threads.max(1))
            .map(|_| Self {
                barrier: barrier.clone(),
            })
            .collect()
    }

    /// Waits for every thread's handle ([`Aborted`] if one was dropped instead).
    pub(crate) fn wait(&self) -> Result<(), Aborted> {
        self.barrier.wait(|| {})
    }
}

impl Drop for BarrierHandle {
    fn drop(&mut self) {
        self.barrier.abort();
    }
}

// Views shared across threads hand out `&T`s from several of them (and, the mutable ones,
// `&mut T`s): sound only for `T`s that may be so shared (callers keep the elements different
// threads write apart, or write them atomically).
// SAFETY: a read-only view only hands out `&T`s, which `T: Sync` lets any thread hold; the
// memory's validity and lifetime are the shared slice contract's (1, 2).
unsafe impl<T: Sync> Send for SharedSlice<T> {}
// SAFETY: as for `Send` above: `&SharedSlice<T>` only yields `&T`s, shareable as `T: Sync`.
unsafe impl<T: Sync> Sync for SharedSlice<T> {}

// SAFETY: copies on other threads hand out `&T`s and `&mut T`s (`T: Send + Sync`), whose
// accesses don't race by the shared slice contract (3, disjoint writes; 1 and 2 for the memory).
unsafe impl<T: Send + Sync> Send for SharedSliceMut<T> {}
// SAFETY: as for `Send` above, under the shared slice contract (3).
unsafe impl<T: Send + Sync> Sync for SharedSliceMut<T> {}

// SAFETY: its indices are atomics; its slots are a `SharedSliceMut`'s memory (shared slice
// contract), each claimed by one thread's atomic index update, and the methods that write or read
// them are unsafe, their callers keeping pushes apart from pops (`SharedQueueMut`'s handles).
unsafe impl<T: Send + Sync> Send for QueueCore<T> {}
// SAFETY: as for `Send` above: shared, it's only written through those unsafe methods.
unsafe impl<T: Send + Sync> Sync for QueueCore<T> {}

impl<T> Clone for SharedSlice<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
        }
    }
}

impl<T> Clone for SharedSliceMut<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
        }
    }
}

#[allow(dead_code)]
impl<T> AbstractedProceduralMemory<T> {
    pub fn from_file_name(file_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file = OpenOptions::new()
            .read(true)
            .truncate(false)
            .write(false)
            .open(file_name)?;
        let (slice, mmap) = SharedSlice::<T>::from_file(&file)?;
        let mmap = Arc::new(mmap);

        Ok(AbstractedProceduralMemory { slice, mmap })
    }
    #[inline(always)]
    pub(crate) fn shared_slice(&self) -> SharedSlice<T> {
        self.slice.clone()
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> &T {
        self.slice.get(idx)
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.slice.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `slice` views `self.mmap`, kept alive by `self`'s `Arc` for the borrow (contract
        // 2), its `len` checked against the map's size when made (contract 1). The
        // file's bytes are taken to be valid `T`s (plain data): not checked.
        unsafe { std::slice::from_raw_parts(self.slice.ptr, self.slice.len) }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        self.slice.slice(start, end)
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.shared_slice().len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.shared_slice().len() == 0
    }
}

#[allow(dead_code)]
impl<T> AbstractedProceduralMemoryMut<T> {
    /// This is an immutable array! Used
    pub(crate) fn from_file_name(file_name: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let file = OpenOptions::new()
            .read(true)
            .truncate(false)
            .write(true)
            .open(file_name)?;
        let (slice, mmap) = SharedSliceMut::<T>::from_file(&file)?;
        let mmap = Arc::new(mmap);

        Ok(AbstractedProceduralMemoryMut {
            slice,
            mmap: Arc::try_unwrap(mmap).map_err(|_| -> Box<dyn std::error::Error> {
                "error couldn't dereference Mmap shared pointer".into()
            })?,
            _vec: Vec::new(),
            mmapped: true,
            ram_bytes: 0,
            file: None,
        })
    }

    /// Guarantees file is long enough for the mutable array, but doesn't tuncate it if it's
    /// longer than what is asked for (extending it with zeros: `T: ZeroInit`).
    pub(crate) fn from_file(file: &File, len: usize) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        let file_len = file.metadata()?.len();
        let mmap_len = (len * size_of::<T>()).max(1) as u64;
        if file_len < mmap_len {
            file.set_len(mmap_len)?;
        }
        let (slice, mmap) = SharedSliceMut::<T>::from_file(file)?;
        flush_mmap(&mmap)?;

        Ok(AbstractedProceduralMemoryMut {
            slice,
            mmap,
            _vec: Vec::new(),
            mmapped: true,
            ram_bytes: 0,
            file: None,
        })
    }

    #[inline(always)]
    pub(crate) fn shared_slice(&self) -> SharedSliceMut<T> {
        self.slice.clone()
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> &T {
        self.slice.get(idx)
    }

    #[inline(always)]
    pub fn get_mut(&mut self, idx: usize) -> &mut T {
        self.slice.get_mut(idx)
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.slice.ptr
    }

    #[inline(always)]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.slice.ptr
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `slice` views `self.mmap` (or `self._vec`), owned by `self` and alive for the
        // borrow (contract 1, 2); no copy writes it meanwhile (contract 3). Zeroed memory is
        // valid as `T: ZeroInit` (the zeroing constructors' bound); an existing file's bytes
        // (`from_file_name`) are taken to be valid `T`s (plain data): not checked.
        unsafe { std::slice::from_raw_parts(self.slice.ptr, self.slice.len) }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as `as_slice`; `&mut self` excludes other borrows of `self`, and no shared copy
        // accesses it meanwhile (contract 3).
        unsafe { std::slice::from_raw_parts_mut(self.slice.ptr, self.slice.len) }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        self.slice.slice(start, end)
    }

    #[inline(always)]
    pub(crate) fn mut_slice(&mut self, start: usize, end: usize) -> Option<&mut [T]> {
        self.slice.mut_slice(start, end)
    }

    #[inline(always)]
    pub(crate) fn write_slice(&mut self, idx: usize, slice: &[T]) -> Option<usize> {
        self.slice.write_slice(idx, slice)
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.shared_slice().len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.shared_slice().len() == 0
    }

    pub fn flush(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.mmapped {
            Ok(flush_mmap(&self.mmap)?)
        } else {
            Ok(())
        }
    }

    pub(crate) fn flush_async(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.mmapped {
            Ok(flush_mmap_async(&self.mmap)?)
        } else {
            Ok(())
        }
    }
}

#[allow(dead_code)]
impl<T> SharedSlice<T> {
    pub(crate) fn new(ptr: *const T, len: usize) -> Self {
        SharedSlice::<T> { ptr, len }
    }

    pub(crate) fn from_slice(slice: &[T]) -> Self {
        SharedSlice::<T> {
            ptr: slice.as_ptr(),
            len: slice.len(),
        }
    }

    #[allow(clippy::ptr_arg)]
    pub(crate) fn from_vec(vec: &Vec<T>) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self::new(vec.as_ptr(), vec.len()))
    }

    pub(crate) fn from_file(file: &File) -> Result<(Self, Mmap), Box<dyn std::error::Error>> {
        let file_len = file.metadata()?.len() as usize;
        // Ensure the memory is properly aligned (a file shorter than an element holds none: empty
        // arrays are stored as 1 byte, as memory maps can't be empty)
        if size_of::<T>() != 0
            && !file_len.is_multiple_of(size_of::<T>())
            && file_len >= size_of::<T>()
        {
            return Err("file length is not a multiple of u64".into());
        } else if size_of::<T>() == 0 && file_len != 1 {
            // Memory mapped files may not be length zero ;)
            return Err("file length for o length types should be 1".into());
        }

        // SAFETY: `file_len` is the file's length. The map is sound only while no one truncates or
        // rewrites the file in place: the crate replaces cache files (`create_new_file`) instead,
        // but other processes aren't prevented from doing so.
        let mmap = unsafe { MmapOptions::new().len(file_len).map(file)? };
        let len = if size_of::<T>() == 0 {
            1
        } else {
            file_len / size_of::<T>()
        };

        Ok((Self::new(mmap.as_ptr() as *const T, len), mmap))
    }

    #[inline(always)]
    pub(self) fn ptr(&self) -> *const T {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn get(&self, idx: usize) -> &T {
        assert!(idx < self.len);
        // SAFETY: `idx < len` (asserted), so in bounds of the valid, alive memory (contract 1, 2);
        // no other copy writes it meanwhile (contract 3).
        unsafe { &*self.ptr.add(idx) }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr` and `len` describe valid, alive memory (shared slice contract 1, 2), not
        // written by any copy while borrowed (contract 3).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        if start > self.len {
            return None;
        }
        let end = if end > self.len { self.len } else { end };
        // SAFETY: `start <= len` (checked) and `end <= len` (clamped), contract 1, 2, 3 as above.
        // `start <= end` is the caller's precondition, NOT checked: `end < start` wraps the length.
        unsafe { Some(std::slice::from_raw_parts(self.ptr.add(start), end - start)) }
    }

    /// The first `len` `T`s of the file at `mfn`, memmapped read-only.
    pub fn abstract_mem(
        mfn: &str,
        len: usize,
    ) -> Result<AbstractedProceduralMemory<T>, Box<dyn std::error::Error>> {
        let file = OpenOptions::new().read(true).open(mfn)?;
        // SAFETY: a read-only map, sound while no one truncates or rewrites `mfn` in place (the
        // crate replaces cache files instead; other processes aren't prevented from it).
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let mmap = Arc::new(mmap);

        if size_of::<T>() == 0 && mmap.len() != 1 || mmap.len() < size_of::<T>() * len {
            return Err("file length is too small for the amount of elements requested".into());
        }

        let slice = SharedSlice::<T>::new(mmap.as_ptr() as *const T, len);
        Ok(AbstractedProceduralMemory { slice, mmap })
    }
}

#[allow(dead_code)]
impl<T> SharedSliceMut<T> {
    pub(crate) fn new(ptr: *mut T, len: usize) -> Self {
        SharedSliceMut::<T> { ptr, len }
    }

    pub(crate) fn from_slice(slice: &mut [T]) -> Self {
        SharedSliceMut::<T> {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    pub(crate) fn from_shared_slice(slice: SharedSliceMut<T>) -> Self {
        SharedSliceMut::<T> {
            ptr: slice.ptr,
            len: slice.len,
        }
    }

    pub(crate) fn from_vec(vec: &mut Vec<T>) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self::new(vec.as_mut_ptr(), vec.len()))
    }

    /// Requires file length to be a multiple of size_of::<T>() (if T is not a zero-sized type,
    /// inwhich case file length has to be 1).
    pub(crate) fn from_file(file: &File) -> Result<(Self, MmapMut), Box<dyn std::error::Error>> {
        // SAFETY: sound while no one else truncates or writes `file` while mapped: the caller's
        // (the crate's cache files are replaced, not rewritten in place; not enforced).
        let mmap = unsafe { MmapOptions::new().map_mut(file)? };
        let mmap_len = mmap.len();

        // Ensure the memory is properly aligned (a file shorter than an element holds none: empty
        // arrays are stored as 1 byte, as memory maps can't be empty)
        if size_of::<T>() != 0 && mmap_len % size_of::<T>() != 0 && mmap_len >= size_of::<T>() {
            return Err("file length is not a multiple of u64".into());
        } else if size_of::<T>() == 0 && mmap_len != 1 {
            return Err("file length for 0 length types should be 1".into());
        }

        let len = if size_of::<T>() == 0 {
            1
        } else {
            mmap_len / size_of::<T>()
        };

        Ok((Self::new(mmap.as_ptr() as *mut T, len), mmap))
    }

    /// The same memory, viewed as `U`s, if `U` is as large as `T` and the memory is aligned for
    /// `U` (`None` otherwise).
    ///
    /// # Safety
    ///
    /// Sizes and alignment are checked, not contents: every element's bytes must be a valid `U`
    /// (and stay valid `T`s for whoever still uses `self`), and accesses through either view keep
    /// to the shared slice contract (3, disjoint or atomic writes).
    #[inline(always)]
    pub(crate) unsafe fn cast<U>(&self) -> Option<SharedSliceMut<U>> {
        if size_of::<T>() != size_of::<U>() || !self.ptr.cast::<U>().is_aligned() {
            return None;
        }
        Some(SharedSliceMut {
            ptr: self.ptr as *mut U,
            len: self.len,
        })
    }

    #[inline(always)]
    pub(self) fn ptr(&self) -> *const T {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn get_mut(&mut self, idx: usize) -> &mut T {
        assert!(idx < self.len, "index {} >= len {}", idx, self.len);
        // SAFETY: `idx < len` (asserted) within valid, alive memory (contract 1, 2); no other copy
        // accesses element `idx` while this `&mut` lives (contract 3).
        unsafe { &mut *self.ptr.add(idx) }
    }

    #[inline(always)]
    pub(crate) fn get(&self, idx: usize) -> &T {
        assert!(idx < self.len, "index {} >= len {}", idx, self.len);
        // SAFETY: `idx < len` (asserted) within valid, alive memory (contract 1, 2); no other copy
        // writes element `idx` while this `&` lives (contract 3).
        unsafe { &*self.ptr.add(idx) }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: `ptr`/`len` describe valid, alive memory (contract 1, 2), not written by any
        // copy while borrowed (contract 3).
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as `as_slice`, and no other copy accesses the memory while borrowed (contract 3).
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        assert!(start <= end && end <= self.len);
        // SAFETY: `start <= end <= len` (asserted), within valid, alive memory (contract 1, 2),
        // not written by any copy while borrowed (contract 3).
        unsafe { Some(std::slice::from_raw_parts(self.ptr.add(start), end - start)) }
    }

    #[inline(always)]
    pub(crate) fn mut_slice(&mut self, start: usize, end: usize) -> Option<&mut [T]> {
        assert!(start <= end && end <= self.len);
        // SAFETY: `start <= end <= len` (asserted), within valid, alive memory (contract 1, 2),
        // accessed by no other copy while borrowed (contract 3).
        unsafe {
            Some(std::slice::from_raw_parts_mut(
                self.ptr.add(start),
                end - start,
            ))
        }
    }

    // SAFETY: Only if 0 is a valid bit-pattern for T (true for integers/floats).
    fn zero_out(&mut self, start: usize, end: usize) {
        assert!(start <= end && end <= self.len);
        // SAFETY: `start <= end <= len` (asserted), valid alive memory (contract 1, 2), written by
        // no other copy meanwhile (contract 3). All-zero `T`s are the caller's (not checked).
        unsafe {
            std::ptr::write_bytes(self.ptr.add(start), 0, end - start);
        }
    }

    // SAFETY: Only if 0 is a valid bit-pattern for T (true for integers/floats).
    pub(crate) fn zero_out_bytes(&mut self) -> Self {
        // SAFETY: exactly the view's `len` elements, valid alive memory (contract 1, 2), accessed
        // by no other copy meanwhile (contract 3). All-zero `T`s are the caller's (not checked).
        unsafe {
            std::ptr::write_bytes(self.ptr, 0, self.len);
        }
        self.clone()
    }

    /// SAFETY: Only if 0 is a valid bit-pattern for T (true for integers/floats).
    pub(crate) fn par_zero_out_bytes(&mut self) -> Self
    where
        T: Send + Sync,
    {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let chunks = cores.min(8); // prevent oversharding
        let len = self.len();
        let chunk = len.div_ceil(chunks);

        std::thread::scope(|s| {
            for i in 0..chunks {
                let mut m = self.clone();
                let start = std::cmp::min(i * chunk, len);
                let end = std::cmp::min(start + chunk, len);
                s.spawn(move || {
                    m.zero_out(start, end);
                });
            }
        });
        self.clone()
    }

    #[inline(always)]
    pub(crate) fn write_shared_slice(
        &mut self,
        slice: SharedSlice<T>,
        idx: usize,
        from: usize,
        len: usize,
    ) -> Option<usize> {
        assert!(idx + len <= self.len);
        // SAFETY: the destination `idx..idx + len` is in bounds (asserted). The source's
        // `from + len <= slice.len`, and the two ranges not overlapping, are the caller's: NOT
        // checked (hot loop). Both views' memory per the shared slice contract (1, 2, 3).
        unsafe {
            std::ptr::copy_nonoverlapping(slice.ptr().add(from), self.ptr.add(idx), len);
        };
        Some(idx + slice.len())
    }

    #[inline(always)]
    pub(crate) fn write_shared_slice_mut(
        &mut self,
        slice: SharedSliceMut<T>,
        idx: usize,
        from: usize,
        len: usize,
    ) -> Option<usize> {
        assert!(idx + len <= self.len);
        // SAFETY: the destination `idx..idx + len` is in bounds (asserted). The source's
        // `from + len <= slice.len`, and the two ranges not overlapping, are the caller's: NOT
        // checked (hot loop). Both views' memory per the shared slice contract (1, 2, 3).
        unsafe {
            std::ptr::copy_nonoverlapping(slice.ptr().add(from), self.ptr.add(idx), len);
        };
        Some(idx + slice.len())
    }

    #[inline(always)]
    pub(crate) fn write_slice(&mut self, idx: usize, slice: &[T]) -> Option<usize> {
        // if idx == len but slice.len() == 0, the write should be valid
        assert!(idx + slice.len() <= self.len);
        // SAFETY: destination `idx..idx + slice.len()` in bounds (asserted), valid alive memory
        // (contract 1, 2); `slice` doesn't overlap it, as no other copy accesses it meanwhile (3).
        unsafe {
            std::ptr::copy_nonoverlapping(slice.as_ptr(), self.ptr.add(idx), slice.len());
        };
        Some(idx + slice.len())
    }

    /// `len` zeroed elements in anonymous memory: the same as [`abst_mem_mut`](Self::abst_mem_mut)'s,
    /// but backed by no file, so never written back to a disk (see [`MemoryPolicy::Ram`]), and
    /// given back to the system when dropped. `T` must be valid all zeros.
    pub fn abst_mem_anon(
        len: usize,
    ) -> Result<AbstractedProceduralMemoryMut<T>, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        // (an anonymous map of 0 bytes is an error: an empty slice maps one)
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or("error anonymous memory's size overflows")?;
        let mut mmap = MmapMut::map_anon(bytes.max(1))?;
        let slice = SharedSliceMut::<T>::new(mmap.as_mut_ptr() as *mut T, len);
        reserve_ram(bytes);
        Ok(AbstractedProceduralMemoryMut {
            slice,
            _vec: Vec::new(),
            mmap,
            // nothing to flush
            mmapped: false,
            ram_bytes: bytes,
            file: None,
        })
    }

    /// An algorithm's working memory of `len` zeroed elements: in RAM or in a new file at `mfn`,
    /// as [`memory_policy`] says (see [`abst_mem`](Self::abst_mem)). Never read back from `mfn`:
    /// in RAM, there's no such file. `T` must be valid all zeros.
    pub fn working_mem(
        mfn: &str,
        len: usize,
    ) -> Result<AbstractedProceduralMemoryMut<T>, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        Self::working_mem_with(mfn, len, memory_policy())
    }

    /// [`working_mem`](Self::working_mem), as `policy` says.
    pub fn working_mem_with(
        mfn: &str,
        len: usize,
        policy: MemoryPolicy,
    ) -> Result<AbstractedProceduralMemoryMut<T>, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        let bytes = len.saturating_mul(size_of::<T>());
        let mut mem = Self::abst_mem(mfn, len, policy.in_ram(bytes))?;
        mem.file = Some(mfn.to_owned());
        Ok(mem)
    }

    /// [`abst_mem_anon`](Self::abst_mem_anon) if `in_ram`, [`abst_mem_mut`](Self::abst_mem_mut)'s
    /// file `mfn` otherwise.
    pub fn abst_mem(
        mfn: &str,
        len: usize,
        in_ram: bool,
    ) -> Result<AbstractedProceduralMemoryMut<T>, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        if in_ram {
            Self::abst_mem_anon(len)
        } else {
            Self::abst_mem_mut(mfn, len, true)
        }
    }

    /// Truncates file!
    pub fn abst_mem_mut(
        mfn: &str,
        len: usize,
        mmapped: bool,
    ) -> Result<AbstractedProceduralMemoryMut<T>, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        // a new file, rather than the old one truncated: whoever still maps the old one (another
        // instance of the graph, an earlier result) keeps it, intact
        let file = create_new_file(mfn)?;
        // checked (once per allocation, not per element): `len` may come from an input's header,
        // and a wrapped size would map fewer bytes than the view's `len` covers
        let file_len = (if mmapped { len } else { 1 })
            .checked_mul(size_of::<T>().max(1))
            .ok_or_else(|| format!("error {len} elements of {} bytes overflow", size_of::<T>()))?
            as u64;
        file.set_len(file_len)?;

        // SAFETY: `file` was just created (`create_new_file`), so no one else maps or writes it,
        // unless another process opens it by path meanwhile (not prevented).
        let mut mmap = unsafe { MmapOptions::new().map_mut(&file)? };

        let mut vec: Vec<T> = Vec::new();

        if !mmapped {
            vec.reserve_exact(len);
            // SAFETY: `reserve_exact` allocated room for `len` `T`s; zeroing them initializes
            // them, as all zeros is a valid `T` (`T: ZeroInit`), before `set_len` exposes them.
            unsafe {
                std::ptr::write_bytes(vec.as_mut_ptr(), 0, len);
                vec.set_len(len);
            }
        }

        let slice: SharedSliceMut<T> = {
            if mmapped {
                SharedSliceMut::<T>::new(mmap.as_mut_ptr() as *mut T, len)
            } else {
                SharedSliceMut::<T>::new(vec.as_mut_ptr(), len)
            }
        };

        Ok(AbstractedProceduralMemoryMut {
            slice,
            _vec: vec,
            mmap,
            mmapped,
            ram_bytes: 0,
            file: None,
        })
    }
}

impl<T: Copy> QueueCore<T> {
    fn new(slice: SharedSliceMut<T>) -> Self {
        Self {
            ptr: slice.ptr,
            max: slice.len,
            read: CachePadded::new(AtomicUsize::new(0)),
            write: CachePadded::new(AtomicUsize::new(0)),
            len: CachePadded::new(AtomicUsize::new(0)),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    /// See [`SharedQueueMut::push_slice`].
    ///
    /// # Safety
    ///
    /// No pop runs concurrently.
    #[inline(always)]
    unsafe fn push_slice(&self, slice: &[T]) -> Option<usize> {
        let write_idx = self.write.fetch_add(slice.len(), Ordering::SeqCst);
        // `<=`: a slice filling the queue exactly fits
        if write_idx + slice.len() <= self.max {
            // SAFETY: `write_idx..write_idx + slice.len()` is within `max` (checked) and claimed by
            // the `fetch_add`: the write index only grows (but when emptied, with no push
            // running), so no other push claims any of it. No pop reads it meanwhile (this
            // function's precondition). Overwrites `T: Copy`s: nothing to drop.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), self.ptr.add(write_idx), slice.len());
            };
            self.len.fetch_add(slice.len(), Ordering::SeqCst);
            Some(write_idx)
        } else {
            None
        }
    }

    /// See [`SharedQueueMut::push`].
    ///
    /// # Safety
    ///
    /// No pop runs concurrently.
    #[inline(always)]
    unsafe fn push(&self, el: T) -> Option<usize> {
        let write_idx = self.write.fetch_add(1, Ordering::SeqCst);
        if write_idx < self.max {
            // SAFETY: `write_idx < max` (checked), a slot claimed by the `fetch_add`; no pop reads
            // it meanwhile (this function's precondition). Overwrites a `T: Copy`: nothing to drop.
            unsafe { *self.ptr.add(write_idx) = el };
            self.len.fetch_add(1, Ordering::SeqCst);
            Some(write_idx)
        } else {
            None
        }
    }

    /// See [`SharedQueueMut::pop`].
    ///
    /// # Safety
    ///
    /// No push runs concurrently.
    #[inline(always)]
    unsafe fn pop(&self) -> Option<T> {
        let offset = self
            .read
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |x| {
                if x < self.len.load(Ordering::SeqCst) {
                    Some(x + 1)
                } else {
                    None
                }
            })
            .ok()?;
        // SAFETY: `offset < len <= max`, claimed by the update above, and pushed: no push runs
        // concurrently (this function's precondition), so it's written and not being written.
        Some(unsafe { *self.ptr.add(offset) })
    }

    /// See [`SharedQueueMut::pop_chunk`].
    ///
    /// # Safety
    ///
    /// No push runs while the chunk is used.
    #[inline(always)]
    unsafe fn pop_chunk(&self, max: usize) -> Option<&[T]> {
        let start = self
            .read
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |x| {
                let len = self.len.load(Ordering::SeqCst);
                if x < len {
                    Some(std::cmp::min(x + max, len))
                } else {
                    None
                }
            })
            .ok()?;
        let end = std::cmp::min(start + max, self.len.load(Ordering::SeqCst));
        // SAFETY: `start..end` (`start < len`, `end <= len <= max`) was claimed (exclusively) by
        // the update above, and was pushed; no push writes it while borrowed (precondition).
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), end - start) })
    }

    /// See [`SharedQueueMut::slice`].
    ///
    /// # Safety
    ///
    /// No push runs while the slice is used.
    #[inline(always)]
    unsafe fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        let start = start.max(self.read.load(Ordering::Relaxed));
        let end = end.min(self.len.load(Ordering::Relaxed));
        if end < start {
            return None;
        }
        // SAFETY: `start <= end <= len <= max` (checked): pushed slots, in valid alive memory
        // (shared slice contract 1, 2); no push writes them while borrowed (precondition).
        Some(unsafe { std::slice::from_raw_parts(self.ptr.add(start), end - start) })
    }

    /// Empties the queue (resets its indices).
    fn clear(&self) {
        self.read.store(0, Ordering::SeqCst);
        self.write.store(0, Ordering::SeqCst);
        self.len.store(0, Ordering::SeqCst);
    }
}

#[allow(dead_code)]
impl<T: Copy> SharedQueueMut<T> {
    /// An empty queue over `slice`'s memory, of as many slots.
    pub(crate) fn from_shared_slice(slice: SharedSliceMut<T>) -> Self {
        Self {
            core: QueueCore::new(slice),
        }
    }

    /// The elements pushed, popped ones included.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.core.len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pushes `slice` whole, returning where it starts, or `None` if it doesn't fit. Like
    /// [`push`](Self::push), a failed push isn't undone: the queue stays full afterwards, even
    /// for slices that would have fit. Handing the claimed slots back instead would race: with
    /// pushes failing concurrently, a give-back can lower the write index under another failed
    /// push's claim, whose own give-back later hands a slot already handed out a second time.
    #[inline(always)]
    pub(crate) fn push_slice(&mut self, slice: &[T]) -> Option<usize> {
        // SAFETY: `&mut self`: no pop runs meanwhile.
        unsafe { self.core.push_slice(slice) }
    }

    /// Pushes `el`, returning its slot, or `None` if the queue is full.
    #[inline(always)]
    pub(crate) fn push(&mut self, el: T) -> Option<usize> {
        // SAFETY: `&mut self`: no pop runs meanwhile.
        unsafe { self.core.push(el) }
    }

    /// Pops the oldest element not yet popped, or `None` if there's none. Never decrements the
    /// length: pops read from the beginning.
    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<T> {
        // SAFETY: `&mut self`: no push runs meanwhile.
        unsafe { self.core.pop() }
    }

    /// Pops up to `max` elements at once (fewer contended updates than [`pop`](Self::pop)ping
    /// them one by one), or `None` if the queue is empty.
    #[inline(always)]
    pub(crate) fn pop_chunk(&mut self, max: usize) -> Option<&[T]> {
        // SAFETY: the chunk borrows `self` mutably: no push runs while it's used.
        unsafe { self.core.pop_chunk(max) }
    }

    /// The elements pushed in `start..end`, not yet popped: `start` is raised to the first
    /// element not popped, and `end` lowered to the length. `None` if they cross.
    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        // SAFETY: the slice borrows `self`: no push (`&mut self`) runs while it's used.
        unsafe { self.core.slice(start, end) }
    }

    /// Empties the queue.
    pub(crate) fn clear(&mut self) {
        self.core.clear();
    }

    /// The queue, shared by `threads` threads (each taking one of the handles), in its push phase.
    pub(crate) fn pushing(self, threads: usize) -> Vec<Pushing<T>> {
        let q = Arc::new(PhasedQueue {
            core: self.core,
            barrier: PhaseBarrier::new(threads.max(1)),
        });
        (0..threads.max(1))
            .map(|_| Pushing {
                q: q.clone(),
                armed: true,
            })
            .collect()
    }

    /// The queue, shared by `threads` threads (each taking one of the handles), in its pop phase.
    pub(crate) fn popping(self, threads: usize) -> Vec<Popping<T>> {
        let q = Arc::new(PhasedQueue {
            core: self.core,
            barrier: PhaseBarrier::new(threads.max(1)),
        });
        (0..threads.max(1))
            .map(|_| Popping {
                q: q.clone(),
                armed: true,
            })
            .collect()
    }
}

#[allow(dead_code)]
impl<T: Copy> Pushing<T> {
    /// As [`SharedQueueMut::push_slice`], concurrently with the other handles.
    #[inline(always)]
    pub(crate) fn push_slice(&self, slice: &[T]) -> Option<usize> {
        // SAFETY: a `Pushing` handle exists: no handle of this queue is a `Popping` one until
        // every one of them is (`into_popping`'s barrier), so no pop runs meanwhile.
        unsafe { self.q.core.push_slice(slice) }
    }

    /// As [`SharedQueueMut::push`], concurrently with the other handles.
    #[inline(always)]
    pub(crate) fn push(&self, el: T) -> Option<usize> {
        // SAFETY: as in `push_slice`.
        unsafe { self.q.core.push(el) }
    }

    /// Ends this thread's pushes: waits for every handle's (as a barrier of all the threads
    /// sharing the queue), then pops. [`Aborted`] if a thread dropped its handle instead.
    pub(crate) fn into_popping(mut self) -> Result<Popping<T>, Aborted> {
        self.armed = false;
        let q = Arc::clone(&self.q);
        drop(self);
        q.barrier.wait(|| {})?;
        Ok(Popping { q, armed: true })
    }
}

#[allow(dead_code)]
impl<T: Copy> Popping<T> {
    /// The elements pushed, popped ones included.
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.q.core.len()
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// As [`SharedQueueMut::pop`], concurrently with the other handles.
    #[inline(always)]
    pub(crate) fn pop(&self) -> Option<T> {
        // SAFETY: a `Popping` handle exists: no handle of this queue is a `Pushing` one until
        // every one of them is (`into_pushing`'s barrier), so no push runs meanwhile.
        unsafe { self.q.core.pop() }
    }

    /// As [`SharedQueueMut::pop_chunk`], concurrently with the other handles.
    #[inline(always)]
    pub(crate) fn pop_chunk(&self, max: usize) -> Option<&[T]> {
        // SAFETY: as in `pop`, while the chunk (borrowing this handle, which `into_pushing`
        // consumes) is used.
        unsafe { self.q.core.pop_chunk(max) }
    }

    /// As [`SharedQueueMut::slice`].
    #[inline(always)]
    pub(crate) fn slice(&self, start: usize, end: usize) -> Option<&[T]> {
        // SAFETY: as in `pop_chunk`.
        unsafe { self.q.core.slice(start, end) }
    }

    /// Ends this thread's pops: waits for every handle's (as a barrier of all the threads sharing
    /// the queue), the last one in emptying the queue, then pushes. [`Aborted`] if a thread
    /// dropped its handle instead.
    pub(crate) fn into_pushing(mut self) -> Result<Pushing<T>, Aborted> {
        self.armed = false;
        let q = Arc::clone(&self.q);
        drop(self);
        q.barrier.wait(|| q.core.clear())?;
        Ok(Pushing { q, armed: true })
    }
}

/// A scratch array: an algorithm's working memory (see [`MemoryPolicy`]), in RAM or in a
/// memmapped file of its own, removed once the array is dropped, kept out of the heap however
/// large the graph. Zeroed when created.
///
/// Its elements are never dropped: meant for plain data.
#[derive(Debug)]
pub(crate) struct ScratchMem<T> {
    mem: ManuallyDrop<AbstractedProceduralMemoryMut<T>>,
    file_name: String,
}

#[allow(dead_code)]
impl<T> ScratchMem<T> {
    /// A zeroed array of `len` elements: working memory (see
    /// [`SharedSliceMut::working_mem`]), in RAM or in a new file at `file_name` (in place of any
    /// there).
    pub(crate) fn new(file_name: String, len: usize) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: ZeroInit,
    {
        let mem = SharedSliceMut::<T>::working_mem(&file_name, len)?;
        Ok(Self {
            mem: ManuallyDrop::new(mem),
            file_name,
        })
    }

    /// An array of `len` elements, all `value`.
    pub(crate) fn filled(
        file_name: String,
        len: usize,
        value: T,
    ) -> Result<Self, Box<dyn std::error::Error>>
    where
        T: Copy + ZeroInit,
    {
        let mut mem = Self::new(file_name, len)?;
        mem.fill(value);
        Ok(mem)
    }

    #[inline(always)]
    pub(crate) fn shared_slice(&self) -> SharedSliceMut<T> {
        self.mem.shared_slice()
    }
}

impl<T> std::ops::Deref for ScratchMem<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.mem.as_slice()
    }
}

impl<T> std::ops::DerefMut for ScratchMem<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.mem.as_mut_slice()
    }
}

impl<T> Drop for ScratchMem<T> {
    fn drop(&mut self) {
        // unmapped first: some platforms won't remove a mapped file
        // SAFETY: `mem` is dropped only here, once, and not used afterwards (only `file_name` is).
        unsafe { ManuallyDrop::drop(&mut self.mem) };
        let _ = remove_if_exists(&self.file_name);
    }
}

/// A stack of at most a given number of elements, in a memmapped scratch file (see
/// [`ScratchMem`]): for depth first searches and the like, whose stacks may grow as large as the
/// graph.
///
/// Unlike [`ScratchMem`]'s, its elements are owned (and dropped) as a [`Vec`]'s are.
#[derive(Debug)]
pub(crate) struct ScratchStack<T> {
    mem: ScratchMem<std::mem::MaybeUninit<T>>,
    len: usize,
}

#[allow(dead_code)]
impl<T> ScratchStack<T> {
    /// An empty stack of room for `capacity` elements, in a new file at `file_name`.
    pub(crate) fn new(
        file_name: String,
        capacity: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            mem: ScratchMem::new(file_name, capacity)?,
            len: 0,
        })
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.mem.len()
    }

    /// Pushes `value` on the stack.
    ///
    /// # Panics
    ///
    /// If the stack is full.
    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) {
        assert!(
            self.len < self.capacity(),
            "error scratch stack of {} elements is full",
            self.capacity()
        );
        self.mem[self.len].write(value);
        self.len += 1;
    }

    #[inline(always)]
    pub(crate) fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: slot `len` (bounds checked by indexing) was initialized by `push`, and with `len`
        // decremented it's no longer the stack's, so it's read (moved out) only once.
        Some(unsafe { self.mem[self.len].assume_init_read() })
    }

    #[inline(always)]
    pub(crate) fn last(&self) -> Option<&T> {
        self.as_slice().last()
    }

    #[inline(always)]
    pub(crate) fn last_mut(&mut self) -> Option<&mut T> {
        self.as_mut_slice().last_mut()
    }

    /// Removes (and drops) every element.
    pub(crate) fn clear(&mut self) {
        let elements: *mut [T] = self.as_mut_slice();
        self.len = 0;
        // SAFETY: `elements` are the first `len` slots, initialized by `push`, and no longer the
        // stack's (`len` is 0 first, so a panicking drop can't make them dropped twice).
        unsafe { std::ptr::drop_in_place(elements) };
    }

    /// The stack's elements, bottom first.
    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: the first `len <= capacity` slots are initialized (by `push`), and
        // `MaybeUninit<T>` has `T`'s layout; `mem` is owned by `self`, alive for the borrow.
        unsafe { std::slice::from_raw_parts(self.mem.as_ptr() as *const T, self.len) }
    }

    /// The stack's elements, bottom first.
    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as `as_slice`; `&mut self` makes the borrow exclusive (`mem`'s views are
        // never handed out).
        unsafe { std::slice::from_raw_parts_mut(self.mem.as_mut_ptr() as *mut T, self.len) }
    }
}

impl<T> Drop for ScratchStack<T> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Removes a file if there's one: its readers (memory maps, open handles) keep it until they're
/// done with it, and a file created in its place is a new one.
pub(crate) fn remove_if_exists<P: AsRef<std::path::Path>>(path: P) -> std::io::Result<()> {
    // (on Windows, out of the way first: see `set_aside`)
    #[cfg(windows)]
    let Some(path) = set_aside(path.as_ref())? else {
        return Ok(());
    };
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Writes `values` to a new file at `path` (as [`create_new_file`]: whoever maps an old one keeps
/// it), with ordinary writes: unlike stores into a new file's mapping, a full disk is an error
/// here, rather than a `SIGBUS`.
pub(crate) fn write_new_file<T: Copy, P: AsRef<std::path::Path>>(
    path: P,
    values: &[T],
) -> std::io::Result<()> {
    write_new_file_raw(path, values)
}

/// [`write_new_file`], of any elements' bytes (atomics, say): they must be plain data.
fn write_new_file_raw<T, P: AsRef<std::path::Path>>(path: P, values: &[T]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = create_new_file(path)?;
    // SAFETY: `values` is `size_of_val(values)` initialized bytes (its elements are plain data)
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr() as *const u8, std::mem::size_of_val(values))
    };
    file.write_all(bytes)?;
    file.flush()
}

/// Moves the file at `path`, if any, to a name of its own (returned), for it to be removed there:
/// on Windows, a removed file another instance still has open may only be marked for deletion,
/// keeping its name until that instance closes it, and meanwhile removing it again or creating a
/// file there fails ("access denied"). Renamed first, its name is free at once, and the renamed
/// file is removed when that instance closes it.
///
/// Another instance moving or removing the same file at once may make the rename fail ("access
/// denied") while that's in progress: it's retried, briefly (see [`retry_while_denied`]).
#[cfg(windows)]
fn set_aside(path: &std::path::Path) -> std::io::Result<Option<std::ffi::OsString>> {
    static SET_ASIDE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut aside = path.as_os_str().to_owned();
    aside.push(format!(
        ".{}.{}.old",
        std::process::id(),
        SET_ASIDE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    match retry_while_denied(|| std::fs::rename(path, &aside)) {
        Ok(()) => Ok(Some(aside)),
        // (another instance moved or removed it first)
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// `op`, retried while Windows denies it (up to about a second, backing off): files another
/// instance is moving, removing or creating at once are briefly inaccessible, "access denied",
/// where Unix has no such state.
#[cfg(windows)]
fn retry_while_denied<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let mut wait = std::time::Duration::from_micros(100);
    let mut waited = std::time::Duration::ZERO;
    loop {
        match op() {
            Err(e)
                if e.kind() == std::io::ErrorKind::PermissionDenied
                    && waited < std::time::Duration::from_secs(1) =>
            {
                std::thread::sleep(wait);
                waited += wait;
                wait = (wait * 2).min(std::time::Duration::from_millis(50));
            }
            result => return result,
        }
    }
}

/// Creates a new, empty file at `path`, in place of any there: readers of the one there keep it.
/// Never opens another's: if another file appears at `path` between removing the old one and
/// creating this one (another writer's), that's removed in turn, until this one is created.
pub(crate) fn create_new_file<P: AsRef<std::path::Path>>(
    path: P,
) -> std::io::Result<std::fs::File> {
    loop {
        remove_if_exists(path.as_ref())?;
        let create = || {
            OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .open(path.as_ref())
        };
        // (on Windows, while another instance is creating or removing a file there, creating it
        // may be briefly denied: see `retry_while_denied`)
        #[cfg(windows)]
        let created = retry_while_denied(create);
        #[cfg(not(windows))]
        let created = create();
        match created {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            file => return file,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Policies parse from their names, in any case, and nothing else.
    #[test]
    fn memory_policies_parse_from_their_names() {
        assert_eq!("auto".parse(), Ok(MemoryPolicy::Auto));
        assert_eq!("RAM".parse(), Ok(MemoryPolicy::Ram));
        assert_eq!("Disk".parse(), Ok(MemoryPolicy::Disk));
        assert!("ssd".parse::<MemoryPolicy>().is_err());
        for p in [MemoryPolicy::Auto, MemoryPolicy::Ram, MemoryPolicy::Disk] {
            assert_eq!(MemoryPolicy::from_u8(p.to_u8()), p);
        }
    }

    /// Working memory is a file's under `Disk` and anonymous under `Ram`, zeroed either way, and
    /// RAM working memory is counted against `Auto`'s budget until dropped.
    #[test]
    fn working_memory_goes_where_its_policy_says() {
        let dir = std::env::temp_dir().join(format!("working_mem_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.tmp").to_string_lossy().into_owned();
        let disk = SharedSliceMut::<u64>::working_mem_with(&path, 100, MemoryPolicy::Disk).unwrap();
        assert!(!disk.in_ram() && Path::new(&path).exists());
        assert!(disk.as_slice().iter().all(|&x| x == 0));
        drop(disk);
        remove_if_exists(&path).unwrap();
        let ram = SharedSliceMut::<u64>::working_mem_with(&path, 100, MemoryPolicy::Ram).unwrap();
        assert!(ram.in_ram() && !Path::new(&path).exists());
        assert!(ram.as_slice().iter().all(|&x| x == 0));
        // (other tests' working memory comes and goes meanwhile: only this one's bytes are sure
        // to be counted while it's alive)
        assert!(ram_use().in_use >= 800);
        drop(ram);
        // more than any machine has: on disk under `Auto`
        assert!(!MemoryPolicy::Auto.in_ram(usize::MAX));
        let _ = fs::remove_dir_all(&dir);
    }

    /// Anonymous memory is zeroed, writable, and of any length, empty included.
    #[test]
    fn anonymous_memory_is_zeroed_and_writable() {
        let mut mem = SharedSliceMut::<u64>::abst_mem_anon(1000).unwrap();
        assert_eq!(mem.as_slice().len(), 1000);
        assert!(mem.as_slice().iter().all(|&x| x == 0));
        mem.as_mut_slice()[999] = 7;
        assert_eq!(mem.as_slice()[999], 7);
        mem.flush().unwrap();
        let empty = SharedSliceMut::<u64>::abst_mem_anon(0).unwrap();
        assert!(empty.as_slice().is_empty());
    }
    use memmap2::{Mmap, MmapMut};
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::mem::size_of;
    use std::path::{Path, PathBuf};

    #[test]
    fn scratch_mem_is_zeroed_and_removed_when_dropped() {
        let dir = std::env::temp_dir().join(format!("scratch_mem_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mem.tmp").to_string_lossy().into_owned();
        {
            let mut mem = ScratchMem::<u64>::new(path.clone(), 1000).unwrap();
            assert!(mem.iter().all(|&x| x == 0));
            mem[999] = 7;
            assert_eq!(mem[999], 7);
            // a file only if not in RAM (see `memory_policy`)
            assert_eq!(Path::new(&path).exists(), !mem.mem.in_ram());
            let filled =
                ScratchMem::<u32>::filled(dir.join("f.tmp").to_string_lossy().into_owned(), 3, 9)
                    .unwrap();
            assert_eq!(&filled[..], &[9, 9, 9]);
        }
        assert!(!Path::new(&path).exists());
        assert!(!dir.join("f.tmp").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scratch_stack_behaves_as_a_vec() {
        use std::rc::Rc;
        let dir = std::env::temp_dir().join(format!("scratch_stack_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stack.tmp").to_string_lossy().into_owned();
        let mut s = ScratchStack::<(u32, u64)>::new(path.clone(), 3).unwrap();
        assert!(s.is_empty() && s.pop().is_none() && s.last().is_none());
        s.push((1, 10));
        s.push((2, 20));
        s.last_mut().unwrap().1 += 1;
        assert_eq!(s.as_slice(), &[(1, 10), (2, 21)]);
        assert_eq!(s.pop(), Some((2, 21)));
        s.push((3, 30));
        s.push((4, 40));
        assert_eq!(s.len(), 3);
        s.as_mut_slice().reverse();
        assert_eq!(s.as_slice(), &[(4, 40), (3, 30), (1, 10)]);
        s.clear();
        assert!(s.is_empty());
        drop(s);
        assert!(!Path::new(&path).exists());

        // owned elements are dropped exactly once: popped, cleared or left on the stack
        let rc = Rc::new(());
        let mut s = ScratchStack::<Rc<()>>::new(path.clone(), 4).unwrap();
        for _ in 0..4 {
            s.push(rc.clone());
        }
        drop(s.pop());
        assert_eq!(Rc::strong_count(&rc), 4);
        drop(s);
        assert_eq!(Rc::strong_count(&rc), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[should_panic(expected = "full")]
    fn scratch_stack_overflow_panics() {
        let path = std::env::temp_dir()
            .join(format!("scratch_stack_full_{}.tmp", std::process::id()))
            .to_string_lossy()
            .into_owned();
        let mut s = ScratchStack::<u8>::new(path, 1).unwrap();
        s.push(1);
        s.push(2);
    }

    // ---------------- helpers ----------------

    /// Create a unique temp file path in the OS temp dir.
    fn temp_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        // add pid + time for uniqueness without extra crates
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("sharedslice_{pid}_{nanos}_{name}"));
        p
    }

    /// Create a file with the given raw bytes, return the opened File (read-only).
    fn create_file_with_bytes(path: &Path, bytes: &[u8]) -> File {
        // create/truncate and write
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(path)
                .expect("create temp file");
            f.write_all(bytes).expect("write bytes");
            f.sync_all().ok();
        }
        // reopen read-only to match function signature expectations
        OpenOptions::new()
            .read(true)
            .open(path)
            .expect("reopen readonly")
    }

    fn create_rw_file_with_bytes(path: &Path, bytes: &[u8]) -> File {
        // write and keep a read+write handle (for map_mut)
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .expect("create temp file");
        f.write_all(bytes).expect("write bytes");
        f.sync_all().ok();
        f
    }

    fn write_bytes(path: &Path, bytes: &[u8]) {
        let mut f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(path)
            .expect("create tmp");
        f.write_all(bytes).expect("write");
        f.sync_all().ok();
    }

    fn read_all(path: &Path) -> Vec<u8> {
        let mut v = Vec::new();
        let mut f = OpenOptions::new().read(true).open(path).expect("open ro");
        f.read_to_end(&mut v).expect("read");
        v
    }

    // Compile-time check: SharedSlice<T> is Send+Sync for any T (as declared).
    fn assert_send_sync<T: Send + Sync>() {}
    #[test]
    fn sharedslice_is_send_sync() {
        assert_send_sync::<SharedSlice<u64>>();
        assert_send_sync::<SharedSlice<()>>();
    }

    // ---------------- from_slice / basics ----------------

    #[test]
    fn from_slice_and_access() {
        let a: [u32; 3] = [1, 2, 3];
        let ss = SharedSlice::from_slice(&a);
        assert_eq!(ss.len(), 3);
        assert!(!ss.is_empty());
        assert_eq!(*ss.get(0), 1);
        assert_eq!(*ss.get(1), 2);
        assert_eq!(*ss.get(2), 3);
        assert_eq!(ss.as_slice(), &a);
    }

    // ---------------- from_vec (pointer/len stay valid while vec lives) ----------------

    #[test]
    #[allow(clippy::clone_on_copy)]
    fn from_vec_while_vec_alive() {
        let v = vec![10usize, 20, 30, 40];
        let ss = SharedSlice::from_vec(&v).unwrap();
        // use without dropping v
        assert_eq!(ss.len(), v.len());
        assert_eq!(ss.as_slice(), &v[..]);
        assert_eq!(*ss.get(3), 40);
        // ensure clone reuses same view
        let ss2 = ss.clone();
        assert_eq!(ss2.as_slice(), ss.as_slice());
    }

    // ---------------- slice() bounds and truncation ----------------

    #[test]
    fn slice_within_and_truncated_end() {
        let a = [5u8, 6, 7, 8, 9];
        let ss = SharedSlice::from_slice(&a);
        // within bounds
        let s = ss.slice(1, 4).expect("slice");
        assert_eq!(s, &[6, 7, 8]);

        // end beyond len should truncate to len
        let s2 = ss.slice(3, 99).expect("slice");
        assert_eq!(s2, &[8, 9]);

        // start > len -> None
        assert!(ss.slice(6, 7).is_none());
        // NOTE: start > end is undefined in this API; we do not test it to avoid UB.
    }

    // ---------------- from_file<u64>: ok path ----------------

    #[test]
    fn from_file_u64_ok() {
        // prepare 3 u64s
        let vals: [u64; 3] = [10, 20, 30];
        let bytes: &[u8] = bytemuck::cast_slice(&vals);
        let p = temp_path("u64_ok.bin");
        let f = create_file_with_bytes(&p, bytes);

        let (ss, _mmap): (SharedSlice<u64>, Mmap) = SharedSlice::from_file(&f).expect("map file");
        assert_eq!(ss.len(), 3);
        assert_eq!(*ss.get(0), 10);
        assert_eq!(*ss.get(1), 20);
        assert_eq!(*ss.get(2), 30);

        let _ = fs::remove_file(p);
    }

    // ---------------- from_file<u64>: bad length (not multiple of size) ----------------

    #[test]
    fn from_file_u64_bad_len_errors() {
        // file length 10 (not multiple of 8)
        let p = temp_path("u64_badlen.bin");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.set_len(10).unwrap();
            f.seek(SeekFrom::Start(10)).unwrap();
            f.flush().ok();
        }
        let f = OpenOptions::new().read(true).open(&p).unwrap();
        let err = SharedSlice::<u64>::from_file(&f).unwrap_err();
        let s = err.to_string();
        assert!(
            s.contains("file length is not a multiple of u64"),
            "unexpected error: {s}"
        );
        let _ = fs::remove_file(p);
    }

    // ---------------- from_file<()>: zero-sized type (zst) path ----------------

    #[test]
    fn from_file_zst_ok_when_len_is_one() {
        // for ZST, function requires file length == 1
        let p = temp_path("zst_len1.bin");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.set_len(1).unwrap();
            f.write_all(&[0u8]).unwrap();
            f.flush().ok();
        }
        let f = OpenOptions::new().read(true).open(&p).unwrap();
        let (ss, _mmap): (SharedSlice<()>, Mmap) = SharedSlice::from_file(&f).unwrap();
        assert_eq!(ss.len(), 1);
        // Can take a reference to the unit value
        let _unit: &() = ss.get(0);
        let _ = fs::remove_file(p);
    }

    #[test]
    fn from_file_zst_wrong_len_errors() {
        // for ZST, length must be exactly 1
        let p = temp_path("zst_len0.bin");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.set_len(0).unwrap();
            f.flush().ok();
        }
        let f = OpenOptions::new().read(true).open(&p).unwrap();
        let err = SharedSlice::<()>::from_file(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("file length for o length types should be 1"),
            "unexpected error: {}",
            err
        );
        let _ = fs::remove_file(p);
    }

    // ---------------- as_slice matches get loop ----------------

    #[test]
    fn as_slice_matches_get() {
        let v = [100i32, 200, 300, 400, 500];
        let ss = SharedSlice::from_slice(&v[..]);
        let s = ss.as_slice();
        (0..ss.len()).for_each(|i| {
            assert_eq!(s[i], *ss.get(i));
        });
    }

    #[test]
    fn sharedslice_mut_is_send_sync() {
        assert_send_sync::<SharedSliceMut<u64>>();
        assert_send_sync::<SharedSliceMut<()>>();
    }

    // ---------- from_slice / basic access ----------
    #[test]
    fn from_slice_mut_and_access() {
        let mut a = [1u32, 2, 3, 4];
        let mut ss = SharedSliceMut::from_slice(&mut a);
        assert_eq!(ss.len(), 4);
        assert!(!ss.is_empty());
        assert_eq!(*ss.get(0), 1);
        *ss.get_mut(1) = 20;
        assert_eq!(a[1], 20);

        // as_mut_slice roundtrip
        ss.as_mut_slice().swap(2, 3);
        assert_eq!(a, [1, 20, 4, 3]);
    }

    // ---------- from_vec (reflect changes) ----------
    #[test]
    #[allow(clippy::clone_on_copy)]
    fn from_vec_reflects_changes() {
        let mut v = vec![10usize, 20, 30];
        let mut ss = SharedSliceMut::from_vec(&mut v).unwrap();
        ss.as_mut_slice()[1] = 200;
        assert_eq!(v, vec![10, 200, 30]);

        // clone keeps same view
        let ss2 = ss.clone();
        assert_eq!(ss2.as_slice(), ss.as_slice());
    }

    // ---------- slicing (immut/mut) ----------
    #[test]
    fn slice_and_mut_slice_ranges() {
        let mut a = [5u8, 6, 7, 8, 9];
        let mut ss = SharedSliceMut::from_slice(&mut a);
        let s = ss.slice(1, 4).unwrap();
        assert_eq!(s, &[6, 7, 8]);

        {
            let m = ss.mut_slice(2, 5).unwrap();
            m.copy_from_slice(&[70, 80, 90]);
        }
        assert_eq!(a, [5, 6, 70, 80, 90]);
    }

    #[test]
    fn from_file_u64_ok_and_write() {
        let vals: [u64; 3] = [100, 200, 300];
        let bytes: &[u8] = bytemuck::cast_slice(&vals);
        let p = temp_path("u64_ok_mut.bin");
        let f = create_rw_file_with_bytes(&p, bytes); // <-- was read-only

        let (mut ss, mmap): (SharedSliceMut<u64>, MmapMut) =
            SharedSliceMut::from_file(&f).expect("map");
        assert_eq!(ss.len(), 3);
        assert_eq!(*ss.get(1), 200);
        *ss.get_mut(1) = 222;
        mmap.flush().ok();
        let _ = fs::remove_file(p);
    }

    #[test]
    fn from_file_u64_bad_len_errors_2() {
        // length 10 (not multiple of 8)
        let p = temp_path("u64_badlen_mut.bin");
        let f = {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p)
                .unwrap();
            f.set_len(10).unwrap();
            f // keep RW handle for map_mut
        };

        let err = SharedSliceMut::<u64>::from_file(&f).unwrap_err();
        assert!(
            err.to_string()
                .contains("file length is not a multiple of u64"),
            "unexpected err: {err}"
        );
        let _ = fs::remove_file(p);
    }

    #[test]
    fn from_file_zst_len1_ok_and_wrong_len_errors() {
        // ok: len==1
        let p1 = temp_path("zst_len1_mut.bin");
        let f1 = {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p1)
                .unwrap();
            f.set_len(1).unwrap();
            f.write_all(&[0]).unwrap();
            f // keep RW handle for map_mut
        };
        let (ss, _mmap) = SharedSliceMut::<()>::from_file(&f1).unwrap();
        assert_eq!(ss.len(), 1);
        let _ = fs::remove_file(&p1);

        // bad: len != 1
        let p0 = temp_path("zst_len0_mut.bin");
        let f0 = {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(&p0)
                .unwrap();
            f.set_len(0).unwrap();
            f
        };
        let err = SharedSliceMut::<()>::from_file(&f0).unwrap_err();
        assert!(
            err.to_string()
                .contains("file length for 0 length types should be 1"),
            "unexpected err: {err}"
        );
        let _ = fs::remove_file(p0);
    }

    // ---------- cast<U> ----------
    #[test]
    fn cast_same_size_ok_and_diff_size_none() {
        let mut a = [1u32, 2, 3, 4];
        let ss = SharedSliceMut::from_slice(&mut a);

        // same size
        // SAFETY: `u32` to `u32`: the same type, size and alignment
        let b: Option<SharedSliceMut<u32>> = unsafe { ss.cast::<u32>() };
        assert!(b.is_some());
        assert_eq!(b.unwrap().len(), ss.len());

        // different size
        // SAFETY: the sizes differ, so `cast` returns `None`: no view is made
        let c: Option<SharedSliceMut<u64>> = unsafe { ss.cast::<u64>() };
        assert!(c.is_none());
    }

    #[test]
    fn cast_rejects_memory_misaligned_for_the_target() {
        // `[u8; 4]`s one byte into a `u32` buffer: as large as `u32`s, but misaligned for them
        let mut words = [0u32; 3];
        let bytes: &mut [[u8; 4]] =
            bytemuck::cast_slice_mut(&mut bytemuck::cast_slice_mut::<u32, u8>(&mut words)[1..9]);
        let ss = SharedSliceMut::from_slice(bytes);
        // SAFETY: misaligned for `u32`, so `cast` returns `None`: no view is made
        assert!(unsafe { ss.cast::<u32>() }.is_none());

        let aligned = SharedSliceMut::from_slice(&mut words[..]);
        // SAFETY: `u32` to `[u8; 4]`: the same size, alignment 1, any bytes valid
        assert!(unsafe { aligned.cast::<[u8; 4]>() }.is_some());
    }

    // ---------- write_slice ----------
    #[test]
    fn write_slice_copies_content() {
        let mut dst = [0i32; 6];
        let mut ss = SharedSliceMut::from_slice(&mut dst);
        let next = ss.write_slice(1, &[9, 8, 7]).unwrap();
        assert_eq!(next, 4); // 1 + 3
        assert_eq!(dst, [0, 9, 8, 7, 0, 0]);
    }

    // ---------- write_shared_slice / write_shared_slice_mut ----------
    #[test]
    fn write_shared_slice_variants_copy_content() {
        // prepare dst
        let mut dst = [0usize; 6];
        let mut dss = SharedSliceMut::from_slice(&mut dst);

        // immutable source
        let src = [10usize, 11, 12, 13];
        let ssrc = SharedSlice::from_slice(&src);

        // copy 4 elems from src[0..4] into dst starting at 2
        let r1 = dss.write_shared_slice(ssrc, 2, 0, 4).unwrap();
        assert_eq!(dst, [0, 0, 10, 11, 12, 13]);
        // return value is idx + slice.len() (quirk of current impl)
        assert_eq!(r1, 2 + ssrc.len());

        // mutable source
        let mut srcm: [usize; 5] = [100, 200, 255, 300, 400];
        let ssrcm = SharedSliceMut::from_slice(&mut srcm);
        let mut dss2 = SharedSliceMut::from_slice(&mut dst);
        let r2 = dss2.write_shared_slice_mut(ssrcm, 0, 1, 3).unwrap();
        assert_eq!(dst[0..3], [200, 255, 300]);
        assert_eq!(r2, ssrcm.len()); // same quirk
    }

    // ---------- out-of-bounds panics ----------
    #[test]
    #[should_panic(expected = "index")]
    fn get_panics_oob() {
        let mut a = [1u8, 2, 3];
        let ss = SharedSliceMut::from_slice(&mut a);
        let _ = ss.get(5);
    }

    #[test]
    #[should_panic(expected = "index")]
    fn get_mut_panics_oob() {
        let mut a = [1u8, 2, 3];
        let mut ss = SharedSliceMut::from_slice(&mut a);
        let _ = ss.get_mut(5);
    }

    // ---------- pointer getters ----------
    #[test]
    fn ptrs_are_consistent() {
        let mut a = [1i64, 2, 3];
        let mut ss = SharedSliceMut::from_slice(&mut a);
        assert_eq!(ss.as_ptr(), a.as_ptr());
        assert_eq!(ss.as_mut_ptr(), a.as_mut_ptr());
    }
    /// Build a queue with capacity `cap` backed by a Vec<u64> of zeros.
    /// Returns (queue, backing_buffer) — keep the Vec alive!
    fn make_queue_u64(cap: usize) -> (SharedQueueMut<u64>, Vec<u64>) {
        let mut buf = vec![0u64; cap];
        let ss = SharedSliceMut::from_slice(&mut buf[..]);
        let q = SharedQueueMut::from_shared_slice(ss);
        (q, buf)
    }

    // --- basic push/pop FIFO --------------------------------------------------

    #[test]
    fn queue_push_pop_fifo() {
        let (mut q, mut _buf) = make_queue_u64(8);

        assert_eq!(q.len(), 0);
        assert!(q.is_empty());

        // push three
        assert_eq!(q.push(10), Some(0));
        assert_eq!(q.push(20), Some(1));
        assert_eq!(q.push(30), Some(2));
        assert_eq!(q.len(), 3);

        // pop in FIFO order
        assert_eq!(q.pop(), Some(10));
        assert_eq!(q.pop(), Some(20));
        assert_eq!(q.pop(), Some(30));
        assert_eq!(q.pop(), None);
        assert!(q.len() >= 3, "len() counts pushes only in current impl");
        // We only assert pop order; len/read/write counters are internal.
    }

    // --- fill to capacity and overflow push ----------------------------------

    #[test]
    fn queue_push_until_full_then_fail() {
        let cap = 4;
        let (mut q, mut _buf) = make_queue_u64(cap);

        // push exactly `cap` items succeeds
        for i in 0..cap {
            assert_eq!(q.push(i as u64), Some(i));
        }
        // next push should fail
        assert_eq!(q.push(999), None);
    }

    // --- push_slice partial fit succeeds -------------------------------------

    #[test]
    fn push_slice_partial_fit_succeeds() {
        let (mut q, buf) = make_queue_u64(8);

        // Start with three singles
        assert_eq!(q.push(1), Some(0));
        assert_eq!(q.push(2), Some(1));
        assert_eq!(q.push(3), Some(2));

        // Now push a slice of length 4; 3 + 4 < 8 so it fits
        let start = q.push_slice(&[4, 5, 6, 7]).expect("slice should fit");
        assert_eq!(start, 3);

        // Verify backing buffer was written as expected
        assert_eq!(&buf[..7], &[1, 2, 3, 4, 5, 6, 7]);
    }

    // --- pop_chunk claims disjoint chunks covering every element once ---------

    #[test]
    fn pop_chunk_claims_each_element_once() {
        let (mut q, mut _buf) = make_queue_u64(10);
        q.push_slice(&[1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(q.pop_chunk(3), Some(&[1, 2, 3][..]));
        assert_eq!(q.pop(), Some(4));
        assert_eq!(q.pop_chunk(5), Some(&[5, 6, 7][..]));
        assert_eq!(q.pop_chunk(5), None);
        assert_eq!(q.pop(), None);
    }

    // --- push_slice exact fit (a full queue's worth) succeeds, one more doesn't ---

    #[test]
    fn push_slice_exact_fit_succeeds() {
        let (mut q, mut _buf) = make_queue_u64(5);
        assert_eq!(
            q.push_slice(&[1, 2, 3, 4, 5]),
            Some(0),
            "an exact fit should succeed"
        );
        assert_eq!(q.len(), 5);
        assert_eq!(
            q.push_slice(&[6]),
            None,
            "a full queue should reject more elements"
        );
        assert_eq!(q.len(), 5);
    }

    // --- a failed push_slice isn't given back, so it never hands a slot out twice ---

    #[test]
    fn push_slice_failure_keeps_queue_full() {
        let (mut q, buf) = make_queue_u64(5);
        assert_eq!(q.push_slice(&[1, 2, 3]), Some(0));
        assert_eq!(q.push_slice(&[4, 5, 6]), None, "3 + 3 elements don't fit 5");
        // would fit the two free slots, but the failed push's claim stays
        assert_eq!(q.push_slice(&[7]), None);
        assert_eq!(q.push(8), None);
        assert_eq!(q.len(), 3);
        assert_eq!(&buf[..3], &[1, 2, 3]);
    }

    // --- slice() respects read pointer (clamps to unread region) --------------

    #[test]
    fn slice_clamps_to_unread_after_pops() {
        let (mut q, mut _buf) = make_queue_u64(10);

        // push six
        for i in 1..=6 {
            q.push(i);
        }
        // pop two
        assert_eq!(q.pop(), Some(1));
        assert_eq!(q.pop(), Some(2));

        // Ask for a slice that starts before `read`; it should clamp to unread
        let s = q.slice(0, 6).expect("slice");
        // Expect unread portion [3,4,5,6]
        assert_eq!(s, &[3, 4, 5, 6]);
        // past the length, clamped; a start past it, crossing, `None` (rather than out of bounds)
        assert_eq!(q.slice(4, 100), Some(&[5, 6][..]));
        assert_eq!(q.slice(7, 100), None);
        assert_eq!(q.slice(5, 4), None);
    }

    // --- clear() resets indices so pushes start from zero again ----------------

    #[test]
    fn clear_resets_and_allows_reuse() {
        let (mut q, buf) = make_queue_u64(4);

        assert_eq!(q.push(11), Some(0));
        assert_eq!(q.push(22), Some(1));
        q.clear();

        // After clear, start from 0 again
        assert_eq!(q.push(99), Some(0));
        assert_eq!(buf[0], 99);
    }

    // --- shared by threads: phases switch together, the queue emptied for pushes -------

    #[test]
    fn handles_switch_phases_together() {
        let threads = 4;
        let per_thread = 1000;
        let (q, _buf) = make_queue_u64(threads * per_thread);
        let handles = q.pushing(threads);
        let rounds: Vec<Vec<u64>> = std::thread::scope(|s| {
            let workers: Vec<_> = handles
                .into_iter()
                .enumerate()
                .map(|(t, mut pushing)| {
                    s.spawn(move || {
                        let mut popped = vec![];
                        for round in 0..3u64 {
                            // each thread pushes its own values, half one by one
                            let base = round * 1_000_000 + (t * per_thread) as u64;
                            let values: Vec<u64> = (base..base + per_thread as u64).collect();
                            let (ones, slice) = values.split_at(per_thread / 2);
                            for &v in ones {
                                pushing.push(v).expect("fits");
                            }
                            pushing.push_slice(slice).expect("fits");
                            let popping = pushing.into_popping().unwrap();
                            // every thread's pushes are in, none lost
                            assert_eq!(popping.len(), threads * per_thread);
                            while let Some(chunk) = popping.pop_chunk(7) {
                                popped.extend_from_slice(chunk);
                            }
                            while let Some(v) = popping.pop() {
                                popped.push(v);
                            }
                            // emptied by the last thread in, before any pushes again
                            pushing = popping.into_pushing().unwrap();
                        }
                        popped
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });
        // every value pushed popped once, each round
        let mut all: Vec<u64> = rounds.concat();
        all.sort_unstable();
        let want: Vec<u64> = (0..3u64)
            .flat_map(|round| {
                (0..(threads * per_thread) as u64).map(move |v| round * 1_000_000 + v)
            })
            .collect();
        assert_eq!(all, want);
    }

    #[test]
    fn handles_start_popping() {
        let (mut q, _buf) = make_queue_u64(4);
        q.push(5);
        let mut handles = q.popping(1);
        let popping = handles.pop().unwrap();
        assert_eq!(popping.slice(0, 4), Some(&[5][..]));
        assert_eq!(popping.pop(), Some(5));
        let pushing = popping.into_pushing().unwrap();
        assert_eq!(pushing.push(6), Some(0), "emptied");
    }

    // --- a thread stopping early lets the others out, rather than leave them waiting ---------

    /// Runs `f` on a thread of its own: its result, or a failure if it takes 10 s (a hang).
    fn within_10s<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(std::time::Duration::from_secs(10))
            .expect("threads waiting for one that stopped early hung")
    }

    /// One thread of four fails mid-run, the others already waiting for it at the queue's
    /// barrier (or about to): they get `Aborted`, and the failure is the error reported.
    #[test]
    fn a_thread_failing_aborts_the_queue_barrier() {
        let result = within_10s(|| {
            let threads = 4;
            let mut buf = vec![0u64; 64];
            let q = SharedQueueMut::from_shared_slice(SharedSliceMut::from_slice(&mut buf));
            let handles = q.pushing(threads);
            crossbeam::thread::scope(|s| {
                let workers: Vec<_> = handles
                    .into_iter()
                    .enumerate()
                    .map(|(t, pushing)| {
                        s.spawn(move |_| -> ThreadResult<()> {
                            pushing.push(t as u64);
                            if t == 2 {
                                // (the others wait for it meanwhile)
                                std::thread::sleep(std::time::Duration::from_millis(100));
                                return Err("error thread 2 failed".into());
                            }
                            let popping = pushing.into_popping()?;
                            popping.into_pushing()?;
                            Ok(())
                        })
                    })
                    .collect();
                // each of the others got `Aborted` rather than hang
                join_all(workers).map_err(|e| e.to_string())
            })
            .unwrap()
        });
        assert_eq!(result, Err("error thread 2 failed".to_string()));
    }

    /// A thread panicking between plain barrier waits (its handle dropped as it unwinds): the
    /// others get `Aborted`, and the panic is the error reported.
    #[test]
    fn a_thread_panicking_aborts_the_barrier() {
        let result = within_10s(|| {
            let threads = 3;
            let barriers = BarrierHandle::new(threads);
            crossbeam::thread::scope(|s| {
                let workers: Vec<_> = barriers
                    .into_iter()
                    .enumerate()
                    .map(|(t, barrier)| {
                        s.spawn(move |_| -> ThreadResult<usize> {
                            barrier.wait()?;
                            if t == 0 {
                                std::thread::sleep(std::time::Duration::from_millis(100));
                                panic!("thread 0 broke");
                            }
                            barrier.wait()?;
                            Ok(t)
                        })
                    })
                    .collect();
                join_all(workers).map_err(|e| e.to_string())
            })
            .unwrap()
        });
        let error = result.expect_err("a thread panicked");
        assert!(error.contains("thread 0 broke"), "{error}");
    }

    /// Threads finishing normally, dropping their handles past their last wait, don't abort
    /// anything: every wait before it completes.
    #[test]
    fn barriers_complete_when_no_thread_stops_early() {
        let result = within_10s(|| {
            let threads = 5;
            let barriers = BarrierHandle::new(threads);
            crossbeam::thread::scope(|s| {
                let workers: Vec<_> = barriers
                    .into_iter()
                    .enumerate()
                    .map(|(t, barrier)| {
                        s.spawn(move |_| -> ThreadResult<usize> {
                            for _ in 0..100 {
                                barrier.wait()?;
                            }
                            Ok(t)
                        })
                    })
                    .collect();
                join_all(workers).map_err(|e| e.to_string())
            })
            .unwrap()
        });
        assert_eq!(result, Ok(vec![0, 1, 2, 3, 4]));
    }

    // --- pop from empty returns None -----------------------------------------

    #[test]
    fn pop_from_empty_is_none() {
        let (mut q, _buf) = make_queue_u64(3);
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn apm_from_file_name_u64_and_basic_ops() {
        // prepare 3 u64s
        let vals: [u64; 3] = [10, 20, 30];
        let bytes: &[u8] = bytemuck::cast_slice(&vals);
        let p = temp_path("imm_u64.bin");
        write_bytes(&p, bytes);

        // immutable mapping from file name (RO is fine)
        let apm: AbstractedProceduralMemory<u64> =
            AbstractedProceduralMemory::from_file_name(p.to_str().unwrap()).expect("map ro");

        assert_eq!(apm.len(), 3);
        assert!(!apm.is_empty());
        assert_eq!(*apm.get(0), 10);
        assert_eq!(apm.as_slice(), &[10, 20, 30]);

        // slicing
        let s = apm.slice(1, 3).unwrap();
        assert_eq!(s, &[20, 30]);

        // shared_slice clone
        let ss = apm.shared_slice();
        assert_eq!(ss.as_slice(), &[10, 20, 30]);

        let _ = fs::remove_file(p);
    }

    // ---------------- AbstractedProceduralMemoryMut<T> (mutable) ----------------

    #[test]
    fn apm_mut_from_file_len_roundtrip_and_flush() {
        // Create empty file, open RW, and ask APMMut to size & map it
        let p = temp_path("mut_from_file_len.bin");
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&p)
            .expect("open rw");

        // map space for 4 u64s
        let mut apm: AbstractedProceduralMemoryMut<u64> =
            AbstractedProceduralMemoryMut::from_file(&file, 4).expect("map mut len");
        assert_eq!(apm.len(), 4);

        // write via as_mut_slice
        apm.as_mut_slice().copy_from_slice(&[100, 200, 300, 400]);
        assert_eq!(apm.as_slice(), &[100, 200, 300, 400]);

        // mutate a single cell
        *apm.get_mut(2) = 333;
        assert_eq!(apm.as_slice(), &[100, 200, 333, 400]);

        // slice / mut_slice
        let s = apm.slice(1, 4).unwrap();
        assert_eq!(s, &[200, 333, 400]);

        {
            let m = apm.mut_slice(0, 2).unwrap();
            m.copy_from_slice(&[7, 8]);
        }
        assert_eq!(apm.as_slice(), &[7, 8, 333, 400]);

        // flush to disk and verify bytes
        apm.flush().expect("flush");

        // read back and check the four u64s
        let raw = read_all(&p);
        assert_eq!(raw.len(), 4 * size_of::<u64>());
        // (decoded, not cast: a `Vec<u8>` isn't aligned for `u64`)
        let back: Vec<u64> = raw
            .chunks_exact(size_of::<u64>())
            .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(back, [7, 8, 333, 400]);

        let _ = fs::remove_file(p);
    }

    // ---------------- tiny sanity for is_empty/len ----------------

    #[test]
    fn apm_len_and_empty_report() {
        let vals: [u8; 0] = [];
        let p = temp_path("imm_empty.bin");
        write_bytes(&p, &vals);

        let apm: AbstractedProceduralMemory<u8> =
            AbstractedProceduralMemory::from_file_name(p.to_str().unwrap()).expect("map ro");

        assert_eq!(apm.len(), 0);
        assert!(apm.is_empty());
        assert_eq!(apm.as_slice(), &[]);

        let _ = fs::remove_file(p);
    }

    #[test]
    fn apm_mut_from_file_name_does_not_zero_or_resize_and_persists_changes() {
        // Prepare a file with non-zero, distinctive content.
        let path = temp_path("mut_no_zero.bin");
        let original: Vec<u8> = (0..64).map(|i| (i as u8) ^ 0xA5).collect();
        write_bytes(&path, &original);
        let orig_len = fs::metadata(&path).unwrap().len();

        // Map mutably via from_file_name (must open with .write(true) internally).
        let mut apm = AbstractedProceduralMemoryMut::<u8>::from_file_name(path.to_str().unwrap())
            .expect("map_mut should work and not zero/resize");

        // 1) Contents are untouched (no zeroing).
        assert_eq!(apm.as_slice(), &original[..]);

        // 2) File size unchanged (no resize/truncate).
        assert_eq!(fs::metadata(&path).unwrap().len(), orig_len);

        // Mutate a single byte and flush.
        apm.as_mut_slice()[10] ^= 0xFF;
        apm.flush().expect("flush");

        // Re-read from disk: only that one byte changed; size still the same.
        let new_bytes = read_all(&path);
        assert_eq!(new_bytes.len() as u64, orig_len);

        let mut expected = original.clone();
        expected[10] ^= 0xFF;
        assert_eq!(new_bytes, expected);

        // Ensure exactly one byte differs.
        let diff_count = expected
            .iter()
            .zip(original.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(diff_count, 1, "only one byte should have changed");

        let _ = fs::remove_file(path);
    }
}
