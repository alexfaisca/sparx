# TODO

Known issues and planned work, most important first.

## Soundness

- **File bytes are taken to be valid `T`s.** `AbstractedProceduralMemory[Mut]::from_file_name`
  ([src/shared_slice.rs](src/shared_slice.rs)) reads an existing file's bytes as `T`s, checking
  nothing: fine for integers and floats, undefined behaviour for a `bool` that isn't 0 or 1.
  Require a marker for types valid whatever their bytes (like `bytemuck::AnyBitPattern`), next to
  `ZeroInit`. No runtime cost.
- **`SharedSlice::abstract_mem(.., mmapped = false)` clones dangle.** `AbstractedProceduralMemory`
  derives `Clone`, which copies the view's pointer into the original's `Vec`: once the original is
  dropped, the clone reads freed memory. Implement `Clone` by hand (the view pointing at the
  clone's own `Vec`), or remove the `Vec` mode if nothing uses it. Crate internal.
- **`SharedQueueMut`'s contract isn't enforced by types.** Pushes may not run concurrently with
  pops (see its docs): every user alternates phases, but nothing stops a new one from mixing them.
  A push handle and a pop handle, each borrowing the queue mutably, would enforce it at no cost.
- **Unchecked ranges, by choice (hot loops).** `SharedSlice::slice` (`start <= end`),
  `SharedQueueMut::slice` (`start` when `end` is clamped) and `write_shared_slice[_mut]`
  (`from + len <= slice.len`) leave these to their callers, crate internal. Documented in their
  `SAFETY` comments; revisit if a caller ever derives them from input.
- **`static mut CTR` in [src/main.rs](src/main.rs)** assumes the CLI is single threaded. Make it
  an `AtomicU64`.

## Verification

- **Miri.** Run the unit tests of `shared_slice` and the graph's iterators under Miri: needs
  nightly, a Linux target and a `cfg(miri)` stub for `available_memory` (Miri can't read
  `/proc/meminfo`), and tests that don't map files (Miri doesn't support `mmap`).
- **Fuzzing.** Fuzz the parsers (MatrixMarket, GGCAT, nodes/edges) with `cargo fuzz`: they need
  entry points taking bytes rather than a file path. Then fuzz `GraphMemoryMap::validate` against
  random corruptions of a cache entry.

## Tooling

- **`xtask` builds on Unix only** (`std::os::unix` for file permissions): gate those calls with
  `cfg(unix)` to build it on Windows.

## Features

- **Arrow / Polars input.** Build graphs from Arrow arrays (`pyo3-arrow` in the Python bindings,
  with `default-features = false` for abi3): an `ArcSource` refactor of the MatrixMarket parser,
  and `from_edges` for two columns of node ids.
