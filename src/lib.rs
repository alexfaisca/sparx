// every `unsafe` block and impl says why it's sound (`// SAFETY: ...`): CI runs clippy with it
// denied
#![warn(clippy::undocumented_unsafe_blocks)]

// without an input format, graphs can't be loaded at all
#[cfg(not(any(feature = "mtx", feature = "ggcat", feature = "nodes_edges")))]
compile_error!(
    "sparx needs at least one input format feature: `mtx`, `ggcat` or `nodes_edges` (all are on by default)"
);

pub mod shared_slice;

// the README's Rust examples, compiled as doctests (`rust no_run`: not run, as they read datasets)
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(test)]
mod cross_ix_sweep_test;

#[cfg(test)]
mod directed_algorithms_test;

#[cfg(test)]
mod thread_determinism_test;

pub mod assortativity;
pub mod centralities;
pub mod communities;
pub mod components;
#[cfg(any(feature = "gpu", feature = "nvidia"))]
pub mod gpu;
pub mod graph;
pub mod k_core;
pub mod k_truss;
pub mod trails;
pub mod utils;
