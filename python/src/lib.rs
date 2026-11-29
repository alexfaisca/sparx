//! Python bindings of `sparx`: an undirected `Graph` and a directed `DiGraph` class, whose
//! methods run the library's algorithms and return their results as `numpy` arrays.
//!
//! Both classes wrap an [`Inner`], generic over the graph's [`Directedness`], and share their
//! common methods through [`graph_class!`], which emits one `#[pymethods]` block per class with
//! the shared methods and the class's own ones.
//!
//! Every algorithm caches its results in files next to the graph's; the bindings copy them out and
//! drop those files right away, so that the cache only ever holds the graph itself (and graphs
//! derived from it: a directed graph's transpose and underlying undirected graph), dropped too
//! when the graph is closed, unless it was built with `keep_cache=True`.

use std::collections::HashSet;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use numpy::{AllowTypeChange, Element, IntoPyArray, PyArrayLike1};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sparx::assortativity::{
    Correlation, DegreeType, attribute_assortativity, degree_assortativity,
    directed_degree_assortativity, numeric_assortativity,
};
use sparx::centralities::betweenness::{Betweenness, BetweennessEngine, BetweennessOptions};
use sparx::centralities::exact::{
    ExactClosenessCentrality, ExactHarmonicCentrality, ExactLinCentrality,
};
use sparx::centralities::hyper_ball::*;
use sparx::centralities::hyper_log_log::Precision;
use sparx::centralities::pagerank::{PageRank, PageRankEngine};
use sparx::communities::Refinement;
use sparx::communities::approx_dirichlet_hkpr::ApproxDirHKPR;
use sparx::communities::directed_louvain::DirectedLouvain;
use sparx::communities::directed_louvain::directed_modularity;
use sparx::communities::gve_louvain::AlgoGVELouvain;
use sparx::communities::hk_relax::HKRelax;
use sparx::communities::label_propagation::{
    LabelPropagation, LpaDirection, LpaEngine, LpaOptions,
};
use sparx::communities::spectral::{
    EmbeddingOptions, KMeans, SpectralClustering, SpectralEmbedding, SpectralEngine,
    SpectralMatrix, SpectralOptions,
};
use sparx::components::{
    biconnected::Biconnectivity, strong::StronglyConnectedComponents, weak::ConnectedComponents,
};
use sparx::graph::{
    CacheFile, Directed, Directedness, E, GraphMemoryMap, IndexType, Undirected, UndirectedMode,
    WeightMerge, WeightParsing, Weighted,
};
use sparx::k_core::{
    batagelj_zaversnik::AlgoBatageljZaversnik,
    count::CoreCount,
    directed::{CoreDegree, DirectedKCores},
    liu_et_al::AlgoLiuEtAl,
};
use sparx::k_truss::clustering_coefficient::{
    ClusteringCoefficient, DirectedClusteringCoefficient,
};
use sparx::k_truss::count::TriangleCount;
use sparx::k_truss::directed::{DirectedTriangleType, DirectedTriangles};
use sparx::k_truss::{burkhardt_et_al::AlgoBurkhardtEtAl, pkt::AlgoPKT, triangles::Triangles};
use sparx::shared_slice::MemoryPolicy;
use sparx::trails::astar::{
    AStarOptions, Heuristic, Landmarks, NoHeuristic, Reversible, ShortestPath, astar_many_with,
};
use sparx::trails::bfs::BFSDists;
use sparx::trails::dijkstra::{DijkstraDists, ShortestPathEngine};

type G<Ix, Dir, L = ()> = GraphMemoryMap<(), L, Ix, Dir>;
/// Weighted graphs' edge labels: `f64` weights.
type W = Weighted<f64>;
/// Weighted graphs' edge labels, narrow: `f32` weights (half the memory).
type W32 = Weighted<f32>;

/// The weights a graph's edges carry.
#[derive(Clone, Copy, PartialEq)]
enum Weights {
    None,
    F64,
    F32,
}

fn weights_of(weighted: bool, weight_type: &str) -> PyResult<Weights> {
    match (weighted, weight_type) {
        (false, _) => Ok(Weights::None),
        (true, "f64") => Ok(Weights::F64),
        (true, "f32") => Ok(Weights::F32),
        (true, _) => Err(PyValueError::new_err(format!(
            "unknown weight type {weight_type:?}: expected 'f64' or 'f32'"
        ))),
    }
}
type Res<T> = Result<T, Box<dyn Error>>;

/// A result, built into Python objects once the GIL is held again.
type Out = Box<dyn for<'py> FnOnce(Python<'py>) -> PyResult<Bound<'py, PyAny>> + Send>;

fn array<T: Element + Send + 'static>(v: Vec<T>) -> Out {
    Box::new(move |py| Ok(v.into_pyarray(py).into_any()))
}

/// A dictionary of results (arrays or numbers).
fn dict(entries: Vec<(&'static str, Out)>) -> Out {
    Box::new(move |py| {
        let d = PyDict::new(py);
        for (k, v) in entries {
            d.set_item(k, v(py)?)?;
        }
        Ok(d.into_any())
    })
}

fn pair(a: Out, b: Out) -> Out {
    Box::new(move |py| Ok((a(py)?, b(py)?).into_pyobject(py)?.into_any()))
}

/// A list of arrays.
fn arrays(vs: Vec<Vec<i64>>) -> Out {
    Box::new(move |py| {
        let items: Vec<_> = vs.into_iter().map(|v| v.into_pyarray(py)).collect();
        Ok(pyo3::types::PyList::new(py, items)?.into_any())
    })
}

/// A `rows × cols` array of `v` (row-major).
fn matrix_out<T: Element + Send + 'static>(rows: usize, cols: usize, v: Vec<T>) -> Out {
    Box::new(move |py| {
        let a = numpy::ndarray::Array2::from_shape_vec((rows, cols), v)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(a.into_pyarray(py).into_any())
    })
}

/// A `(len, 2)` array of pairs.
fn pairs(v: Vec<[i64; 2]>) -> Out {
    Box::new(move |py| {
        let len = v.len();
        let flat: Vec<i64> = v.into_iter().flatten().collect();
        let a = numpy::ndarray::Array2::from_shape_vec((len, 2), flat)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(a.into_pyarray(py).into_any())
    })
}

fn number<T: for<'py> IntoPyObject<'py> + Send + 'static>(x: T) -> Out {
    Box::new(move |py| x.into_bound_py_any(py))
}

/// Index types the bindings are built for.
trait Ix: IndexType {}
impl Ix for u32 {}
impl Ix for usize {}

/// Node and edge indices are `int64` in Python, whatever the graph's index type, like `numpy`'s
/// own indices.
fn ix_array<I: Ix>(s: &[I]) -> Out {
    array(s.iter().map(|x| x.index() as i64).collect::<Vec<_>>())
}

/// A graph of either index type, unweighted or with `f64` edge weights.
enum AnyG<Dir: Directedness> {
    U32(G<u32, Dir>),
    U64(G<usize, Dir>),
    U32W(G<u32, Dir, W>),
    U64W(G<usize, Dir, W>),
    U32W32(G<u32, Dir, W32>),
    U64W32(G<usize, Dir, W32>),
}

impl<Dir: Directedness> AnyG<Dir> {
    fn index(&self) -> &'static str {
        match self {
            AnyG::U32(_) | AnyG::U32W(_) | AnyG::U32W32(_) => "u32",
            AnyG::U64(_) | AnyG::U64W(_) | AnyG::U64W32(_) => "u64",
        }
    }

    fn weighted(&self) -> bool {
        !matches!(self, AnyG::U32(_) | AnyG::U64(_))
    }

    /// The weights' type, if weighted.
    fn weight_type(&self) -> Option<&'static str> {
        match self {
            AnyG::U32(_) | AnyG::U64(_) => None,
            AnyG::U32W(_) | AnyG::U64W(_) => Some("f64"),
            AnyG::U32W32(_) | AnyG::U64W32(_) => Some("f32"),
        }
    }
}

/// Runs `$body` on the graph, whatever its index type and weights, as `$g: &G<Ix, Dir, L>`.
macro_rules! with_graph {
    ($any:expr, $g:ident => $body:expr) => {
        match $any {
            AnyG::U32($g) => $body,
            AnyG::U64($g) => $body,
            AnyG::U32W($g) => $body,
            AnyG::U64W($g) => $body,
            AnyG::U32W32($g) => $body,
            AnyG::U64W32($g) => $body,
        }
    };
}

#[derive(Clone, Copy)]
enum Width {
    U8,
    U16,
    U32,
    U64,
}

fn width(name: &str) -> PyResult<Width> {
    match name {
        "u8" => Ok(Width::U8),
        "u16" => Ok(Width::U16),
        "u32" => Ok(Width::U32),
        "u64" => Ok(Width::U64),
        _ => Err(PyValueError::new_err(format!(
            "unknown width {name:?}: expected 'u8', 'u16', 'u32' or 'u64'"
        ))),
    }
}

/// Runs `$body` with `$T` the counter type of width `$w`.
macro_rules! with_width {
    ($w:expr, $T:ident => $body:expr) => {
        match $w {
            Width::U8 => {
                type $T = u8;
                $body
            }
            Width::U16 => {
                type $T = u16;
                $body
            }
            Width::U32 => {
                type $T = u32;
                $body
            }
            Width::U64 => {
                type $T = u64;
                $body
            }
        }
    };
}

/// Runs `$body` with `$P` the *HyperLogLog* precision `$p`.
macro_rules! with_precision {
    ($p:expr, $P:ident => $body:expr) => {
        with_precision!(@ $p, $P, $body, 4 Precision4, 5 Precision5, 6 Precision6, 7 Precision7,
            8 Precision8, 9 Precision9, 10 Precision10, 11 Precision11, 12 Precision12,
            13 Precision13, 14 Precision14, 15 Precision15, 16 Precision16)
    };
    (@ $p:expr, $P:ident, $body:expr, $($n:literal $ty:ident),*) => {
        match $p {
            $($n => {
                type $P = $ty;
                Ok($body)
            })*
            p => Err(PyValueError::new_err(format!("precision must be in 4..=16, got {p}"))),
        }
    };
}

/// The arcs a directed graph's traversals and centralities follow: out of nodes, into them, or
/// either way (on the underlying undirected graph).
#[derive(Clone, Copy)]
enum Follow {
    Out,
    In,
    Both,
}

fn follow(name: &str) -> PyResult<Follow> {
    match name {
        "out" => Ok(Follow::Out),
        "in" => Ok(Follow::In),
        "both" => Ok(Follow::Both),
        _ => Err(PyValueError::new_err(format!(
            "unknown direction {name:?}: expected 'out', 'in' or 'both'"
        ))),
    }
}

/// Runs `$body` on the graph whose out-neighbours are `$g`'s neighbours in direction `$d`: `$g`
/// itself, its transpose or its (collapsed: distances don't depend on multiplicity) underlying
/// undirected graph, as `$v` (whose node ids are `$g`'s).
macro_rules! with_view {
    ($g:expr, $d:expr, $v:ident => $body:expr) => {
        match $d {
            Follow::Out => {
                let $v = $g;
                $body
            }
            Follow::In => {
                let $v = $g.transpose()?;
                $body
            }
            Follow::Both => {
                // on weighted graphs, a pair's edge is as long as its lightest arc (unweighted
                // graphs' merges are all the same graph)
                let $v = $g.to_undirected_merging(UndirectedMode::Collapse, WeightMerge::Min)?;
                $body
            }
        }
    };
}

fn weight_parsing_of(name: &str) -> PyResult<WeightParsing> {
    match name {
        "fast" => Ok(WeightParsing::Fast),
        "checked" => Ok(WeightParsing::Checked),
        _ => Err(PyValueError::new_err(format!(
            "unknown weight parsing {name:?}: expected 'fast' or 'checked'"
        ))),
    }
}

fn weight_merge(name: &str) -> PyResult<WeightMerge> {
    match name {
        "sum" => Ok(WeightMerge::Sum),
        "min" => Ok(WeightMerge::Min),
        "max" => Ok(WeightMerge::Max),
        _ => Err(PyValueError::new_err(format!(
            "unknown weight merge {name:?}: expected 'sum', 'min' or 'max'"
        ))),
    }
}

fn undirected_mode(name: &str) -> PyResult<UndirectedMode> {
    match name {
        "collapse" => Ok(UndirectedMode::Collapse),
        "each" => Ok(UndirectedMode::Each),
        "mutual" => Ok(UndirectedMode::Mutual),
        _ => Err(PyValueError::new_err(format!(
            "unknown undirected mode {name:?}: expected 'collapse', 'each' or 'mutual'"
        ))),
    }
}

fn core_degree(name: &str) -> PyResult<CoreDegree> {
    match name {
        "in" => Ok(CoreDegree::In),
        "out" => Ok(CoreDegree::Out),
        "total" => Ok(CoreDegree::Total),
        _ => Err(PyValueError::new_err(format!(
            "unknown core degree {name:?}: expected 'in', 'out' or 'total'"
        ))),
    }
}

fn triangle_type(name: &str) -> PyResult<DirectedTriangleType> {
    let key: String = name
        .chars()
        .filter(|c| *c != '_' && *c != '-')
        .collect::<String>()
        .to_lowercase();
    DirectedTriangleType::ALL
        .into_iter()
        .find(|t| t.name() == key)
        .ok_or_else(|| {
            let names: Vec<_> = DirectedTriangleType::ALL.iter().map(|t| t.name()).collect();
            PyValueError::new_err(format!(
                "unknown triangle type {name:?}: expected one of {}",
                names.join(", ")
            ))
        })
}

/// Whether a k-truss algorithm's name is PKT's (else Burkhardt et al.'s).
fn truss_algorithm(algorithm: &str) -> PyResult<bool> {
    match algorithm {
        "pkt" => Ok(true),
        "burkhardt" => Ok(false),
        _ => Err(PyValueError::new_err(format!(
            "unknown k-truss algorithm {algorithm:?}: expected 'pkt' or 'burkhardt'"
        ))),
    }
}

fn component_kind(kind: &str) -> PyResult<bool> {
    match kind {
        "weak" => Ok(false),
        "strong" => Ok(true),
        _ => Err(PyValueError::new_err(format!(
            "unknown kind of components {kind:?}: expected 'weak' or 'strong'"
        ))),
    }
}

// --- algorithms -------------------------------------------------------------------------------

/// The files in the cache named after `g`'s cache entry (`<kind>[_<seq>]_<hashed id>.<ext>`, in
/// the cache directory or its subdirectories for some kinds): its own, and its algorithms'
/// results and scratch files.
fn files_of<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>) -> Res<HashSet<PathBuf>> {
    let mut files = HashSet::new();
    // a file of each directory algorithm files go to, named after the entry's hashed id
    for kind in [CacheFile::General, CacheFile::ExactCloseness] {
        let file = PathBuf::from(g.build_cache_filename(kind, None)?);
        let (Some(dir), Some(stem)) = (file.parent(), file.file_stem().and_then(|s| s.to_str()))
        else {
            continue;
        };
        let Some((_, hashed)) = stem.rsplit_once('_') else {
            continue;
        };
        let suffix = format!("_{hashed}.");
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        files.extend(entries.flatten().map(|e| e.path()).filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(&suffix))
        }));
    }
    Ok(files)
}

/// Runs an algorithm on `g`, removing the files it created in the cache if it fails (its result
/// and scratch files: algorithms only drop them on success). Files that were there before (the
/// graph's own among them) and other graphs' (derived ones included, named after their own ids)
/// are left alone. Algorithms on one graph run one at a time (see `Inner`), so the new files
/// are this call's.
fn cleaning<I: Ix, L: E, Dir: Directedness>(
    g: &G<I, Dir, L>,
    f: impl FnOnce() -> Res<Out>,
) -> Res<Out> {
    let before = files_of(g)?;
    let result = f();
    if result.is_err()
        && let Ok(after) = files_of(g)
    {
        // but the registry of graphs derived from `g` (views an algorithm built before failing,
        // valid still): without it, they'd outlive `g`
        let registry = |f: &PathBuf| {
            f.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("derived_"))
        };
        for file in after.difference(&before).filter(|f| !registry(f)) {
            let _ = std::fs::remove_file(file);
        }
    }
    result
}

fn triangles<I: Ix, L: E, Tx: TriangleCount + Element>(g: &G<I, Undirected, L>) -> Res<Out> {
    cleaning(g, || {
        let mut t = Triangles::<_, _, _, Tx>::new_tx(g)?;
        let v: Vec<Tx> = (0..g.width()).map(|e| t.triangles(e)).collect();
        t.drop_cache()?;
        Ok(array(v))
    })
}

#[cfg(feature = "gpu")]
fn triangles_gpu<I: Ix, L: E, Tx: TriangleCount + Element>(g: &G<I, Undirected, L>) -> Res<Out> {
    cleaning(g, || {
        use sparx::gpu::{GpuBackend, WgpuBackend};
        let backend = WgpuBackend::new()?;
        let device_graph = backend.upload_graph(g)?;
        let mut t = Triangles::<_, _, _, Tx>::new_gpu_tx(g, &backend, &device_graph)?;
        let v: Vec<Tx> = (0..g.width()).map(|e| t.triangles(e)).collect();
        t.drop_cache()?;
        Ok(array(v))
    })
}

fn directed_triangles<I: Ix, L: E, Tx: TriangleCount + Element>(
    g: &G<I, Directed, L>,
    kind: DirectedTriangleType,
) -> Res<Out> {
    cleaning(g, || {
        let mut t = DirectedTriangles::<_, _, _, Tx>::new_tx(g, kind)?;
        let v: Vec<Tx> = (0..g.width()).map(|e| t.triangles(e)).collect();
        t.drop_cache()?;
        Ok(array(v))
    })
}

fn k_truss<I: Ix, L: E, Tx: TriangleCount + Element>(
    g: &G<I, Undirected, L>,
    pkt: bool,
) -> Res<Out> {
    cleaning(g, || {
        let v = if pkt {
            let mut a = AlgoPKT::<_, _, _, Tx>::new_tx(g, g.thread_num())?;
            let v = a.k_trusses().to_vec();
            a.drop_cache()?;
            v
        } else {
            let mut a = AlgoBurkhardtEtAl::<_, _, _, Tx>::new_tx(g)?;
            let v = a.k_trusses().to_vec();
            a.drop_cache()?;
            v
        };
        Ok(array(v))
    })
}

fn directed_k_truss<I: Ix, L: E, Tx: TriangleCount + Element>(
    g: &G<I, Directed, L>,
    pkt: bool,
    kind: DirectedTriangleType,
) -> Res<Out> {
    cleaning(g, || {
        let v = if pkt {
            let mut a = AlgoPKT::<_, _, _, Tx, _>::new_directed_tx(g, kind, g.thread_num())?;
            let v = a.k_trusses().to_vec();
            a.drop_cache()?;
            v
        } else {
            let mut a = AlgoBurkhardtEtAl::<_, _, _, Tx, _>::new_directed_tx(g, kind)?;
            let v = a.k_trusses().to_vec();
            a.drop_cache()?;
            v
        };
        Ok(array(v))
    })
}

fn k_core<I: Ix, L: E, Cx: CoreCount + Element>(g: &G<I, Undirected, L>, bz: bool) -> Res<Out> {
    cleaning(g, || {
        let v = if bz {
            let mut a = AlgoBatageljZaversnik::<_, _, _, Cx>::new_cx(g)?;
            let v = a.k_cores().to_vec();
            a.drop_cache()?;
            v
        } else {
            let mut a = AlgoLiuEtAl::<_, _, _, Cx>::new_cx(g, g.thread_num())?;
            let v = a.k_cores().to_vec();
            a.drop_cache()?;
            v
        };
        Ok(array(v))
    })
}

fn directed_k_core<I: Ix, L: E, Cx: CoreCount + Element>(
    g: &G<I, Directed, L>,
    degree: CoreDegree,
) -> Res<Out> {
    cleaning(g, || {
        let mut a = DirectedKCores::<_, _, _, Cx>::new_cx(g, degree)?;
        let v = array(a.k_cores().to_vec());
        a.drop_cache()?;
        Ok(v)
    })
}

/// A correlation by name: `"pearson"` or `"spearman"`.
fn correlation(name: &str) -> PyResult<Correlation> {
    match name {
        "pearson" => Ok(Correlation::Pearson),
        "spearman" => Ok(Correlation::Spearman),
        _ => Err(PyValueError::new_err(format!(
            "unknown correlation {name:?}: expected 'pearson' or 'spearman'"
        ))),
    }
}

/// A directed graph's degree by name: `"out"` or `"in"`.
fn degree_type(name: &str) -> PyResult<DegreeType> {
    match name {
        "out" => Ok(DegreeType::Out),
        "in" => Ok(DegreeType::In),
        _ => Err(PyValueError::new_err(format!(
            "unknown degree {name:?}: expected 'out' or 'in'"
        ))),
    }
}

fn degree_assortativity_of<I: Ix, L: E>(g: &G<I, Undirected, L>, c: Correlation) -> Res<Out> {
    cleaning(g, || Ok(number(degree_assortativity(g, c)?)))
}

#[cfg(feature = "gpu")]
fn degree_assortativity_gpu_of<I: Ix, L: E>(g: &G<I, Undirected, L>, c: Correlation) -> Res<Out> {
    cleaning(g, || {
        use sparx::gpu::{GpuBackend, WgpuBackend};
        let backend = WgpuBackend::new()?;
        let device_graph = backend.upload_graph(g)?;
        let r = sparx::assortativity::degree_assortativity_gpu(g, c, &backend, &device_graph)?;
        Ok(number(r))
    })
}

fn directed_degree_assortativity_of<I: Ix, L: E>(
    g: &G<I, Directed, L>,
    x: DegreeType,
    y: DegreeType,
    c: Correlation,
) -> Res<Out> {
    cleaning(g, || Ok(number(directed_degree_assortativity(g, x, y, c)?)))
}

#[cfg(feature = "gpu")]
fn directed_degree_assortativity_gpu_of<I: Ix, L: E>(
    g: &G<I, Directed, L>,
    x: DegreeType,
    y: DegreeType,
    c: Correlation,
) -> Res<Out> {
    cleaning(g, || {
        use sparx::gpu::{GpuBackend, WgpuBackend};
        let backend = WgpuBackend::new()?;
        let device_graph = backend.upload_graph(g)?;
        let r = sparx::assortativity::directed_degree_assortativity_gpu(
            g,
            x,
            y,
            c,
            &backend,
            &device_graph,
        )?;
        Ok(number(r))
    })
}

fn numeric_assortativity_of<I: Ix, L: E, Dir: Directedness>(
    g: &G<I, Dir, L>,
    values: &[f64],
) -> Res<Out> {
    cleaning(g, || Ok(number(numeric_assortativity(g, values)?)))
}

fn attribute_assortativity_of<I: Ix, L: E, Dir: Directedness>(
    g: &G<I, Dir, L>,
    labels: &[usize],
) -> Res<Out> {
    cleaning(g, || Ok(number(attribute_assortativity(g, labels)?)))
}

/// Per node values from Python (any array-like, converted to `float64`).
fn float_values(values: PyArrayLike1<'_, f64, AllowTypeChange>) -> Vec<f64> {
    values.as_array().iter().copied().collect()
}

/// Per node labels from Python (any array-like, converted to `int64`): only which are equal
/// matters, so negative ones are kept as their bits.
fn int_labels(labels: PyArrayLike1<'_, i64, AllowTypeChange>) -> Vec<usize> {
    labels
        .as_array()
        .iter()
        .map(|&l| l as u64 as usize)
        .collect()
}

/// Node ids as `int64`s, `-1` for `Ix::max()` (none).
fn optional_ix_array<I: Ix>(s: &[I]) -> Out {
    let none = <I as IndexType>::max();
    array(
        s.iter()
            .map(|&x| if x == none { -1 } else { x.index() as i64 })
            .collect::<Vec<_>>(),
    )
}

fn biconnectivity<I: Ix, L: E>(g: &G<I, Undirected, L>) -> Res<Out> {
    cleaning(g, || {
        let mut b = Biconnectivity::new(g)?;
        let bridges = b
            .bridges()
            .iter()
            .map(|e| [e[0].index() as i64, e[1].index() as i64])
            .collect();
        let r = dict(vec![
            ("components", optional_ix_array(b.components())),
            ("heads", ix_array(b.heads())),
            (
                "articulation_points",
                array(
                    b.articulation_points()
                        .into_iter()
                        .map(|u| u as i64)
                        .collect::<Vec<_>>(),
                ),
            ),
            ("bridges", pairs(bridges)),
            ("two_edge_components", ix_array(b.two_edge_components())),
            ("two_edge_count", number(b.two_edge_count())),
        ]);
        b.drop_cache()?;
        Ok(r)
    })
}

/// Each biconnected component's nodes, sorted: those listed in it, and its head.
fn biconnected_components<I: Ix, L: E>(g: &G<I, Undirected, L>) -> Res<Out> {
    cleaning(g, || {
        let mut b = Biconnectivity::new(g)?;
        let mut sets: Vec<Vec<i64>> = b.heads().iter().map(|h| vec![h.index() as i64]).collect();
        let none = <I as IndexType>::max();
        for (u, &c) in b.components().iter().enumerate() {
            if c != none {
                sets[c.index()].push(u as i64);
            }
        }
        for set in &mut sets {
            set.sort_unstable();
        }
        b.drop_cache()?;
        Ok(arrays(sets))
    })
}

fn components<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>, strong: bool) -> Res<Out> {
    cleaning(g, || {
        let (components, count, sizes) = if strong {
            let mut c = StronglyConnectedComponents::new(g)?;
            let r = (
                ix_array(c.components()),
                c.count(),
                array(c.sizes().iter().map(|&s| s as i64).collect::<Vec<_>>()),
            );
            c.drop_cache()?;
            r
        } else {
            let mut c = ConnectedComponents::new(g)?;
            let r = (
                ix_array(c.components()),
                c.count(),
                array(c.sizes().iter().map(|&s| s as i64).collect::<Vec<_>>()),
            );
            c.drop_cache()?;
            r
        };
        Ok(dict(vec![
            ("components", components),
            ("count", number(count)),
            ("sizes", sizes),
        ]))
    })
}

fn clustering<I: Ix, L: E>(g: &G<I, Undirected, L>) -> Res<Out> {
    cleaning(g, || {
        let mut c = ClusteringCoefficient::new(g)?;
        let local: Vec<f64> = (0..g.size())
            .map(|u| c.get_node_clusteringcoefficient(u))
            .collect();
        let (average, transitivity) = (
            c.get_average_clustering_coefficient(),
            c.get_graph_transitivity(),
        );
        c.drop_cache()?;
        Ok(dict(vec![
            ("local", array(local)),
            ("average", number(average)),
            ("transitivity", number(transitivity)),
        ]))
    })
}

fn directed_clustering<I: Ix, L: E>(g: &G<I, Directed, L>) -> Res<Out> {
    cleaning(g, || {
        let mut c = DirectedClusteringCoefficient::new(g)?;
        let local = c.local_clustering_coefficients().to_vec();
        let average = c.get_average_clustering_coefficient();
        c.drop_cache()?;
        Ok(dict(vec![
            ("local", array(local)),
            ("average", number(average)),
        ]))
    })
}

/// A partition's modularity: Newman's on a `Graph`, Leicht and Newman's on a `DiGraph`.
fn modularity_of<I: Ix, L: E, Dir: Symmetric>(
    g: &G<I, Dir, L>,
    labels: &[I],
    count: usize,
) -> Res<f64> {
    if Dir::DIRECTED {
        directed_modularity(g, labels)
    } else {
        Dir::symmetric(g)?.modularity(labels, count)
    }
}

/// What spectral methods run on: a `Graph` itself, a `DiGraph`'s symmetrization (`A + A^T`,
/// its underlying undirected multigraph, built once and cached with it).
trait Symmetric: Reversible {
    fn symmetric<I: Ix, L: E>(g: &G<I, Self, L>) -> Res<&G<I, Undirected, L>>;
}

impl Symmetric for Undirected {
    fn symmetric<I: Ix, L: E>(g: &G<I, Self, L>) -> Res<&G<I, Undirected, L>> {
        Ok(g)
    }
}

impl Symmetric for Directed {
    fn symmetric<I: Ix, L: E>(g: &G<I, Self, L>) -> Res<&G<I, Undirected, L>> {
        g.to_undirected_with(UndirectedMode::Each)
    }
}

/// The spectral embedding, with `W` blocks: `{"eigenvalues", "vectors" (n × count, as `W`s),
/// "residuals", "iterations", "converged"}`.
fn spectral_embedding<I: Ix, L: E, Dir: Symmetric, W: sparx::graph::Weight + Element>(
    g: &G<I, Dir, L>,
    options: EmbeddingOptions,
) -> Res<Out> {
    let u = Dir::symmetric(g)?;
    cleaning(u, || {
        let mut e = SpectralEmbedding::<_, _, _, W>::new(u, options)?;
        let (n, count) = (u.size(), e.count());
        let vectors = e.vectors().to_vec();
        let entries = vec![
            ("eigenvalues", array(e.eigenvalues().to_vec())),
            ("vectors", matrix_out(n, count, vectors)),
            ("residuals", array(e.residuals().to_vec())),
            ("iterations", number(e.iterations())),
            ("converged", number(e.converged())),
        ];
        e.drop_cache()?;
        Ok(dict(entries))
    })
}

/// Spectral clusters, with `W` blocks.
fn spectral<I: Ix, L: E, Dir: Symmetric, W: sparx::graph::Weight>(
    g: &G<I, Dir, L>,
    options: SpectralOptions,
) -> Res<Out> {
    let g = Dir::symmetric(g)?;
    cleaning(g, || {
        let mut s = SpectralClustering::<_, _, _, W>::new(g, options)?;
        let communities = ix_array(s.communities());
        let mut entries = vec![
            ("communities", communities),
            ("count", number(s.community_count())),
            ("modularity", number(s.partition_modularity())),
            ("lambda_k", number(s.lambda_k())),
        ];
        if let Some((estimate, error)) = s.k_estimate() {
            entries.push(("k_estimate", number(estimate)));
            entries.push(("k_error", number(error)));
        }
        if let Some((values, converged)) = s.eigenvalues() {
            entries.push(("eigenvalues", array(values.to_vec())));
            entries.push(("converged", number(converged)));
        }
        s.drop_cache()?;
        Ok(dict(entries))
    })
}

fn spectral_matrix(name: &str) -> PyResult<SpectralMatrix> {
    match name {
        "laplacian" => Ok(SpectralMatrix::RegularizedLaplacian),
        "bethe" => Ok(SpectralMatrix::BetheHessian),
        _ => Err(PyValueError::new_err(format!(
            "unknown matrix {name:?}: expected 'laplacian' or 'bethe'"
        ))),
    }
}

fn precision_error(name: &str) -> PyErr {
    PyValueError::new_err(format!(
        "unknown precision {name:?}: expected 'f32' or 'f64'"
    ))
}

/// Betweenness centralities, as `options` say.
fn betweenness<I: Ix, L: E, Dir: Reversible>(
    g: &G<I, Dir, L>,
    options: BetweennessOptions,
) -> Res<Out> {
    cleaning(g, || {
        let mut b = Betweenness::with_options(g, options)?;
        let mut entries = vec![
            ("betweenness", array(b.centralities().to_vec())),
            ("exact", number(b.is_exact())),
            ("samples", number(b.samples())),
            ("sample_cap", number(b.sample_cap())),
        ];
        if options.top_k.is_some() {
            let top: Vec<i64> = b.top().iter().map(|&u| u as i64).collect();
            entries.push(("top", array(top)));
        }
        b.drop_cache()?;
        Ok(dict(entries))
    })
}

/// `label_propagation`'s `exploration`: a number of passes, or a mode (`"auto"`).
#[derive(FromPyObject)]
enum Exploration {
    Passes(usize),
    Mode(String),
}

fn label_propagation<I: Ix, L: E, Dir: Reversible>(
    g: &G<I, Dir, L>,
    options: LpaOptions,
) -> Res<Out> {
    cleaning(g, || {
        let mut l = LabelPropagation::with_options(g, options)?;
        let communities = ix_array(l.communities());
        let moves: Vec<i64> = l.moves().iter().map(|&m| m as i64).collect();
        let entries = vec![
            ("communities", communities),
            ("count", number(l.community_count())),
            ("modularity", number(l.partition_modularity())),
            ("moves", array(moves)),
            ("colors", number(l.colors())),
        ];
        l.drop_cache()?;
        Ok(dict(entries))
    })
}

/// A local community as a dictionary: its nodes (by descending diffusion), their diffusion
/// values, and its size, volume (weighted), width (arcs) and conductance.
fn community_out(c: sparx::graph::Community<usize>) -> Out {
    let (nodes, heat): (Vec<i64>, Vec<f64>) = c.nodes.iter().map(|&(u, h)| (u as i64, h)).unzip();
    dict(vec![
        ("nodes", array(nodes)),
        ("heat", array(heat)),
        ("size", number(c.size)),
        ("volume", number(c.volume)),
        ("width", number(c.width)),
        ("conductance", number(c.conductance)),
    ])
}

/// Community labels as `Ix`s, checked against `n` nodes; and their count (the largest + 1).
fn labels_as<I: Ix>(labels: &[usize], n: usize) -> PyResult<(Vec<I>, usize)> {
    if labels.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} labels for {n} nodes",
            labels.len()
        )));
    }
    if let Some(&l) = labels.iter().find(|&&l| l >= n) {
        return Err(PyValueError::new_err(format!(
            "label {l} out of range: labels must be below the node count, {n}"
        )));
    }
    let count = labels.iter().max().map_or(0, |&l| l + 1);
    Ok((labels.iter().map(|&l| I::new(l)).collect(), count))
}

fn louvain<I: Ix, L: E>(g: &G<I, Undirected, L>, refinement: Refinement) -> Res<Out> {
    cleaning(g, || {
        let mut l =
            AlgoGVELouvain::<_, _, _, f64>::new_with_refinement(g, g.thread_num(), refinement)?;
        let communities = ix_array(l.communities());
        let (count, modularity) = (l.community_count(), l.partition_modularity());
        l.drop_cache()?;
        Ok(dict(vec![
            ("communities", communities),
            ("count", number(count)),
            ("modularity", number(modularity)),
        ]))
    })
}

fn directed_louvain<I: Ix, L: E>(g: &G<I, Directed, L>, refinement: Refinement) -> Res<Out> {
    cleaning(g, || {
        let mut l = DirectedLouvain::new_with_refinement(g, 256, 0.0, refinement)?;
        let communities = ix_array(l.communities());
        let (count, modularity) = (l.community_count(), l.partition_modularity());
        l.drop_cache()?;
        Ok(dict(vec![
            ("communities", communities),
            ("count", number(count)),
            ("modularity", number(modularity)),
        ]))
    })
}

fn hyperball_results<I: Ix, L: E, P: Precision, Dir: Directedness>(
    mut hb: HyperBallInner<'_, (), L, I, P, f64, Dir>,
    normalized: bool,
) -> Res<Out> {
    let distances = hb.geodesic_distances().to_vec();
    let harmonic_distances = hb.harmonic_geodesic_distances().to_vec();
    let closeness = hb.compute_closeness_centrality(normalized)?.to_vec();
    let harmonic = hb.compute_harmonic_centrality(normalized)?.to_vec();
    let lin = hb.compute_lins_centrality()?.to_vec();
    hb.drop_cache()?;
    Ok(dict(vec![
        ("distances", array(distances)),
        ("harmonic_distances", array(harmonic_distances)),
        ("closeness", array(closeness)),
        ("harmonic", array(harmonic)),
        ("lin", array(lin)),
    ]))
}

fn hyperball<I: Ix, L: E, P: Precision, Dir: Directedness>(
    g: &G<I, Dir, L>,
    normalized: bool,
    memory: MemoryPolicy,
) -> Res<Out> {
    cleaning(g, || {
        let hb =
            HyperBallInner::<_, _, _, P, f64, _>::new_with_memory(g, None, g.thread_num(), memory)?;
        hyperball_results(hb, normalized)
    })
}

/// `"auto"`, `"ram"` or `"disk"`: where an algorithm keeps its working memory; `None` for the
/// process's (see `set_memory_policy`).
fn memory_policy(name: Option<&str>) -> PyResult<MemoryPolicy> {
    match name {
        None => Ok(sparx::shared_slice::memory_policy()),
        Some(name) => name.parse().map_err(PyValueError::new_err),
    }
}

fn memory_policy_name(policy: MemoryPolicy) -> &'static str {
    match policy {
        MemoryPolicy::Auto => "auto",
        MemoryPolicy::Ram => "ram",
        MemoryPolicy::Disk => "disk",
    }
}

/// Sets where every algorithm keeps its working memory from now on (process wide), in place of
/// the `SPARX_MEMORY` environment variable's: `"ram"` (anonymous memory, never written to the
/// disk), `"disk"` (memory mapped files in the graph's cache: it can then exceed RAM, but is
/// written back to the disk as it changes, at the disk's speed), or `"auto"` (the default: in
/// RAM while it fits half the memory available, shared by every algorithm running, on disk
/// past that). Results kept in the cache are written to it once computed, either way.
#[pyfunction]
fn set_memory_policy(policy: &str) -> PyResult<()> {
    sparx::shared_slice::set_memory_policy(memory_policy(Some(policy))?);
    Ok(())
}

/// Where algorithms keep their working memory (see `set_memory_policy`): `"auto"`, `"ram"` or
/// `"disk"`.
#[pyfunction(name = "memory_policy")]
fn get_memory_policy() -> &'static str {
    memory_policy_name(sparx::shared_slice::memory_policy())
}

#[cfg(feature = "gpu")]
fn hyperball_gpu<I: Ix, L: E, P: Precision, Dir: Directedness>(
    g: &G<I, Dir, L>,
    normalized: bool,
) -> Res<Out> {
    cleaning(g, || {
        use sparx::gpu::{GpuBackend, WgpuBackend};
        let backend = WgpuBackend::new()?;
        let device_graph = backend.upload_graph(g)?;
        let hb = HyperBallInner::<_, _, _, P, f64, _>::new_gpu(g, &backend, &device_graph, None)?;
        hyperball_results(hb, normalized)
    })
}

fn closeness<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>, normalized: bool) -> Res<Out> {
    cleaning(g, || {
        let mut c = ExactClosenessCentrality::<_, _, _, f64, _>::new(g, Some(normalized))?;
        let v = c.centralities().to_vec();
        c.drop_cache()?;
        Ok(array(v))
    })
}

fn pagerank<I: Ix, L: E, Dir: Directedness>(
    g: &G<I, Dir, L>,
    alpha: f64,
    tol: f64,
    max_iter: usize,
    engine: PageRankEngine,
) -> Res<Out> {
    cleaning(g, || {
        let mut p = PageRank::<_, _, _, f64, _>::new_with_engine(g, alpha, tol, max_iter, engine)?;
        let v = p.ranks().to_vec();
        p.drop_cache()?;
        Ok(array(v))
    })
}

/// `pagerank`'s engine of a given name (`"pull"` only for undirected graphs).
fn pagerank_engine(name: &str, directed: bool) -> PyResult<PageRankEngine> {
    match name {
        "auto" => Ok(PageRankEngine::Auto),
        "pull" if directed => Err(PyValueError::new_err(
            "engine 'pull' needs an undirected graph: use 'auto' or 'partition'",
        )),
        "pull" => Ok(PageRankEngine::Pull),
        "partition" => Ok(PageRankEngine::PartitionCentric),
        _ => Err(PyValueError::new_err(format!(
            "unknown PageRank engine {name:?}: expected 'auto', 'pull' or 'partition'"
        ))),
    }
}

/// Checks `pagerank`'s parameters (as the computation would, but raising `ValueError`).
fn pagerank_params(alpha: f64, tol: f64, max_iter: usize) -> PyResult<()> {
    if !(0. ..=1.).contains(&alpha) {
        return Err(PyValueError::new_err(format!(
            "alpha must be in [0, 1], not {alpha}"
        )));
    }
    if tol.is_nan() || tol <= 0. {
        return Err(PyValueError::new_err(format!(
            "tol must be positive, not {tol}"
        )));
    }
    if max_iter == 0 {
        return Err(PyValueError::new_err("max_iter must be at least 1"));
    }
    Ok(())
}

fn harmonic<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>, normalized: bool) -> Res<Out> {
    cleaning(g, || {
        let mut c = ExactHarmonicCentrality::<_, _, _, f64, _>::new(g, Some(normalized))?;
        let v = c.centralities().to_vec();
        c.drop_cache()?;
        Ok(array(v))
    })
}

fn lin<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>) -> Res<Out> {
    cleaning(g, || {
        let mut c = ExactLinCentrality::<_, _, _, f64, _>::new(g)?;
        let v = c.centralities().to_vec();
        c.drop_cache()?;
        Ok(array(v))
    })
}

fn bfs<I: Ix, L: E, Dir: Directedness>(g: &G<I, Dir, L>, source: usize) -> Res<Out> {
    cleaning(g, || {
        let mut b = BFSDists::new(g, source)?;
        // unreachable nodes are left at distance 0, like the source
        let v: Vec<i64> = b
            .get_distances()
            .iter()
            .enumerate()
            .map(|(u, d)| match d.index() {
                0 if u != source => -1,
                d => d as i64,
            })
            .collect();
        b.drop_cache()?;
        Ok(array(v))
    })
}

/// Weighted distances from `source` (`inf` for nodes it doesn't reach), and, if asked for, each
/// node's parent in a shortest path tree (`-1` for the source and nodes it doesn't reach).
fn dijkstra<I: Ix, L: E, Dir: Directedness>(
    g: &G<I, Dir, L>,
    source: usize,
    engine: ShortestPathEngine,
    predecessors: bool,
) -> Res<Out> {
    cleaning(g, || {
        let mut d = DijkstraDists::with_engine(g, source, engine)?;
        let distances = array(d.get_distances().to_vec());
        let out = if predecessors {
            let parents: Vec<i64> = d
                .predecessors()?
                .iter()
                .enumerate()
                .map(|(v, p)| if p.index() == v { -1 } else { p.index() as i64 })
                .collect();
            pair(distances, array(parents))
        } else {
            distances
        };
        d.drop_cache()?;
        Ok(out)
    })
}

fn shortest_path_engine(name: &str, delta: Option<f64>) -> PyResult<ShortestPathEngine> {
    match (name, delta) {
        ("auto", None) => Ok(ShortestPathEngine::Auto),
        ("sequential", None) => Ok(ShortestPathEngine::Sequential),
        ("delta", delta) => {
            if let Some(d) = delta
                && !(d.is_finite() && d > 0.)
            {
                return Err(PyValueError::new_err(format!(
                    "delta must be positive and finite, not {d}"
                )));
            }
            Ok(ShortestPathEngine::DeltaStepping { delta })
        }
        ("auto" | "sequential", Some(_)) => {
            Err(PyValueError::new_err("delta is only for engine='delta'"))
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown engine {name:?}: expected 'auto', 'sequential' or 'delta'"
        ))),
    }
}

/// How a shortest path query is guided.
#[derive(Clone, Copy)]
enum Guide {
    /// Landmarks if kept, else none.
    Auto,
    Landmarks,
    None,
}

fn guide(name: &str) -> PyResult<Guide> {
    match name {
        "auto" => Ok(Guide::Auto),
        "landmarks" => Ok(Guide::Landmarks),
        "none" => Ok(Guide::None),
        _ => Err(PyValueError::new_err(format!(
            "unknown heuristic {name:?}: expected 'auto', 'landmarks' or 'none'"
        ))),
    }
}

/// Whether `g` has landmarks kept in its cache.
fn has_landmarks<I: Ix, L: E, Dir: Reversible>(g: &G<I, Dir, L>) -> Res<bool> {
    let meta = g.build_pers_cache_filename(CacheFile::Landmarks, Some(8))?;
    Ok(Path::new(&meta).exists())
}

/// Shortest paths for `queries`, A* guided by `guide` (landmarks one-directional, by default;
/// with no landmarks, bidirectional Dijkstra), with or without paths' nodes.
fn shortest_paths<I: Ix, L: E, Dir: Reversible>(
    g: &G<I, Dir, L>,
    queries: &[(usize, usize)],
    guide: Guide,
    bidirectional: Option<bool>,
    paths: bool,
) -> Res<Vec<Option<ShortestPath>>> {
    let landmarks = match guide {
        Guide::None => None,
        Guide::Landmarks => Some(Landmarks::open(g)?),
        Guide::Auto if has_landmarks(g)? => Some(Landmarks::open(g)?),
        Guide::Auto => None,
    };
    let h: &dyn Heuristic = match &landmarks {
        Some(l) => l,
        None => &NoHeuristic,
    };
    let options = AStarOptions {
        bidirectional: bidirectional.unwrap_or(landmarks.is_none()),
        paths,
    };
    astar_many_with(g, queries, h, options)
}

/// Python's `None`.
fn none_out() -> Out {
    Box::new(|py| Ok(py.None().into_bound(py)))
}

/// A list of results.
fn list_out(outs: Vec<Out>) -> Out {
    Box::new(move |py| {
        let items = outs
            .into_iter()
            .map(|o| o(py))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(pyo3::types::PyList::new(py, items)?.into_any())
    })
}

/// A path as a dictionary (`None` if there's none).
fn path_out(path: Option<ShortestPath>, with_nodes: bool) -> Out {
    Box::new(move |py| match path {
        None => Ok(py.None().into_bound(py)),
        Some(p) => {
            let d = PyDict::new(py);
            d.set_item("distance", p.distance)?;
            if with_nodes {
                let nodes: Vec<i64> = p.nodes.iter().map(|&v| v as i64).collect();
                d.set_item("nodes", nodes.into_pyarray(py))?;
            }
            d.set_item("expanded", p.expanded)?;
            Ok(d.into_any())
        }
    })
}

/// `(sources, targets)` as queries, checked against `n` nodes.
fn query_pairs(
    sources: PyArrayLike1<'_, i64, AllowTypeChange>,
    targets: PyArrayLike1<'_, i64, AllowTypeChange>,
    n: usize,
) -> PyResult<Vec<(usize, usize)>> {
    let (s, t) = (sources.as_array(), targets.as_array());
    if s.len() != t.len() {
        return Err(PyValueError::new_err(format!(
            "sources and targets must be as many: {} and {}",
            s.len(),
            t.len()
        )));
    }
    s.iter()
        .zip(t.iter())
        .map(|(&a, &b)| {
            for x in [a, b] {
                if x < 0 || x as u64 >= n as u64 {
                    return Err(PyValueError::new_err(format!(
                        "node {x} out of range: the graph has {n} nodes"
                    )));
                }
            }
            Ok((a as usize, b as usize))
        })
        .collect()
}

// --- graphs -----------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn open_graph<Dir: Directedness>(
    path: &str,
    index: &str,
    threads: Option<u8>,
    id: Option<String>,
    reopen: bool,
    weights: Weights,
    parsing: WeightParsing,
) -> Res<AnyG<Dir>> {
    macro_rules! open {
        ($I:ty, $L:ty) => {
            match reopen {
                true => G::<$I, Dir, $L>::open(path, None, threads)?,
                false => {
                    G::<$I, Dir, $L>::from_file_with_weight_parsing(path, id, threads, parsing)?
                }
            }
        };
    }
    Ok(match (index, weights) {
        ("u32", Weights::None) => AnyG::U32(open!(u32, ())),
        ("u64", Weights::None) => AnyG::U64(open!(usize, ())),
        ("u32", Weights::F64) => AnyG::U32W(open!(u32, W)),
        ("u64", Weights::F64) => AnyG::U64W(open!(usize, W)),
        ("u32", Weights::F32) => AnyG::U32W32(open!(u32, W32)),
        ("u64", Weights::F32) => AnyG::U64W32(open!(usize, W32)),
        _ => return Err(format!("unknown index type {index:?}: expected 'u32' or 'u64'").into()),
    })
}

/// Opens the cache entry of `g`'s graph as a graph of type `D2`, with `g`'s index type and threads.
fn reopen_as<D2: Directedness, Dir: Directedness>(
    g: &AnyG<Dir>,
    cache_file: impl Fn(&AnyG<Dir>) -> Res<String>,
) -> Res<AnyG<D2>> {
    let file = cache_file(g)?;
    let threads = Some(with_graph!(g, g => g.thread_num()).min(u8::MAX as usize) as u8);
    Ok(match g {
        AnyG::U32(_) => AnyG::U32(G::<u32, D2>::open(file, None, threads)?),
        AnyG::U64(_) => AnyG::U64(G::<usize, D2>::open(file, None, threads)?),
        AnyG::U32W(_) => AnyG::U32W(G::<u32, D2, W>::open(file, None, threads)?),
        AnyG::U64W(_) => AnyG::U64W(G::<usize, D2, W>::open(file, None, threads)?),
        AnyG::U32W32(_) => AnyG::U32W32(G::<u32, D2, W32>::open(file, None, threads)?),
        AnyG::U64W32(_) => AnyG::U64W32(G::<usize, D2, W32>::open(file, None, threads)?),
    })
}

/// Removes a graph's cache entry (with every file left in the cache under its id, and the graphs
/// derived from it).
fn drop_graph<I: Ix, L: E, Dir: Directedness>(mut g: G<I, Dir, L>) -> Res<()> {
    g.drop_cache()
}

fn check_index(index: &str) -> PyResult<()> {
    match index {
        "u32" | "u64" => Ok(()),
        _ => Err(PyValueError::new_err(format!(
            "unknown index type {index:?}: expected 'u32' or 'u64'"
        ))),
    }
}

fn default_threads() -> u8 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(u8::MAX as usize) as u8)
        .unwrap_or(1)
}

/// Names a temporary cache entry uniquely, so that graphs built from the same file never share
/// (and drop) each other's.
fn unique_id(path: &str) -> String {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let stem = Path::new(path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!(
        "{stem}_py{}_{}_{nanos}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

/// A graph another one was converted from (by `to_directed` or `to_undirected`), whose cache
/// entry the converted one maps, without owning it.
trait Parent: Send + Sync {
    /// Runs `f` while holding the parent's lock (so that it isn't closed, nor runs an algorithm
    /// writing the same cache files, meanwhile), if it's still open.
    fn while_open(&self, f: &mut dyn FnMut()) -> bool;
}

impl<Dir: Directedness> Parent for Mutex<Option<AnyG<Dir>>> {
    fn while_open(&self, f: &mut dyn FnMut()) -> bool {
        let guard = self.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            return false;
        }
        f();
        true
    }
}

/// Runs `f` holding the locks of every one of `ancestors` (parent first: a graph is always
/// locked before the ones it was converted from, so locks are always taken in the same order),
/// if they're all open.
fn while_open(ancestors: &[Arc<dyn Parent>], f: &mut dyn FnMut()) -> bool {
    match ancestors.split_first() {
        None => {
            f();
            true
        }
        Some((parent, rest)) => {
            let mut open = false;
            parent.while_open(&mut || open = while_open(rest, &mut *f)) && open
        }
    }
}

/// What both graph classes hold: the graph (`None` once closed), and whether to keep its cache
/// entry when closing.
struct Inner<Dir: Directedness> {
    graph: Arc<Mutex<Option<AnyG<Dir>>>>,
    keep_cache: bool,
    /// The graphs this one was converted from, nearest first: it maps their cache entry, which
    /// they own, so it's only usable while they're open.
    ancestors: Vec<Arc<dyn Parent>>,
}

impl<Dir: Directedness> Inner<Dir> {
    fn new(g: AnyG<Dir>, keep_cache: bool) -> Self {
        Self {
            graph: Arc::new(Mutex::new(Some(g))),
            keep_cache,
            ancestors: Vec::new(),
        }
    }

    /// Builds or reopens a graph with the GIL released.
    #[allow(clippy::too_many_arguments)]
    fn load(
        py: Python<'_>,
        path: &Path,
        index: &str,
        threads: Option<u8>,
        keep_cache: bool,
        id: Option<String>,
        reopen: bool,
        weights: Weights,
        parsing: WeightParsing,
    ) -> PyResult<Self> {
        check_index(index)?;
        let path = path.to_string_lossy().into_owned();
        let id = match reopen {
            true => None,
            false => id.or_else(|| (!keep_cache).then(|| unique_id(&path))),
        };
        let threads = Some(threads.unwrap_or_else(default_threads));
        let g = py
            .detach(|| {
                open_graph::<Dir>(&path, index, threads, id, reopen, weights, parsing)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self::new(g, keep_cache || reopen))
    }

    /// Runs `f` on the graph, if it and the graphs it was converted from are open.
    fn access<T>(&self, f: impl FnOnce(&AnyG<Dir>) -> Res<T>) -> Result<T, String> {
        let guard = self.graph.lock().unwrap_or_else(|e| e.into_inner());
        let g = guard.as_ref().ok_or("the graph is closed")?;
        let mut f = Some(f);
        let mut out = None;
        if !while_open(&self.ancestors, &mut || {
            out = f.take().map(|f| f(g));
        }) {
            return Err("the graph this one was converted from is closed".to_owned());
        }
        match out {
            Some(r) => r.map_err(|e| e.to_string()),
            None => Err("the graph this one was converted from is closed".to_owned()),
        }
    }

    /// Runs `f` on the graph with the GIL released, then builds its result into Python objects.
    fn run<'py>(
        &self,
        py: Python<'py>,
        f: impl FnOnce(&AnyG<Dir>) -> Res<Out> + Send,
    ) -> PyResult<Bound<'py, PyAny>> {
        let out = py.detach(|| self.access(f));
        out.map_err(PyRuntimeError::new_err)?(py)
    }

    /// Runs `f` on the graph, holding the GIL: for what's instant.
    fn with<T>(&self, f: impl FnOnce(&AnyG<Dir>) -> Res<T>) -> PyResult<T> {
        self.access(f).map_err(PyRuntimeError::new_err)
    }

    /// Runs `f` on the graph with the GIL released: for what may take a while (reading files,
    /// building a derived graph, scanning the arcs).
    fn with_detached<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&AnyG<Dir>) -> Res<T> + Send,
    ) -> PyResult<T> {
        py.detach(|| self.access(f))
            .map_err(PyRuntimeError::new_err)
    }

    fn check_node(&self, u: usize) -> PyResult<()> {
        let n = self.with(|g| Ok(with_graph!(g, g => g.size())))?;
        if u >= n {
            return Err(PyValueError::new_err(format!(
                "node {u} out of range: the graph has {n} nodes"
            )));
        }
        Ok(())
    }

    /// A graph of type `D2` mapping the cache entry `cache_file` gives, owned by this graph: it
    /// never drops it, and is only usable while this graph is open.
    fn convert<D2: Directedness>(
        &self,
        py: Python<'_>,
        cache_file: impl Fn(&AnyG<Dir>) -> Res<String> + Send,
    ) -> PyResult<Inner<D2>> {
        let g = py
            .detach(|| self.access(|g| reopen_as::<D2, Dir>(g, cache_file)))
            .map_err(PyRuntimeError::new_err)?;
        let mut ancestors: Vec<Arc<dyn Parent>> = vec![self.graph.clone()];
        ancestors.extend(self.ancestors.iter().cloned());
        Ok(Inner {
            graph: Arc::new(Mutex::new(Some(g))),
            keep_cache: true,
            ancestors,
        })
    }

    fn close(&self) -> Res<()> {
        let taken = self.graph.lock().unwrap_or_else(|e| e.into_inner()).take();
        match taken {
            Some(g) if !self.keep_cache => with_graph!(g, g => drop_graph(g)),
            _ => Ok(()),
        }
    }
}

impl<Dir: Directedness> Drop for Inner<Dir> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(not(feature = "gpu"))]
fn no_gpu() -> PyErr {
    PyValueError::new_err("sparx was built without GPU support (the `gpu` feature)")
}

/// Emits a graph class's `#[pymethods]`: the methods both classes share, followed by the class's
/// own (`$own`), in a single block (pyo3 allows one per class without its `multiple-pymethods`
/// feature).
macro_rules! graph_class {
    ($Class:ident, $name:literal, { $($own:tt)* }) => {
        #[pymethods]
        impl $Class {
            /// Builds a graph from a dataset (`.mtx`, `.lz4` ggcat graph, or nodes/edges files).
            ///
            /// `index` is the width of node and edge indices (`"u32"` halves memory traffic for
            /// graphs with under 4 billion nodes and edges). `threads` is how many threads its
            /// algorithms run on, at most 255 (1 by default). The graph's cache is dropped when it
            /// is closed (or garbage collected), unless `keep_cache` is true: then
            /// `open(graph.cache_file)` reopens it later without parsing the dataset again.
            ///
            /// With `weighted=True`, edges carry `weight_type` (`"f64"`, or `"f32"` for half the
            /// memory) weights, read from a MatrixMarket file's
            /// values (`pattern` files' edges weigh one; other formats carry no weights, and
            /// fail), which every weight-aware algorithm then uses. `weight_parsing` is `"fast"`
            /// (no per-value validation: malformed values give unspecified weights) or
            /// `"checked"` (malformed, out of range or non-finite values fail).
            #[new]
            #[pyo3(signature = (path, *, index = "u64", threads = None, keep_cache = false, id = None, weighted = false, weight_parsing = "fast", weight_type = "f64"))]
            #[allow(clippy::too_many_arguments)]
            fn new(
                py: Python<'_>,
                path: std::path::PathBuf,
                index: &str,
                threads: Option<u8>,
                keep_cache: bool,
                id: Option<String>,
                weighted: bool,
                weight_parsing: &str,
                weight_type: &str,
            ) -> PyResult<Self> {
                let parsing = weight_parsing_of(weight_parsing)?;
                let weights = weights_of(weighted, weight_type)?;
                let inner = Inner::load(
                    py, &path, index, threads, keep_cache, id, false, weights, parsing,
                )?;
                Ok(Self { inner })
            }

            /// Reopens a graph kept in the cache (see `keep_cache`), from its `cache_file`. The
            /// reopened graph keeps its cache too.
            /// A weighted graph reopens with `weighted=True` and its `weight_type` (and an
            /// unweighted one without).
            #[staticmethod]
            #[pyo3(signature = (cache_file, *, index = "u64", threads = None, weighted = false, weight_type = "f64"))]
            fn open(
                py: Python<'_>,
                cache_file: std::path::PathBuf,
                index: &str,
                threads: Option<u8>,
                weighted: bool,
                weight_type: &str,
            ) -> PyResult<Self> {
                let weights = weights_of(weighted, weight_type)?;
                let inner = Inner::load(
                    py, &cache_file, index, threads, true, None, true, weights,
                    WeightParsing::Fast,
                )?;
                Ok(Self { inner })
            }

            /// Closes the graph, dropping its cache unless it was built with `keep_cache=True`
            /// (or opened from the cache, or converted from another graph).
            fn close(&self) -> PyResult<()> {
                self.inner
                    .close()
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
            }

            fn __enter__(slf: Py<Self>) -> Py<Self> {
                slf
            }

            fn __exit__(
                &self,
                _ty: Option<Bound<'_, PyAny>>,
                _value: Option<Bound<'_, PyAny>>,
                _traceback: Option<Bound<'_, PyAny>>,
            ) -> PyResult<bool> {
                self.close()?;
                Ok(false)
            }

            /// Number of nodes.
            #[getter]
            fn num_nodes(&self) -> PyResult<usize> {
                self.inner.with(|g| Ok(with_graph!(g, g => g.size())))
            }

            /// Number of arcs: an undirected edge is stored as an arc each way (a self-loop once).
            #[getter]
            fn num_edges(&self) -> PyResult<usize> {
                self.inner.with(|g| Ok(with_graph!(g, g => g.width())))
            }

            fn __len__(&self) -> PyResult<usize> {
                self.num_nodes()
            }

            /// Width of node and edge indices, `"u32"` or `"u64"`.
            #[getter]
            fn index(&self) -> PyResult<&'static str> {
                self.inner.with(|g| Ok(g.index()))
            }

            /// The weights' type, `"f64"` or `"f32"`, or `None` if edges carry none.
            #[getter]
            fn weight_type(&self) -> PyResult<Option<&'static str>> {
                self.inner.with(|g| Ok(g.weight_type()))
            }

            /// Whether edges carry weights (see the constructor's `weighted`).
            #[getter]
            fn is_weighted(&self) -> PyResult<bool> {
                self.inner.with(|g| Ok(g.weighted()))
            }

            /// Weights of node `u`'s arcs (out-arcs, on a `DiGraph`), in `neighbours(u)`'s order:
            /// ones, for an unweighted graph.
            fn weights<'py>(&self, py: Python<'py>, u: usize) -> PyResult<Bound<'py, PyAny>> {
                self.inner.check_node(u)?;
                self.inner.run(py, |g| {
                    with_graph!(g, g => {
                        let w: Vec<f64> = g
                            .weighted_neighbours(u)?
                            .map(|(_, label)| label.weight::<f64>())
                            .collect();
                        Ok(array(w))
                    })
                })
            }

            /// Every arc's weight, in `csr()` order: ones, for an unweighted graph.
            fn edge_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.inner.run(py, |g| {
                    with_graph!(g, g => {
                        let mut w = Vec::with_capacity(g.width());
                        for u in 0..g.size() {
                            w.extend(g.weighted_neighbours(u)?.map(|(_, l)| l.weight::<f64>()));
                        }
                        Ok(array(w))
                    })
                })
            }

            /// Number of threads algorithms run on.
            #[getter]
            fn threads(&self) -> PyResult<usize> {
                self.inner.with(|g| Ok(with_graph!(g, g => g.thread_num())))
            }

            /// The graph's id in the cache.
            #[getter]
            fn cache_id(&self) -> PyResult<String> {
                self.inner.with(|g| with_graph!(g, g => g.graph_id()))
            }

            /// The graph's cache file, which `open` accepts.
            #[getter]
            fn cache_file(&self) -> PyResult<String> {
                self.inner.with(|g| Ok(with_graph!(g, g => g.cache_filename())))
            }

            /// The graph's metadata, as text.
            fn metadata(&self, py: Python<'_>) -> PyResult<String> {
                self.inner.with_detached(py, |g| with_graph!(g, g => g.metadata().map(|m| m.to_string())))
            }

            fn __repr__(&self) -> String {
                match self.inner.with(|g| Ok(with_graph!(g, g => (g.size(), g.width())))) {
                    Ok((n, m)) => format!(
                        concat!("<sparx.", $name, " |V|={} |E|={} index={}>"),
                        n,
                        m,
                        self.index().unwrap_or("?")
                    ),
                    Err(_) => concat!("<sparx.", $name, " (closed)>").to_owned(),
                }
            }

            /// Whether this is a directed graph class (`DiGraph`): see `is_symmetric` for whether
            /// its arcs are.
            #[getter]
            fn is_directed(&self) -> bool {
                <Self as GraphClass>::Dir::DIRECTED
            }

            /// Whether every arc `u -> v` has a reverse `v -> u`, counting parallel arcs
            /// (always, for a `Graph`). Recorded when the graph is built.
            #[getter]
            fn is_symmetric(&self, py: Python<'_>) -> PyResult<bool> {
                self.inner.with_detached(py, |g| with_graph!(g, g => g.is_symmetric()))
            }

            /// Degree of node `u`: its number of out-arcs, on a `DiGraph`.
            fn degree(&self, u: usize) -> PyResult<usize> {
                self.inner.check_node(u)?;
                self.inner.with(|g| Ok(with_graph!(g, g => g.node_degree(u))))
            }

            /// Neighbours (out-neighbours, on a `DiGraph`) of node `u`, in edge order: edge `e` of
            /// `csr()[1]` is `neighbours(u)[e - offsets[u]]`.
            fn neighbours<'py>(&self, py: Python<'py>, u: usize) -> PyResult<Bound<'py, PyAny>> {
                self.inner.check_node(u)?;
                self.inner.run(py, |g| {
                    with_graph!(g, g => {
                        let v: Vec<i64> = g.neighbours(u)?.map(|v| v as i64).collect();
                        Ok(array(v))
                    })
                })
            }

            /// The graph's compressed sparse rows, `(offsets, targets)`: node `u`'s arcs are
            /// `offsets[u]..offsets[u + 1]` and arc `e` points to `targets[e]`. Per-edge results
            /// are in this order.
            fn csr<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.inner.run(py, |g| {
                    with_graph!(g, g => {
                        let mut offsets = Vec::with_capacity(g.size() + 1);
                        let mut targets = Vec::with_capacity(g.width());
                        offsets.push(0i64);
                        for u in 0..g.size() {
                            targets.extend(g.neighbours(u)?.map(|v| v as i64));
                            offsets.push(targets.len() as i64);
                        }
                        Ok(pair(array(offsets), array(targets)))
                    })
                })
            }

            /// Connected components, `"weak"` (ignoring arc directions) or `"strong"`:
            /// `{"components": per node, "count": ..., "sizes": per component}`, components
            /// numbered by their smallest node. Both are the same on a `Graph`.
            #[pyo3(signature = (*, kind = "weak"))]
            fn components<'py>(&self, py: Python<'py>, kind: &str) -> PyResult<Bound<'py, PyAny>> {
                let strong = component_kind(kind)?;
                self.inner.run(py, |g| with_graph!(g, g => components(g, strong)))
            }

            /// Chooses `k` landmarks (fewer on graphs of fewer nodes, farthest first) and finds
            /// their distances from (on a `DiGraph`, and to) every node, kept in the graph's
            /// cache (`4 * k` bytes per node, twice that on a `DiGraph`; with `keep_cache=True`,
            /// they're there when the graph is reopened), replacing any kept: `shortest_path`'s
            /// heuristic. Returns them, as `int64`s.
            #[pyo3(signature = (k = 8))]
            fn build_landmarks<'py>(&self, py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyAny>> {
                if k == 0 {
                    return Err(PyValueError::new_err("k must be at least 1"));
                }
                self.inner.run(py, |g| with_graph!(g, g => cleaning(g, || {
                    let l = Landmarks::new(g, k)?;
                    Ok(array(l.landmarks().iter().map(|&v| v as i64).collect::<Vec<_>>()))
                })))
            }

            /// The landmarks kept in the graph's cache (see `build_landmarks`), as `int64`s, or
            /// `None`.
            #[getter]
            fn landmarks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.inner.run(py, |g| with_graph!(g, g => {
                    if !has_landmarks(g)? {
                        return Ok(none_out());
                    }
                    let l = Landmarks::open(g)?;
                    Ok(array(l.landmarks().iter().map(|&v| v as i64).collect::<Vec<_>>()))
                }))
            }

            /// Removes the landmarks kept in the graph's cache, if any.
            fn drop_landmarks(&self, py: Python<'_>) -> PyResult<()> {
                self.inner.with_detached(py, |g| with_graph!(g, g => {
                    if has_landmarks(g)? {
                        Landmarks::open(g)?.drop_cache()?;
                    }
                    Ok(())
                }))
            }

            /// A shortest path from `source` to `target` (arcs as long as their weights):
            /// `{"distance", "nodes" (int64s, from source to target; left out with
            /// `paths=False`, which keeps less memory), "expanded" (nodes the search expanded)}`,
            /// or `None` if there's none.
            ///
            /// `heuristic` is `"landmarks"` (the kept ones, see `build_landmarks`), `"none"`, or
            /// `"auto"` (landmarks if kept). `bidirectional` searches from both ends at once:
            /// by default, only without landmarks (it's then bidirectional Dijkstra, far faster
            /// on graphs of short paths; with landmarks, one-directional search expands fewer
            /// nodes).
            #[pyo3(signature = (source, target, *, heuristic = "auto", bidirectional = None, paths = true))]
            fn shortest_path<'py>(
                &self,
                py: Python<'py>,
                source: usize,
                target: usize,
                heuristic: &str,
                bidirectional: Option<bool>,
                paths: bool,
            ) -> PyResult<Bound<'py, PyAny>> {
                let guide = guide(heuristic)?;
                self.inner.check_node(source)?;
                self.inner.check_node(target)?;
                self.inner.run(py, |g| with_graph!(g, g => {
                    let mut found = shortest_paths(g, &[(source, target)], guide, bidirectional, paths)?;
                    Ok(path_out(found.pop().flatten(), paths))
                }))
            }

            /// `shortest_path` from each of `sources` to the matching one of `targets`, in
            /// parallel on the graph's threads: a list of the paths (or `None`s).
            #[pyo3(signature = (sources, targets, *, heuristic = "auto", bidirectional = None, paths = true))]
            #[allow(clippy::too_many_arguments)]
            fn shortest_paths<'py>(
                &self,
                py: Python<'py>,
                sources: PyArrayLike1<'py, i64, AllowTypeChange>,
                targets: PyArrayLike1<'py, i64, AllowTypeChange>,
                heuristic: &str,
                bidirectional: Option<bool>,
                paths: bool,
            ) -> PyResult<Bound<'py, PyAny>> {
                let guide = guide(heuristic)?;
                let n = self.inner.with(|g| Ok(with_graph!(g, g => g.size())))?;
                let queries = query_pairs(sources, targets, n)?;
                self.inner.run(py, |g| with_graph!(g, g => {
                    let found = shortest_paths(g, &queries, guide, bidirectional, paths)?;
                    let outs: Vec<Out> = found.into_iter().map(|p| path_out(p, paths)).collect();
                    Ok(list_out(outs))
                }))
            }

            /// Label propagation communities, semi-synchronous (nodes colored so that no
            /// neighbours share a color, the colors moving in turn, in parallel): the same
            /// whatever the threads. `{"communities" (numbered by their least node, weakly
            /// connected), "count", "modularity" (directed, on a `DiGraph`), "moves" (the nodes
            /// each pass moved), "colors"}`. The first `exploration` passes break ties at random
            /// (a hash), the node's own label included; then it's kept, until a pass moves at
            /// most `tolerance` of the nodes, `max_iterations` passes at most. On a `DiGraph`,
            /// `direction` is the arcs labels follow: `"both"` (directions ignored), `"in"` (a
            /// node takes its in-neighbours' label: labels spread along arcs) or `"out"`. Fast,
            /// and good on clear structure; `leiden` finds higher modularity on graphs without it.
            /// `exploration` is the number of exploring passes, or `"auto"`: up to 20, ending at
            /// the first that moves at most `tolerance` of the nodes (faster where exploring has
            /// stopped paying, for a slightly lower modularity).
            /// `engine` is `"semi-synchronous"` (the default: colors of nodes take turns, the same
            /// communities whatever the threads) or `"asynchronous"` (nodes move in turn, seeing
            /// labels as they are: no coloring and fewer passes, but communities depending on the
            /// threads' timing, as NetworKit's PLP).
            #[pyo3(signature = (*, max_iterations = 40, tolerance = 0.05, exploration = Exploration::Passes(20), direction = "both", engine = "semi-synchronous"))]
            #[allow(clippy::too_many_arguments)]
            fn label_propagation<'py>(
                &self,
                py: Python<'py>,
                max_iterations: usize,
                tolerance: f64,
                exploration: Exploration,
                direction: &str,
                engine: &str,
            ) -> PyResult<Bound<'py, PyAny>> {
                let engine = match engine {
                    "semi-synchronous" => LpaEngine::SemiSynchronous,
                    "asynchronous" => LpaEngine::Asynchronous,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown engine {engine:?}: expected 'semi-synchronous' or 'asynchronous'"
                        )));
                    }
                };
                let (exploration, exploration_ends_early) = match exploration {
                    Exploration::Passes(passes) => (passes, false),
                    Exploration::Mode(mode) if mode == "auto" => (20, true),
                    Exploration::Mode(mode) => {
                        return Err(PyValueError::new_err(format!(
                            "unknown exploration {mode:?}: expected a number of passes or 'auto'"
                        )));
                    }
                };
                let direction = match direction {
                    "both" => LpaDirection::Both,
                    "in" | "out" if !<Self as GraphClass>::Dir::DIRECTED => {
                        return Err(PyValueError::new_err(
                            "direction is a DiGraph's: a Graph's edges have none",
                        ));
                    }
                    "in" => LpaDirection::In,
                    "out" => LpaDirection::Out,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown direction {direction:?}: expected 'both', 'in' or 'out'"
                        )));
                    }
                };
                let options = LpaOptions {
                    max_iterations,
                    tolerance,
                    exploration,
                    exploration_ends_early,
                    direction,
                    engine,
                };
                self.inner
                    .run(py, |g| with_graph!(g, g => label_propagation(g, options)))
            }

            /// Betweenness centrality (networkx's `betweenness_centrality`, `endpoints=False`):
            /// `{"betweenness", "exact", "samples", "sample_cap"}`, and `"top"` with `k`.
            /// `engine="exact"` is Brandes' algorithm, on the graph's threads; `"kadabra"`
            /// estimates it by KADABRA's adaptive sampling, every node within `epsilon` (as a
            /// fraction of ordered pairs; `epsilon * n / (n - 2)` normalized) with probability
            /// `1 - delta`, or, with `k`, until the `k` most central nodes (`"top"`) are told
            /// apart; `"auto"` (the default) is exact when `|V| |E| <= 1e10`. KADABRA's estimates
            /// (seeded by `seed`) are the same whatever the threads; exact values are the same
            /// every run on as many threads, but may differ in their last bits with the number
            /// of threads. Weights must be positive.
            #[pyo3(signature = (*, engine = "auto", epsilon = 0.01, delta = 0.1, k = None, normalized = true, seed = 0x5eed))]
            #[allow(clippy::too_many_arguments)]
            fn betweenness<'py>(
                &self,
                py: Python<'py>,
                engine: &str,
                epsilon: f64,
                delta: f64,
                k: Option<usize>,
                normalized: bool,
                seed: u64,
            ) -> PyResult<Bound<'py, PyAny>> {
                let engine = match engine {
                    "auto" => BetweennessEngine::Auto,
                    "exact" => BetweennessEngine::Exact,
                    "kadabra" => BetweennessEngine::Kadabra,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown engine {engine:?}: expected 'auto', 'exact' or 'kadabra'"
                        )));
                    }
                };
                let options = BetweennessOptions {
                    engine,
                    epsilon,
                    delta,
                    top_k: k,
                    normalized,
                    seed,
                };
                // the crate's own rules, as a ValueError
                options.validate().map_err(PyValueError::new_err)?;
                self.inner
                    .run(py, |g| with_graph!(g, g => betweenness(g, options)))
            }

            /// The modularity of a partition given as each node's community label (integers
            /// below the node count): Newman's, or, on a `DiGraph`, Leicht and Newman's directed
            /// modularity. Weighted graphs' by their weights.
            fn modularity(
                &self,
                py: Python<'_>,
                communities: PyArrayLike1<'_, i64, AllowTypeChange>,
            ) -> PyResult<f64> {
                let labels: Vec<usize> = communities
                    .as_array()
                    .iter()
                    .map(|&l| if l < 0 { usize::MAX } else { l as usize })
                    .collect();
                let n = self.inner.with(|g| Ok(with_graph!(g, g => g.size())))?;
                if labels.contains(&usize::MAX) {
                    return Err(PyValueError::new_err("labels must be non-negative"));
                }
                // checked here, for a ValueError
                labels_as::<usize>(&labels, n)?;
                self.inner.with_detached(py, |g| {
                    with_graph!(g, g => {
                        let (labels, count) = labels_as(&labels, n).map_err(|e| e.to_string())?;
                        modularity_of(g, &labels, count)
                    })
                })
            }

            /// Spectral clusters: `{"communities" (numbered by their least node), "count",
            /// "modularity", "lambda_k" (the `k`-th least eigenvalue, or the filter's cut-off)}`.
            /// A `DiGraph` is clustered by its symmetrization (`A + A^T`: each arc an edge,
            /// weights summed), whose modularity is reported.
            ///
            /// `engine` is `"compressive"` (a low-pass graph filter on random signals, then
            /// k-means: the fastest) or `"exact"` (the eigenvectors themselves, by
            /// Chebyshev-filtered subspace iteration, to `tolerance`, `max_iterations` at most,
            /// `subspace_degree` per iteration; the dict then has `"eigenvalues"` and
            /// `"converged"`). `matrix` is `"laplacian"` (the regularized normalized Laplacian:
            /// any graph; `regularization` is its `τ`, the mean degree by default) or `"bethe"`
            /// (the Bethe Hessian: unweighted graphs; weaker clusters). `k=None` chooses `k`: the
            /// exact engine by the Laplacian's largest eigengap, or the Bethe Hessian's negative
            /// eigenvalues, among `max_k` (at most 512); the compressive one, with `"bethe"`
            /// only, roughly (`"k_estimate"` ± `"k_error"`). `kmeans` clusters the features:
            /// `"lloyd"` (k-means on a `sample`, from `restarts` seeds, every node then joining
            /// its nearest centroid, refined by `refine` Lloyd's iterations) or `"e-means"`
            /// (mini-batch k-means over all nodes, `epochs` passes in `batch`es, its initial
            /// `step` decaying; batch and step by the paper's laws by default: faster when `k`
            /// is large). `precision` is the blocks' (`"f32"` halves their memory). The same
            /// whatever the threads.
            #[pyo3(signature = (k, *, matrix = "laplacian", engine = "compressive", regularization = None, filter_degree = 64, moments = 128, probes = 16, features = None, sample = None, restarts = 4, refine = 3, kmeans = "lloyd", epochs = 3, batch = None, step = None, seed = 0x5eed, max_k = 4096, subspace_degree = 16, tolerance = 1e-5, max_iterations = 500, precision = "f32"))]
            #[allow(clippy::too_many_arguments)]
            fn spectral_clustering<'py>(
                &self,
                py: Python<'py>,
                k: Option<usize>,
                matrix: &str,
                engine: &str,
                regularization: Option<f64>,
                filter_degree: usize,
                moments: usize,
                probes: usize,
                features: Option<usize>,
                sample: Option<usize>,
                restarts: usize,
                refine: usize,
                kmeans: &str,
                epochs: usize,
                batch: Option<usize>,
                step: Option<f64>,
                seed: u64,
                max_k: usize,
                subspace_degree: usize,
                tolerance: f64,
                max_iterations: usize,
                precision: &str,
            ) -> PyResult<Bound<'py, PyAny>> {
                let matrix = spectral_matrix(matrix)?;
                let engine = match engine {
                    "compressive" => SpectralEngine::Compressive,
                    "exact" => SpectralEngine::Exact,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown engine {engine:?}: expected 'compressive' or 'exact'"
                        )));
                    }
                };
                let kmeans = match kmeans {
                    "lloyd" => KMeans::Lloyd,
                    "e-means" => KMeans::EMeans { epochs, batch, step },
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown kmeans {kmeans:?}: expected 'lloyd' or 'e-means'"
                        )));
                    }
                };
                let options = SpectralOptions {
                    k,
                    matrix,
                    max_k,
                    regularization,
                    filter_degree,
                    moments,
                    probes,
                    features,
                    sample,
                    restarts,
                    refine,
                    kmeans,
                    seed,
                    engine,
                    subspace_degree,
                    tolerance,
                    max_iterations,
                };
                match precision {
                    "f32" => self.inner.run(
                        py,
                        |g| with_graph!(g, g => spectral::<_, _, _, f32>(g, options)),
                    ),
                    "f64" => self.inner.run(
                        py,
                        |g| with_graph!(g, g => spectral::<_, _, _, f64>(g, options)),
                    ),
                    _ => Err(precision_error(precision)),
                }
            }

            /// The `count` least eigenpairs of the graph's regularized Laplacian (`matrix=
            /// "laplacian"`) or Bethe Hessian (`"bethe"`), by Chebyshev-filtered subspace
            /// iteration: `{"eigenvalues" (ascending), "vectors" (n × count, each node's
            /// embedding), "residuals", "iterations", "converged"}`. A `DiGraph`'s are its
            /// symmetrization's (`A + A^T`). The same whatever the threads.
            #[pyo3(signature = (count, *, matrix = "laplacian", regularization = None, degree = 16, tolerance = 1e-5, max_iterations = 500, oversampling = None, seed = 0x5eed, precision = "f64"))]
            #[allow(clippy::too_many_arguments)]
            fn spectral_embedding<'py>(
                &self,
                py: Python<'py>,
                count: usize,
                matrix: &str,
                regularization: Option<f64>,
                degree: usize,
                tolerance: f64,
                max_iterations: usize,
                oversampling: Option<usize>,
                seed: u64,
                precision: &str,
            ) -> PyResult<Bound<'py, PyAny>> {
                let options = EmbeddingOptions {
                    count,
                    matrix: spectral_matrix(matrix)?,
                    regularization,
                    degree,
                    tolerance,
                    max_iterations,
                    oversampling,
                    seed,
                };
                match precision {
                    "f32" => self.inner.run(
                        py,
                        |g| with_graph!(g, g => spectral_embedding::<_, _, _, f32>(g, options)),
                    ),
                    "f64" => self.inner.run(
                        py,
                        |g| with_graph!(g, g => spectral_embedding::<_, _, _, f64>(g, options)),
                    ),
                    _ => Err(precision_error(precision)),
                }
            }

            $($own)*
        }
    };
}

/// The directedness of a graph class's graphs.
trait GraphClass {
    type Dir: Directedness;
}

/// An undirected graph, memory-mapped from `sparx`'s cache: every edge `{u, v}` is stored as the
/// arcs `u -> v` and `v -> u`. Loading a directed dataset (one with an arc without a reverse)
/// fails: load it as a `DiGraph`.
///
/// Algorithms run with the GIL released, one at a time per graph (they're parallel themselves).
#[pyclass(module = "sparx", name = "Graph")]
struct UGraph {
    inner: Inner<Undirected>,
}

impl GraphClass for UGraph {
    type Dir = Undirected;
}

/// A directed graph, memory-mapped from `sparx`'s cache. Any dataset loads as one (an undirected
/// one with each edge as an arc each way). Its transpose and underlying undirected graph are
/// built once, when first needed, and cached alongside it.
///
/// Algorithms run with the GIL released, one at a time per graph (they're parallel themselves).
#[pyclass(module = "sparx", name = "DiGraph")]
struct DGraph {
    inner: Inner<Directed>,
}

impl GraphClass for DGraph {
    type Dir = Directed;
}

graph_class!(UGraph, "Graph", {
    /// Number of triangles each edge is in (per arc, in `csr()` order), as `width` integers.
    #[pyo3(signature = (*, width = "u8", gpu = false))]
    fn triangles<'py>(
        &self,
        py: Python<'py>,
        width: &str,
        gpu: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let w = self::width(width)?;
        if gpu {
            return self.triangles_gpu(py, w);
        }
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => triangles::<_, _, T>(g))),
        )
    }

    /// Trussness of each edge (per arc, in `csr()` order), by `"pkt"` or `"burkhardt"`, as
    /// `width` integers.
    #[pyo3(signature = (*, algorithm = "pkt", width = "u8"))]
    fn k_truss<'py>(
        &self,
        py: Python<'py>,
        algorithm: &str,
        width: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (pkt, w) = (truss_algorithm(algorithm)?, self::width(width)?);
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => k_truss::<_, _, T>(g, pkt))),
        )
    }

    /// Coreness of each node, by `"liu"` (Liu et al., parallel, the default) or `"bz"`
    /// (Batagelj–Zaversnik, sequential), as `width`
    /// integers (every node's degree must fit one).
    #[pyo3(signature = (*, algorithm = "liu", width = "u8"))]
    fn k_core<'py>(
        &self,
        py: Python<'py>,
        algorithm: &str,
        width: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let w = self::width(width)?;
        let bz = match algorithm {
            "bz" => true,
            "liu" => false,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown k-core algorithm {algorithm:?}: expected 'bz' or 'liu'"
                )));
            }
        };
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => k_core::<_, _, T>(g, bz))),
        )
    }

    /// Clustering coefficients: `{"local": per node, "average": ..., "transitivity": ...}`.
    fn clustering<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.run(py, |g| with_graph!(g, g => clustering(g)))
    }

    /// GVE-Louvain communities: `{"communities": per node, "count": ..., "modularity": ...}`.
    /// Communities are connected (any Louvain leaves disconnected is split into its parts).
    fn louvain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => louvain(g, Refinement::None)))
    }

    /// GVE-Leiden communities: Louvain's, each pass's communities refined into connected
    /// sub-communities before they're aggregated (typically higher modularity, for some more
    /// time). The same dict as `louvain`.
    fn leiden<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => louvain(g, Refinement::Leiden)))
    }

    /// HyperBall estimates (per node): `distances` and `harmonic_distances` (sums of distances
    /// and of their inverses to reachable nodes), and `closeness`, `harmonic` and `lin`
    /// centralities. `normalized` normalizes closeness and harmonic centralities by each node's
    /// reachable set rather than by `|V|`. `precision` (4 to 16) trades memory (`2^precision`
    /// bytes per node) for accuracy. `memory` is where the working memory (two counters and
    /// three accumulators per node) is kept, `"auto"`, `"ram"` or `"disk"` (see
    /// `set_memory_policy`): by default, where every algorithm's is.
    #[pyo3(signature = (*, precision = 8, normalized = true, gpu = false, memory = None))]
    fn hyperball<'py>(
        &self,
        py: Python<'py>,
        precision: u8,
        normalized: bool,
        gpu: bool,
        memory: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let memory = memory_policy(memory)?;
        if gpu {
            return self.hyperball_gpu(py, precision, normalized);
        }
        with_precision!(precision, P => self.inner.run(py, |g| {
            with_graph!(g, g => hyperball::<_, _, P, _>(g, normalized, memory))
        }))?
    }

    /// Exact closeness centrality of each node.
    #[pyo3(signature = (*, normalized = true))]
    fn closeness<'py>(&self, py: Python<'py>, normalized: bool) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => closeness(g, normalized)))
    }

    /// Exact harmonic centrality of each node.
    #[pyo3(signature = (*, normalized = true))]
    fn harmonic<'py>(&self, py: Python<'py>, normalized: bool) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => harmonic(g, normalized)))
    }

    /// Exact Lin's centrality of each node.
    fn lin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.run(py, |g| with_graph!(g, g => lin(g)))
    }

    /// PageRank of each node, as networkx's `pagerank`: damping factor `alpha`, dangling nodes'
    /// rank spread evenly, iterations until the ranks change by less than `tol` in total (a
    /// `RuntimeError` if that takes more than `max_iter`). networkx multiplies its `tol` by the
    /// number of nodes, which large graphs meet at once: its results are those of
    /// `tol=nx_tol * len(g)`.
    ///
    /// `engine` is how ranks are computed, with the same results, bit for bit: `"pull"` (each
    /// node sums its neighbours' contributions, the fastest while they fit in the cache),
    /// `"partition"` (partition-centric, the fastest once they don't), or `"auto"` (`"pull"` up
    /// to 8 MB of contributions, a million nodes, `"partition"` past it).
    #[pyo3(signature = (*, alpha = 0.85, tol = 1e-6, max_iter = 100, engine = "auto"))]
    fn pagerank<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
        tol: f64,
        max_iter: usize,
        engine: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        pagerank_params(alpha, tol, max_iter)?;
        let engine = pagerank_engine(engine, false)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => pagerank(g, alpha, tol, max_iter, engine)),
        )
    }

    /// Biconnected components, articulation points, bridges and 2-edge-connected components, as
    /// arrays: `{"components": per node, "heads": per component, "articulation_points": ...,
    /// "bridges": (len, 2), "two_edge_components": per node, "two_edge_count": ...}`.
    ///
    /// Every edge is in one biconnected component, made of the nodes listed in it by
    /// `components` (`-1` for isolated nodes, and nodes in components they all head) and its
    /// head (an articulation point, unless the component is the only one it's in). Components
    /// are numbered by their smallest node, bridges are pairs (the smaller first), sorted.
    fn biconnectivity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => biconnectivity(g)))
    }

    /// The nodes of each biconnected component, sorted, as networkx's
    /// `biconnected_components` (a list of arrays: for graphs of millions of components,
    /// `biconnectivity()`'s per node arrays are much smaller), by their smallest node.
    fn biconnected_components<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => biconnected_components(g)))
    }

    /// Degree assortativity: the correlation of the degrees at either end of each edge (each
    /// way), degrees counting self-loops twice. `method` is `"pearson"` (Newman's coefficient,
    /// networkx's `degree_assortativity_coefficient`) or `"spearman"` (the same of the degrees'
    /// ranks: robust on graphs with heavy-tailed degrees, whose Pearson coefficient shrinks as
    /// they grow). Computed exactly, the same whatever the threads; `NaN` where undefined (all
    /// degrees equal, or no edges). With `gpu=True` the sum over edges runs on a GPU.
    #[pyo3(signature = (*, method = "pearson", gpu = false))]
    fn degree_assortativity<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        gpu: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c = correlation(method)?;
        if gpu {
            #[cfg(feature = "gpu")]
            return self.inner.run(
                py,
                |g| with_graph!(g, g => degree_assortativity_gpu_of(g, c)),
            );
            #[cfg(not(feature = "gpu"))]
            return Err(no_gpu());
        }
        self.inner
            .run(py, |g| with_graph!(g, g => degree_assortativity_of(g, c)))
    }

    /// Numeric assortativity: Pearson's correlation of `values[u]` and `values[v]` over every
    /// edge (each way), networkx's `numeric_assortativity_coefficient`. `values` holds a number
    /// per node.
    fn numeric_assortativity<'py>(
        &self,
        py: Python<'py>,
        values: PyArrayLike1<'py, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let values = float_values(values);
        self.inner.run(
            py,
            |g| with_graph!(g, g => numeric_assortativity_of(g, &values)),
        )
    }

    /// Attribute assortativity: Newman's coefficient of `labels` (an integer category per node:
    /// for others, pass `numpy.unique(labels, return_inverse=True)[1]`), networkx's
    /// `attribute_assortativity_coefficient`. Computed exactly.
    fn attribute_assortativity<'py>(
        &self,
        py: Python<'py>,
        labels: PyArrayLike1<'py, i64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let labels = int_labels(labels);
        self.inner.run(
            py,
            |g| with_graph!(g, g => attribute_assortativity_of(g, &labels)),
        )
    }

    /// BFS distance of each node from `source` (`-1` for nodes it doesn't reach).
    #[pyo3(signature = (source))]
    fn bfs<'py>(&self, py: Python<'py>, source: usize) -> PyResult<Bound<'py, PyAny>> {
        self.inner.check_node(source)?;
        self.inner.run(py, |g| with_graph!(g, g => bfs(g, source)))
    }

    /// Shortest-path distance of each node from `source`, edges being as long as their weights
    /// (one, on unweighted graphs), as `float64` (`inf` for nodes it doesn't reach): networkx's
    /// `single_source_dijkstra_path_length`. Weights must be finite and non-negative.
    ///
    /// `engine` is `"sequential"` (Dijkstra's algorithm), `"delta"` (Δ-stepping, on the graph's
    /// threads, with buckets `delta` wide: by default the mean weight) or `"auto"` (Δ-stepping
    /// on large graphs); they find the same distances, bit for bit. With
    /// `predecessors=True`, returns `(distances, predecessors)`: each node's parent in a
    /// shortest path tree (`-1` for the source and nodes it doesn't reach), the same whatever
    /// the engine; it takes a pass more, and memory for them, so they're only found if asked
    /// for.
    #[pyo3(signature = (source, *, engine = "auto", delta = None, predecessors = false))]
    fn dijkstra<'py>(
        &self,
        py: Python<'py>,
        source: usize,
        engine: &str,
        delta: Option<f64>,
        predecessors: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = shortest_path_engine(engine, delta)?;
        self.inner.check_node(source)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => dijkstra(g, source, engine, predecessors)),
        )
    }

    /// A local community around `seeds`, by HK-Relax (Kloster and Gleich's heat kernel
    /// diffusion, at temperature `t` and to error `eps`, then a sweep cut by conductance, which
    /// stops once its set holds more than twice `target_size` nodes or twice `target_volume`
    /// arcs, when given): `{"nodes" (by descending
    /// diffusion), "heat", "size", "volume", "width", "conductance"}`. Weighted graphs diffuse by
    /// their weights.
    #[pyo3(signature = (seeds, *, t = 10.0, eps = 1e-4, target_size = None, target_volume = None))]
    fn hk_relax<'py>(
        &self,
        py: Python<'py>,
        seeds: Vec<usize>,
        t: f64,
        eps: f64,
        target_size: Option<usize>,
        target_volume: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        for &s in &seeds {
            self.inner.check_node(s)?;
        }
        self.inner.run(py, |g| {
            with_graph!(g, g => {
                let hk = HKRelax::new(g, t, eps, seeds, target_size, target_volume)?;
                Ok(community_out(hk.compute()?))
            })
        })
    }

    /// A local community around `seed`, by Chung and Simpson's approximate Dirichlet heat
    /// kernel PageRank (random walks, to error `eps`, their temperature set by the targets),
    /// then a sweep cut by conductance, which stops once its set holds more than twice
    /// `target_size` nodes (half the graph's, by default) or twice `target_volume` arcs (a
    /// quarter of them): the same dict as `hk_relax`. `random_seed` seeds the
    /// walks (the same seed, the same community).
    #[pyo3(signature = (seed, *, eps = 0.1, target_size = None, target_volume = None, target_conductance = 0.1, random_seed = 0x5eed))]
    #[allow(clippy::too_many_arguments)]
    fn hkpr<'py>(
        &self,
        py: Python<'py>,
        seed: usize,
        eps: f64,
        target_size: Option<usize>,
        target_volume: Option<usize>,
        target_conductance: f64,
        random_seed: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.inner.check_node(seed)?;
        self.inner.run(py, |g| {
            with_graph!(g, g => {
                let size = target_size.unwrap_or(g.size().div_ceil(2));
                let volume = target_volume.unwrap_or(g.width().div_ceil(4).max(1));
                let hkpr = ApproxDirHKPR::new(g, eps, seed, size, volume, target_conductance)?
                    .with_random_seed(random_seed);
                Ok(community_out(hkpr.compute()?))
            })
        })
    }

    /// The best community by conductance among the prefixes of `nodes` sorted by descending
    /// `heat` (any diffusion's values), the sweep stopping once its set holds more than twice
    /// `target_size` nodes or twice `target_volume` arcs, when given: the same dict as
    /// `hk_relax`.
    #[pyo3(signature = (nodes, heat, *, target_size = None, target_volume = None))]
    fn sweep_cut<'py>(
        &self,
        py: Python<'py>,
        nodes: PyArrayLike1<'py, i64, AllowTypeChange>,
        heat: PyArrayLike1<'py, f64, AllowTypeChange>,
        target_size: Option<usize>,
        target_volume: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (nodes, heat) = (nodes.as_array(), heat.as_array());
        if nodes.len() != heat.len() {
            return Err(PyValueError::new_err(format!(
                "nodes and heat must be as many: {} and {}",
                nodes.len(),
                heat.len()
            )));
        }
        let n = self.inner.with(|g| Ok(with_graph!(g, g => g.size())))?;
        let mut diffusion = Vec::with_capacity(nodes.len());
        for (&u, &h) in nodes.iter().zip(heat.iter()) {
            if u < 0 || u as u64 >= n as u64 {
                return Err(PyValueError::new_err(format!(
                    "node {u} out of range: the graph has {n} nodes"
                )));
            }
            if !h.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "heat must be finite, not {h}"
                )));
            }
            diffusion.push((u as usize, h));
        }
        // by descending heat (ties by node), as sweep cuts need
        diffusion.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        self.inner.run(py, |g| {
            with_graph!(g, g => Ok(community_out(g.sweep_cut(&mut diffusion, target_size, target_volume)?)))
        })
    }

    /// The graph as a `DiGraph`, each edge an arc each way: for directed algorithms. It maps
    /// this graph's cache entry, which this graph owns: it never drops it, and is only usable
    /// while this graph is open (it raises `RuntimeError` after).
    fn to_directed(&self, py: Python<'_>) -> PyResult<DGraph> {
        let inner = self
            .inner
            .convert::<Directed>(py, |g| Ok(with_graph!(g, g => g.cache_filename())))?;
        Ok(DGraph { inner })
    }
});

graph_class!(DGraph, "DiGraph", {
    /// Number of arcs into node `u`.
    fn in_degree(&self, py: Python<'_>, u: usize) -> PyResult<usize> {
        self.inner.check_node(u)?;
        self.inner
            .with_detached(py, |g| Ok(with_graph!(g, g => g.in_degree(u)?)))
    }

    /// In-neighbours of node `u`, sorted.
    fn in_neighbours<'py>(&self, py: Python<'py>, u: usize) -> PyResult<Bound<'py, PyAny>> {
        self.inner.check_node(u)?;
        self.inner.run(py, |g| {
            with_graph!(g, g => {
                let v: Vec<i64> = g.in_neighbours(u)?.map(|v| v as i64).collect();
                Ok(array(v))
            })
        })
    }

    /// Number of directed triangles each arc is in (in `csr()` order), in the roles `kind`
    /// selects: `"cycle"`, `"out"`, `"in"`, `"middleman"`, `"feedforward"`,
    /// `"cyclefeedforward"`, or any other combination of roles (`"cycle_out"`,
    /// `"out_in_middleman"`, ...: see `DIRECTED_TRIANGLE_TYPES`).
    #[pyo3(signature = (kind, *, width = "u8"))]
    fn directed_triangles<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        width: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (w, kind) = (self::width(width)?, triangle_type(kind)?);
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => directed_triangles::<_, _, T>(g, kind))),
        )
    }

    /// Trussness of each arc (in `csr()` order) over its directed triangles of a `kind` (see
    /// `directed_triangles`), by `"pkt"` or `"burkhardt"`, as `width` integers. For the
    /// trussness of the underlying undirected graph, use `to_undirected().k_truss()`.
    #[pyo3(signature = (kind, *, algorithm = "pkt", width = "u8"))]
    fn k_truss<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        algorithm: &str,
        width: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (kind, pkt, w) = (
            triangle_type(kind)?,
            truss_algorithm(algorithm)?,
            self::width(width)?,
        );
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => directed_k_truss::<_, _, T>(g, pkt, kind))),
        )
    }

    /// Coreness of each node, by in-degree (`"in"`), out-degree (`"out"`) or both (`"total"`:
    /// in plus out, counting every arc, networkx's `core_number`, which on a symmetric graph is
    /// twice the usual cores). Self-loops are ignored. As `width` integers (every node's degree
    /// must fit one).
    #[pyo3(signature = (*, degree = "total", width = "u8"))]
    fn k_core<'py>(
        &self,
        py: Python<'py>,
        degree: &str,
        width: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (degree, w) = (core_degree(degree)?, self::width(width)?);
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => directed_k_core::<_, _, T>(g, degree))),
        )
    }

    /// Fagiolo's clustering coefficients (networkx's `clustering` on directed graphs):
    /// `{"local": per node, "average": ...}`.
    fn clustering<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .run(py, |g| with_graph!(g, g => directed_clustering(g)))
    }

    /// Louvain communities by Leicht and Newman's directed modularity (the modularity networkx
    /// computes on directed graphs): `{"communities": per node, numbered by smallest node,
    /// "count": ..., "modularity": ...}`.
    fn louvain<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.run(
            py,
            |g| with_graph!(g, g => directed_louvain(g, Refinement::None)),
        )
    }

    /// Leiden communities by directed modularity: Louvain's (see `louvain`), each pass's
    /// communities refined into (weakly) connected sub-communities before they're aggregated.
    /// The same dict as `louvain`.
    fn leiden<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.run(
            py,
            |g| with_graph!(g, g => directed_louvain(g, Refinement::Leiden)),
        )
    }

    /// HyperBall estimates (see `Graph.hyperball`), with distances following arcs in
    /// `direction`: `"out"` (the default) from each node, `"in"` to it (networkx's
    /// convention), `"both"` ignoring directions (on the underlying undirected graph).
    #[pyo3(signature = (*, precision = 8, normalized = true, gpu = false, direction = "out", memory = None))]
    #[allow(clippy::too_many_arguments)]
    fn hyperball<'py>(
        &self,
        py: Python<'py>,
        precision: u8,
        normalized: bool,
        gpu: bool,
        direction: &str,
        memory: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let d = follow(direction)?;
        let memory = memory_policy(memory)?;
        if gpu {
            return self.hyperball_gpu(py, precision, normalized, d);
        }
        with_precision!(precision, P => self.inner.run(py, |g| {
            with_graph!(g, g => with_view!(g, d, v => hyperball::<_, _, P, _>(v, normalized, memory)))
        }))?
    }

    /// Exact closeness centrality of each node, with distances following arcs in `direction`
    /// (see `hyperball`).
    #[pyo3(signature = (*, normalized = true, direction = "out"))]
    fn closeness<'py>(
        &self,
        py: Python<'py>,
        normalized: bool,
        direction: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let d = follow(direction)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_view!(g, d, v => closeness(v, normalized))),
        )
    }

    /// Exact harmonic centrality of each node, with distances following arcs in `direction`
    /// (see `hyperball`).
    #[pyo3(signature = (*, normalized = true, direction = "out"))]
    fn harmonic<'py>(
        &self,
        py: Python<'py>,
        normalized: bool,
        direction: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let d = follow(direction)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_view!(g, d, v => harmonic(v, normalized))),
        )
    }

    /// Exact Lin's centrality of each node, with distances following arcs in `direction` (see
    /// `hyperball`).
    #[pyo3(signature = (*, direction = "out"))]
    fn lin<'py>(&self, py: Python<'py>, direction: &str) -> PyResult<Bound<'py, PyAny>> {
        let d = follow(direction)?;
        self.inner
            .run(py, |g| with_graph!(g, g => with_view!(g, d, v => lin(v))))
    }

    /// PageRank of each node, following arcs (rank flows from a node to those it has arcs to),
    /// as networkx's `pagerank`: damping factor `alpha`, dangling nodes' rank spread evenly,
    /// iterations until the ranks change by less than `tol` in total (a `RuntimeError` if that
    /// takes more than `max_iter`). networkx multiplies its `tol` by the number of nodes, which
    /// large graphs meet at once: its results are those of `tol=nx_tol * len(g)`.
    ///
    /// `engine` is `"auto"` or `"partition"` (partition-centric, the same): `"pull"` needs an
    /// undirected graph (see `Graph.pagerank`).
    #[pyo3(signature = (*, alpha = 0.85, tol = 1e-6, max_iter = 100, engine = "auto"))]
    fn pagerank<'py>(
        &self,
        py: Python<'py>,
        alpha: f64,
        tol: f64,
        max_iter: usize,
        engine: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        pagerank_params(alpha, tol, max_iter)?;
        let engine = pagerank_engine(engine, true)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => pagerank(g, alpha, tol, max_iter, engine)),
        )
    }

    /// Degree assortativity of a directed graph: the correlation, over every arc `u -> v`, of
    /// `u`'s degree `x` and `v`'s degree `y` (each `"out"` or `"in"`; networkx's defaults).
    /// `method` is `"pearson"` (networkx's `degree_assortativity_coefficient`) or `"spearman"`
    /// (see `Graph.degree_assortativity`). With `gpu=True` the sum over arcs runs on a GPU.
    #[pyo3(signature = (*, x = "out", y = "in", method = "pearson", gpu = false))]
    fn degree_assortativity<'py>(
        &self,
        py: Python<'py>,
        x: &str,
        y: &str,
        method: &str,
        gpu: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (x, y, c) = (degree_type(x)?, degree_type(y)?, correlation(method)?);
        if gpu {
            #[cfg(feature = "gpu")]
            return self.inner.run(
                py,
                |g| with_graph!(g, g => directed_degree_assortativity_gpu_of(g, x, y, c)),
            );
            #[cfg(not(feature = "gpu"))]
            return Err(no_gpu());
        }
        self.inner.run(
            py,
            |g| with_graph!(g, g => directed_degree_assortativity_of(g, x, y, c)),
        )
    }

    /// Numeric assortativity: Pearson's correlation of `values[u]` and `values[v]` over every
    /// arc `u -> v` (once), networkx's `numeric_assortativity_coefficient` on a `DiGraph`.
    /// `values` holds a number per node.
    fn numeric_assortativity<'py>(
        &self,
        py: Python<'py>,
        values: PyArrayLike1<'py, f64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let values = float_values(values);
        self.inner.run(
            py,
            |g| with_graph!(g, g => numeric_assortativity_of(g, &values)),
        )
    }

    /// Attribute assortativity: Newman's coefficient of `labels` (an integer category per node:
    /// for others, pass `numpy.unique(labels, return_inverse=True)[1]`), networkx's
    /// `attribute_assortativity_coefficient`. Computed exactly.
    fn attribute_assortativity<'py>(
        &self,
        py: Python<'py>,
        labels: PyArrayLike1<'py, i64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let labels = int_labels(labels);
        self.inner.run(
            py,
            |g| with_graph!(g, g => attribute_assortativity_of(g, &labels)),
        )
    }

    /// BFS distance of each node (`-1` for nodes not reached), following arcs in `direction`:
    /// `"out"` (the default) gives distances from `source`, `"in"` to it, `"both"` ignores
    /// directions.
    #[pyo3(signature = (source, *, direction = "out"))]
    fn bfs<'py>(
        &self,
        py: Python<'py>,
        source: usize,
        direction: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.inner.check_node(source)?;
        let d = follow(direction)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_view!(g, d, v => bfs(v, source))),
        )
    }

    /// Shortest-path distance of each node, arcs being as long as their weights (one, on
    /// unweighted graphs), following them in `direction` (as `bfs`; with `"both"`, two nodes
    /// are as far apart as their lightest arc either way), as `float64` (`inf` for nodes not
    /// reached). Weights must be finite and non-negative. `engine`, `delta` and
    /// `predecessors` are as `Graph.dijkstra`'s.
    #[pyo3(signature = (source, *, direction = "out", engine = "auto", delta = None, predecessors = false))]
    fn dijkstra<'py>(
        &self,
        py: Python<'py>,
        source: usize,
        direction: &str,
        engine: &str,
        delta: Option<f64>,
        predecessors: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = shortest_path_engine(engine, delta)?;
        self.inner.check_node(source)?;
        let d = follow(direction)?;
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_view!(g, d, v => dijkstra(v, source, engine, predecessors))),
        )
    }

    /// The underlying undirected graph, as a `Graph`, by `mode`: `"collapse"` (the default) has
    /// one edge `{u, v}` wherever there's an arc `u -> v` or `v -> u` (networkx's
    /// `DiGraph.to_undirected()`), `"each"` one edge per arc, so that reciprocal and parallel
    /// arcs become parallel edges (networkx's `MultiDiGraph.to_undirected()`), and `"mutual"`
    /// one edge wherever there are arcs both ways, a self-loop being its own reverse (networkx's
    /// `to_undirected(reciprocal=True)`). Each is built once and cached alongside this graph,
    /// which owns it: the returned graph never drops it, and is only usable while this graph is
    /// open (it raises `RuntimeError` after).
    ///
    /// On a weighted graph, `merge` (`"sum"`, `"min"` or `"max"`) is how the arcs merged into one
    /// edge (`"collapse"` and `"mutual"`: every arc between two nodes, both ways) are weighed:
    /// the edge weighs the same from both ends.
    #[pyo3(signature = (*, mode = "collapse", merge = "sum"))]
    fn to_undirected(&self, py: Python<'_>, mode: &str, merge: &str) -> PyResult<UGraph> {
        let mode = undirected_mode(mode)?;
        let merge = weight_merge(merge)?;
        let inner = self.inner.convert::<Undirected>(py, move |g| {
            Ok(with_graph!(g, g => g.to_undirected_merging(mode, merge)?.cache_filename()))
        })?;
        Ok(UGraph { inner })
    }
});

impl UGraph {
    #[cfg(feature = "gpu")]
    fn triangles_gpu<'py>(&self, py: Python<'py>, w: Width) -> PyResult<Bound<'py, PyAny>> {
        self.inner.run(
            py,
            |g| with_graph!(g, g => with_width!(w, T => triangles_gpu::<_, _, T>(g))),
        )
    }

    #[cfg(not(feature = "gpu"))]
    fn triangles_gpu<'py>(&self, _py: Python<'py>, _w: Width) -> PyResult<Bound<'py, PyAny>> {
        Err(no_gpu())
    }

    #[cfg(feature = "gpu")]
    fn hyperball_gpu<'py>(
        &self,
        py: Python<'py>,
        precision: u8,
        normalized: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        with_precision!(precision, P => self.inner.run(py, |g| {
            with_graph!(g, g => hyperball_gpu::<_, _, P, _>(g, normalized))
        }))?
    }

    #[cfg(not(feature = "gpu"))]
    fn hyperball_gpu<'py>(
        &self,
        _py: Python<'py>,
        _precision: u8,
        _normalized: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        Err(no_gpu())
    }
}

impl DGraph {
    #[cfg(feature = "gpu")]
    fn hyperball_gpu<'py>(
        &self,
        py: Python<'py>,
        precision: u8,
        normalized: bool,
        d: Follow,
    ) -> PyResult<Bound<'py, PyAny>> {
        with_precision!(precision, P => self.inner.run(py, |g| {
            with_graph!(g, g => with_view!(g, d, v => hyperball_gpu::<_, _, P, _>(v, normalized)))
        }))?
    }

    #[cfg(not(feature = "gpu"))]
    fn hyperball_gpu<'py>(
        &self,
        _py: Python<'py>,
        _precision: u8,
        _normalized: bool,
        _d: Follow,
    ) -> PyResult<Bound<'py, PyAny>> {
        Err(no_gpu())
    }
}

#[pymodule]
fn _sparx(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<UGraph>()?;
    m.add_class::<DGraph>()?;
    m.add(
        "DIRECTED_TRIANGLE_TYPES",
        DirectedTriangleType::ALL.map(|t| t.name()).to_vec(),
    )?;
    m.add("GPU", cfg!(feature = "gpu"))?;
    m.add_function(wrap_pyfunction!(set_memory_policy, m)?)?;
    m.add_function(wrap_pyfunction!(get_memory_policy, m)?)?;
    Ok(())
}
