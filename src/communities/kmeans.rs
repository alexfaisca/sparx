//! k-means of points in `d` dimensions, for [`spectral`](super::spectral) clustering's features:
//! Lloyd's iterations (k-means++ seeded), and e-means (Bessa et al., ["e-means: outperforming
//! k-means (in one-tenth the epochs)"](https://arxiv.org/abs/2611.09501)), mini-batch k-means
//! whose clusters' counts and sums are exponential moving averages.
//!
//! Results are the same whatever the threads: points are split into parts fixed by their count
//! (not the threads'), each part's sums are added in order, and random choices are hashes of the
//! seed.

use super::spectral::{ROWS, bits, mix, uniform};

use std::sync::atomic::{AtomicUsize, Ordering};

/// `n` points of `d` coordinates.
pub(super) struct Points<'p> {
    pub n: usize,
    pub d: usize,
    /// Writes point `i`'s coordinates into a slice of `d`.
    pub read: &'p (dyn Fn(usize, &mut [f64]) + Sync),
}

/// Centroids (`k × d`, row-major), and their squared norms, for distances as
/// `|x|² - 2 x·c + |c|²`.
pub(super) struct Centroids {
    d: usize,
    c: Vec<f64>,
    norms: Vec<f64>,
}

/// Rows the assignment kernel takes at once (each centroid's coordinates read once for them).
const LANES: usize = 8;

impl Centroids {
    pub(super) fn new(c: Vec<f64>, d: usize) -> Self {
        let norms = c
            .chunks_exact(d)
            .map(|c| c.iter().map(|x| x * x).sum())
            .collect();
        Self { d, c, norms }
    }

    pub(super) fn k(&self) -> usize {
        self.norms.len()
    }

    pub(super) fn into_vec(self) -> Vec<f64> {
        self.c
    }

    /// The nearest centroid of each row of `xs` (`r × d`): its index (the least, of equals) and
    /// squared distance, into `out` (of `r`). Rows are taken [`LANES`] at a time, transposed
    /// (coordinate-major), so that each centroid coordinate multiplies them all in one vector.
    /// Every row's dot products are summed in coordinate order either way, so that the result
    /// doesn't depend on how rows are grouped.
    pub(super) fn nearest(&self, xs: &[f64], out: &mut [(usize, f64)]) {
        let d = self.d;
        let mut transposed = vec![[0f64; LANES]; d];
        let mut rows = xs.chunks_exact(LANES * d);
        let (outs, rest) = out.as_chunks_mut::<LANES>();
        for (x, o) in (&mut rows).zip(outs) {
            for (l, row) in x.chunks_exact(d).enumerate() {
                for (t, &v) in row.iter().enumerate() {
                    transposed[t][l] = v;
                }
            }
            let mut best = [(0usize, f64::INFINITY); LANES];
            for (j, (c, &norm)) in self.c.chunks_exact(d).zip(&self.norms).enumerate() {
                let mut dots = [0f64; LANES];
                for (x, &ct) in transposed.iter().zip(c) {
                    for l in 0..LANES {
                        dots[l] += x[l] * ct;
                    }
                }
                for l in 0..LANES {
                    let score = norm - 2. * dots[l];
                    if score < best[l].1 {
                        best[l] = (j, score);
                    }
                }
            }
            for ((o, b), row) in o.iter_mut().zip(best).zip(x.chunks_exact(d)) {
                let norm: f64 = row.iter().map(|v| v * v).sum();
                *o = (b.0, (norm + b.1).max(0.));
            }
        }
        for (x, o) in rows.remainder().chunks_exact(d).zip(rest) {
            let mut best = (0usize, f64::INFINITY);
            for (j, (c, &norm)) in self.c.chunks_exact(d).zip(&self.norms).enumerate() {
                let mut dot = 0f64;
                for (&v, &ct) in x.iter().zip(c) {
                    dot += v * ct;
                }
                let score = norm - 2. * dot;
                if score < best.1 {
                    best = (j, score);
                }
            }
            let norm: f64 = x.iter().map(|v| v * v).sum();
            *o = (best.0, (norm + best.1).max(0.));
        }
    }
}

/// Runs `f(i)` for `i` in `0..count`, taken by `threads` threads as they finish: the results,
/// in order.
fn tasks<T: Send>(count: usize, threads: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let threads = threads.clamp(1, count.max(1));
    let next = AtomicUsize::new(0);
    let mut parts: Vec<(usize, T)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let next = &next;
                s.spawn(move || {
                    let mut mine = vec![];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= count {
                            break mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

/// Points assigned to each cluster: their count, coordinates' sums, and squared distances' sum.
pub(super) struct Sums {
    pub counts: Vec<f64>,
    pub sums: Vec<f64>,
    pub inertia: f64,
}

/// The most parts a pass is split into, and the most of their sums' coordinates held at once.
const PARTS: usize = 64;
const PART_SUMS: usize = 1 << 23;

/// Assigns `m` points, the `i`-th `points`' `id(i)`, to their nearest centroids: their labels,
/// in order, and (`sums`) each cluster's [`Sums`]. In parts fixed by `m`, `k` and `d` (not the
/// threads), their sums added in order.
pub(super) fn assign(
    points: &Points,
    m: usize,
    id: &(dyn Fn(usize) -> usize + Sync),
    centroids: &Centroids,
    threads: usize,
    sums: bool,
) -> (Vec<usize>, Sums) {
    let (d, k) = (points.d, centroids.k());
    let mut parts = m.div_ceil(ROWS).clamp(1, PARTS);
    if sums {
        parts = parts.min((PART_SUMS / (k * d).max(1)).max(1));
    }
    let done = tasks(parts, threads, &|p| {
        let (begin, end) = (p * m / parts, (p + 1) * m / parts);
        let mut part = Sums {
            counts: vec![0.; if sums { k } else { 0 }],
            sums: vec![0.; if sums { k * d } else { 0 }],
            inertia: 0.,
        };
        let mut labels = Vec::with_capacity(end - begin);
        let mut xs = vec![0f64; ROWS.min(end - begin) * d];
        let mut found = vec![(0, 0.); ROWS.min(end - begin)];
        for from in (begin..end).step_by(ROWS) {
            let to = (from + ROWS).min(end);
            let (xs, found) = (&mut xs[..(to - from) * d], &mut found[..to - from]);
            for (i, x) in (from..to).zip(xs.chunks_exact_mut(d)) {
                (points.read)(id(i), x);
            }
            centroids.nearest(xs, found);
            for (&(c, dist), x) in found.iter().zip(xs.chunks_exact(d)) {
                labels.push(c);
                part.inertia += dist;
                if sums {
                    part.counts[c] += 1.;
                    for (s, v) in part.sums[c * d..c * d + d].iter_mut().zip(x) {
                        *s += v;
                    }
                }
            }
        }
        (labels, part)
    });
    let mut labels = Vec::with_capacity(m);
    let mut total = Sums {
        counts: vec![0.; if sums { k } else { 0 }],
        sums: vec![0.; if sums { k * d } else { 0 }],
        inertia: 0.,
    };
    for (l, part) in done {
        labels.extend(l);
        total.inertia += part.inertia;
        for (a, b) in total.counts.iter_mut().zip(part.counts) {
            *a += b;
        }
        for (a, b) in total.sums.iter_mut().zip(part.sums) {
            *a += b;
        }
    }
    (labels, total)
}

/// Each cluster's mean, from its [`Sums`]; empty clusters keep their centroid.
fn means(sums: &Sums, previous: &Centroids) -> Centroids {
    let d = previous.d;
    let mut c = previous.c.clone();
    for (j, &count) in sums.counts.iter().enumerate() {
        if count > 0. {
            for (x, s) in c[j * d..j * d + d]
                .iter_mut()
                .zip(&sums.sums[j * d..j * d + d])
            {
                *x = s / count;
            }
        }
    }
    Centroids::new(c, d)
}

/// The squared distance between two points.
#[inline(always)]
fn distance(x: &[f64], c: &[f64]) -> f64 {
    x.iter().zip(c).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// k-means++ seeding (Arthur and Vassilvitskii) of `k` centroids among `points` (`n × d`,
/// row-major, in memory): `O(n k d)`, each centroid's distances in parallel (the same whatever
/// the threads: each point's its own).
fn plus_plus(points: &[f64], d: usize, k: usize, seed: u64, threads: usize) -> Vec<f64> {
    let n = points.len() / d;
    let row = |i: usize| &points[i * d..i * d + d];
    let parts = n.div_ceil(ROWS);
    // `closest`, each point's distance to its nearest centroid, made nearer by `pick`'s
    let nearer = |closest: &[f64], pick: usize| -> Vec<f64> {
        tasks(parts, threads, &|p| {
            let (begin, end) = (p * ROWS, ((p + 1) * ROWS).min(n));
            (begin..end)
                .map(|i| closest[i].min(distance(row(i), row(pick))))
                .collect::<Vec<_>>()
        })
        .concat()
    };
    let mut c = Vec::with_capacity(k * d);
    let first = (mix(seed) % n as u64) as usize;
    c.extend_from_slice(row(first));
    let mut closest = nearer(&vec![f64::INFINITY; n], first);
    for j in 1..k {
        let total: f64 = closest.iter().sum();
        let pick = if total > 0. {
            let mut target = uniform(bits(seed, j, 0)) * total;
            let mut pick = n - 1;
            for (i, &w) in closest.iter().enumerate() {
                if target < w {
                    pick = i;
                    break;
                }
                target -= w;
            }
            pick
        } else {
            (bits(seed, j, 1) % n as u64) as usize
        };
        c.extend_from_slice(row(pick));
        closest = nearer(&closest, pick);
    }
    c
}

/// The points k-means++ seeds from, by default, for `k` clusters: `max(20k, 2k ln k)`.
pub(super) fn default_sample(k: usize) -> usize {
    (20 * k).max((2. * k as f64 * (k as f64).ln()).ceil() as usize)
}

/// k-means of `points` (`n × d`, row-major, in memory): k-means++ seeding, then Lloyd's
/// iterations until no point moves (at most 100), from `restarts` seeds, keeping the least
/// inertia. The centroids (`k × d`).
pub(super) fn lloyd(
    points: &[f64],
    d: usize,
    k: usize,
    restarts: usize,
    seed: u64,
    threads: usize,
) -> Centroids {
    let n = points.len() / d;
    let read = |i: usize, x: &mut [f64]| x.copy_from_slice(&points[i * d..i * d + d]);
    let all = Points { n, d, read: &read };
    let mut best: (f64, Option<Centroids>) = (f64::INFINITY, None);
    for restart in 0..restarts.max(1) {
        let seed = mix(seed ^ mix(restart as u64 + 1));
        let c = plus_plus(points, d, k, seed, threads);
        // Lloyd's
        let mut centroids = Centroids::new(c, d);
        let mut previous: Vec<usize> = vec![];
        let mut inertia = f64::INFINITY;
        for _ in 0..100 {
            let (labels, sums) = assign(&all, n, &|i| i, &centroids, threads, true);
            inertia = sums.inertia;
            if labels == previous {
                break;
            }
            previous = labels;
            centroids = means(&sums, &centroids);
        }
        if inertia < best.0 {
            best = (inertia, Some(centroids));
        }
    }
    best.1.expect("at least one restart")
}

/// Every point joins its nearest centroid, then `iterations` Lloyd's iterations over them all:
/// the points' labels.
pub(super) fn refine(
    points: &Points,
    mut centroids: Centroids,
    iterations: usize,
    threads: usize,
) -> Vec<usize> {
    for iteration in 0..=iterations {
        let last = iteration == iterations;
        let (labels, sums) = assign(points, points.n, &|i| i, &centroids, threads, !last);
        if last {
            return labels;
        }
        centroids = means(&sums, &centroids);
    }
    unreachable!()
}

/// A pseudo-random permutation of `0..n` (a balanced Feistel network on the least power of 4 at
/// least `n`, its values past `n` walked through), computed rather than stored.
struct Permutation {
    n: usize,
    half: u32,
    keys: [u64; 4],
}

impl Permutation {
    fn new(n: usize, seed: u64, which: u64) -> Self {
        let bits = (usize::BITS - n.saturating_sub(1).leading_zeros()).max(2);
        Self {
            n,
            half: bits.div_ceil(2),
            keys: std::array::from_fn(|r| mix(seed ^ mix(which ^ mix(r as u64 + 0xfe15e1)))),
        }
    }

    #[inline(always)]
    fn at(&self, i: usize) -> usize {
        let mask = (1u64 << self.half) - 1;
        let mut x = i as u64;
        loop {
            let (mut l, mut r) = (x >> self.half, x & mask);
            for key in self.keys {
                (l, r) = (r, l ^ (mix(r ^ key) & mask));
            }
            x = (l << self.half) | r;
            if (x as usize) < self.n {
                return x as usize;
            }
        }
    }
}

/// The cosine schedule's floor, as a fraction of the initial step.
const FLOOR: f64 = 0.1;
/// Clusters whose count falls below this fraction of the mean are revived...
const DEAD: f64 = 0.1;
/// ...every this many batches.
const REVIVE_EVERY: usize = 5;
/// How far apart a revived cluster and its donor start: each coordinate scaled by `1 ± δ`.
const SPLIT: f64 = 1. / 128.;

/// e-means' batch size by default: the paper's law (fitted on large `k` and `n`), the
/// "quality" one (8 times smaller) for `d <= 16`, as Faiss's; to the nearest power of 2.
pub(super) fn default_batch(n: usize, k: usize, d: usize, epochs: usize) -> usize {
    let coefficient = if d <= 16 { 0.00439175 } else { 0.035134 };
    let b = coefficient
        * (k as f64).powf(0.134749)
        * (n as f64).powf(0.876473)
        * (epochs as f64).powf(0.813344);
    (2f64.powf(b.max(1.).log2().round()) as usize).clamp(1, n.max(1))
}

/// e-means' initial step by default: the paper's law.
pub(super) fn default_step(n: usize, k: usize, batch: usize, epochs: usize) -> f64 {
    (0.8244
        * (k as f64).powf(-0.4617)
        * (batch as f64).powf(0.9003)
        * (n as f64).powf(-0.4498)
        * (epochs as f64).powf(-0.1057))
    .clamp(1e-4, 1.)
}

/// e-means of `points` into `k` clusters, k-means++ seeded on a sample: `epochs` passes over them, in `batch`es of a fresh
/// random order each, each batch's clusters' counts and sums averaged into theirs (`N ← γ N +
/// α n`, `S ← γ S + α s`, `α = 1 - γ`, the centroids `S / N`), `α` decaying from `step` to a
/// tenth by a cosine; every 5 batches, clusters whose count fell below a tenth of the mean
/// take half of one drawn by count. The centroids are, at last, their last epoch's points'
/// means. The centroids, and the points' labels of the last epoch (each its nearest centroid's
/// as it was then).
pub(super) fn emeans(
    points: &Points,
    k: usize,
    epochs: usize,
    batch: usize,
    step: f64,
    seed: u64,
    threads: usize,
) -> (Centroids, Vec<usize>) {
    let (n, d) = (points.n, points.d);
    let k = k.clamp(1, n);
    let batch = batch.clamp(1, n);
    let per_epoch = n.div_ceil(batch);
    let total = (epochs * per_epoch).max(1);

    // centroids: k-means++ seeded, among a uniform sample (the paper samples `k` points
    // uniformly; but then, with few clusters, two may well start in one cluster of the points,
    // and one in two, which reviving doesn't mend, neither being nearly empty)
    let first = Permutation::new(n, seed, u64::MAX);
    let sample = default_sample(k).clamp(k, n);
    let mut sampled = vec![0f64; sample * d];
    for (i, x) in sampled.chunks_exact_mut(d).enumerate() {
        (points.read)(first.at(i), x);
    }
    let c = plus_plus(&sampled, d, k, seed, threads);
    drop(sampled);
    let mut count = vec![1e-10; k];
    let mut sum: Vec<f64> = c.iter().map(|x| x * 1e-10).collect();
    let mut centroids = Centroids::new(c, d);

    let mut labels = vec![0usize; n];
    let mut last = Sums {
        counts: vec![0.; k],
        sums: vec![0.; k * d],
        inertia: 0.,
    };
    let mut t = 0;
    for epoch in 0..epochs {
        let order = Permutation::new(n, seed, epoch as u64);
        let final_epoch = epoch + 1 == epochs;
        for b in 0..per_epoch {
            let (begin, end) = (b * batch, ((b + 1) * batch).min(n));
            let id = |i: usize| order.at(begin + i);
            let (found, sums) = assign(points, end - begin, &id, &centroids, threads, true);
            if final_epoch {
                for (i, &l) in found.iter().enumerate() {
                    labels[id(i)] = l;
                }
                for (a, b) in last.counts.iter_mut().zip(&sums.counts) {
                    *a += b;
                }
                for (a, b) in last.sums.iter_mut().zip(&sums.sums) {
                    *a += b;
                }
            }
            let alpha = step
                * (FLOOR
                    + (1. - FLOOR)
                        * 0.5
                        * (1. + (std::f64::consts::PI * t as f64 / total as f64).cos()));
            let gamma = 1. - alpha;
            for (a, b) in count.iter_mut().zip(&sums.counts) {
                *a = gamma * *a + alpha * b;
            }
            for (a, b) in sum.iter_mut().zip(&sums.sums) {
                *a = gamma * *a + alpha * b;
            }
            t += 1;
            // centroids `S / N`; those of no mass keep theirs
            let mut c = centroids.into_vec();
            for j in 0..k {
                if count[j] > 0. {
                    for x in 0..d {
                        c[j * d + x] = sum[j * d + x] / count[j];
                    }
                }
            }
            if t % REVIVE_EVERY == 0 {
                revive(&mut count, &mut sum, &mut c, d, seed, t);
            }
            centroids = Centroids::new(c, d);
        }
    }
    (means(&last, &centroids), labels)
}

/// Every cluster of `count` below [`DEAD`] times the mean takes half of a donor, drawn by count
/// among the others (each once), the two split apart: `c ⊙ (1 ± δ, 1 ∓ δ, ...)`.
fn revive(count: &mut [f64], sum: &mut [f64], c: &mut [f64], d: usize, seed: u64, t: usize) {
    let k = count.len();
    let mean = count.iter().sum::<f64>() / k as f64;
    if mean <= 0. {
        return;
    }
    let dead: Vec<usize> = (0..k).filter(|&j| count[j] < DEAD * mean).collect();
    let mut weights: Vec<f64> = count.to_vec();
    for &j in &dead {
        weights[j] = 0.;
    }
    for j in dead {
        let total: f64 = weights.iter().sum();
        if total <= 0. {
            break;
        }
        let mut target = uniform(bits(seed ^ 0xdead, t, j)) * total;
        let mut donor = k;
        for (q, &w) in weights.iter().enumerate() {
            if w > 0. {
                donor = q;
                if target < w {
                    break;
                }
                target -= w;
            }
        }
        weights[donor] = 0.;
        let half = count[donor] / 2.;
        for x in 0..d {
            let (v, delta) = (c[donor * d + x], if x % 2 == 0 { SPLIT } else { -SPLIT });
            c[j * d + x] = v * (1. + delta);
            c[donor * d + x] = v * (1. - delta);
            sum[j * d + x] = half * c[j * d + x];
            sum[donor * d + x] = half * c[donor * d + x];
        }
        count[j] = half;
        count[donor] = half;
    }
}

#[cfg(test)]
mod test {
    use super::*;

    /// `blobs` Gaussian blobs of `size` points in `d` dimensions, their centres `spread` apart
    /// at random, of unit deviation: the points, and their blobs.
    fn blobs(
        count: usize,
        size: usize,
        d: usize,
        spread: f64,
        seed: u64,
    ) -> (Vec<f64>, Vec<usize>) {
        let gaussian = |row: usize, col: usize| {
            let (u, v) = (
                uniform(bits(seed, row, 2 * col)),
                uniform(bits(seed, row, 2 * col + 1)),
            );
            (-2. * u.ln()).sqrt() * (2. * std::f64::consts::PI * v).cos()
        };
        let centres: Vec<f64> = (0..count * d)
            .map(|i| spread * gaussian(usize::MAX - i / d, i % d))
            .collect();
        let mut points = vec![];
        let mut truth = vec![];
        for b in 0..count {
            for p in 0..size {
                let row = b * size + p;
                for x in 0..d {
                    points.push(centres[b * d + x] + gaussian(row, x));
                }
                truth.push(b);
            }
        }
        (points, truth)
    }

    /// The blocked kernel finds the nearest centroid, whatever the rows' count modulo its lanes.
    #[test]
    fn nearest_matches_a_scan() {
        let d = 7;
        let (points, _) = blobs(5, 13, d, 3., 1);
        let centroids = Centroids::new(points[..9 * d].to_vec(), d);
        let mut out = vec![(0, 0.); 65];
        centroids.nearest(&points, &mut out);
        for (i, &(c, dist)) in out.iter().enumerate() {
            let x = &points[i * d..i * d + d];
            let want = (0..9)
                .map(|j| distance(x, &centroids.c[j * d..j * d + d]))
                .fold(f64::INFINITY, f64::min);
            assert!((dist - want).abs() < 1e-9 * (1. + want), "point {i}");
            assert!(
                (distance(x, &centroids.c[c * d..c * d + d]) - want).abs() < 1e-9 * (1. + want)
            );
        }
    }

    #[test]
    fn permutations_are_bijections() {
        for n in [1, 2, 3, 5, 64, 1000, 4097] {
            for which in 0..3 {
                let p = Permutation::new(n, 7, which);
                let mut seen = vec![false; n];
                for i in 0..n {
                    let x = p.at(i);
                    assert!(!seen[x], "n = {n}: {x} twice");
                    seen[x] = true;
                }
            }
        }
    }

    /// Separated blobs are found exactly, with Lloyd's inertia, the same whatever the threads.
    #[test]
    fn emeans_finds_blobs_whatever_the_threads() {
        let (d, k) = (8, 12);
        let (points, truth) = blobs(k, 400, d, 12., 3);
        let read = |i: usize, x: &mut [f64]| x.copy_from_slice(&points[i * d..i * d + d]);
        let all = Points {
            n: truth.len(),
            d,
            read: &read,
        };
        let batch = default_batch(all.n, k, d, 3);
        let step = default_step(all.n, k, batch, 3);
        let (c, labels) = emeans(&all, k, 3, batch, step, 9, 1);
        let nmi = crate::communities::spectral::test::nmi(&labels, &truth);
        assert!(nmi > 0.99, "nmi {nmi}");
        for threads in [2, 5] {
            let (c2, labels2) = emeans(&all, k, 3, batch, step, 9, threads);
            assert_eq!(labels2, labels);
            assert_eq!(c2.c, c.c);
        }
        // inertia of the points' nearest centroids, e-means' and Lloyd's
        let of = |c: &Centroids| assign(&all, all.n, &|i| i, c, 1, false).1.inertia;
        let (e, reference) = (of(&c), of(&lloyd(&points, d, k, 4, 9, 4)));
        assert!(e <= reference * 1.02, "e-means {e}, Lloyd's {reference}");
    }

    /// Clusters of (almost) no mass take half of a live one each, next to it.
    #[test]
    fn revival_moves_dead_clusters() {
        let mut count = vec![10., 0., 30., 1e-10];
        let d = 2;
        let mut c = vec![1., 1., 5., 5., -2., 4., 0., 0.];
        let mut sum: Vec<f64> = c
            .chunks(d)
            .zip(&count)
            .flat_map(|(c, &n)| c.iter().map(move |x| x * n))
            .collect();
        revive(&mut count, &mut sum, &mut c, d, 1, 5);
        // the mass is kept, split: each dead cluster took half of a different donor
        assert!((count.iter().sum::<f64>() - 40.).abs() < 1e-9);
        let mut sorted = count.clone();
        sorted.sort_by(f64::total_cmp);
        assert_eq!(sorted, [5., 5., 15., 15.]);
        // the revived split their donors: one each from clusters 0 and 2
        for j in [1, 3] {
            let x = &c[j * d..j * d + d];
            assert!(
                (x[0] - 1.).abs() < 0.1 && (x[1] - 1.).abs() < 0.1
                    || (x[0] + 2.).abs() < 0.1 && (x[1] - 4.).abs() < 0.1,
                "cluster {j} at {x:?}"
            );
        }
    }

    /// One cluster, and as many as points.
    #[test]
    fn emeans_edge_cases() {
        let d = 3;
        let (points, _) = blobs(2, 5, d, 4., 2);
        let read = |i: usize, x: &mut [f64]| x.copy_from_slice(&points[i * d..i * d + d]);
        let all = Points {
            n: 10,
            d,
            read: &read,
        };
        let (c, labels) = emeans(&all, 1, 2, 4, 0.5, 1, 2);
        assert!(labels.iter().all(|&l| l == 0));
        let mean: Vec<f64> = (0..d)
            .map(|x| (0..10).map(|i| points[i * d + x]).sum::<f64>() / 10.)
            .collect();
        for x in 0..d {
            assert!((c.c[x] - mean[x]).abs() < 1e-9);
        }
        let (_, labels) = emeans(&all, 10, 3, 10, 1., 1, 2);
        assert_eq!(labels.len(), 10);
        assert!(labels.iter().all(|&l| l < 10));
    }

    /// Spectral clustering's k-means step, on Gaussian blobs of its features' dimension
    /// (`⌈4 ln n'⌉`, rows normalized): the assignment kernel against a scan of differences, and
    /// Lloyd's (k-means++ on a sample, 4 restarts, 3 refining passes) against e-means (3
    /// epochs), by time, inertia (of the points' nearest final centroids) and NMI.
    ///
    /// `cargo test --release --lib -- --ignored kmeans_bench --nocapture`
    #[test]
    #[ignore]
    fn kmeans_bench() {
        use std::time::Instant;
        let threads = std::thread::available_parallelism().map_or(4, |t| t.get());
        println!("{threads} threads");
        for (n, k) in [
            (1 << 18, 16),
            (1 << 18, 256),
            (1 << 18, 1024),
            (1 << 20, 256),
            (1 << 20, 1024),
        ] {
            let d = (4. * (default_sample(k).min(n) as f64).ln()).ceil() as usize;
            let (mut points, truth) = blobs(k, n / k, d, 0.6, 11);
            for x in points.chunks_exact_mut(d) {
                let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
                x.iter_mut().for_each(|v| *v /= norm);
            }
            let n = truth.len();
            let read = |i: usize, x: &mut [f64]| x.copy_from_slice(&points[i * d..i * d + d]);
            let all = Points { n, d, read: &read };
            let nearest_inertia =
                |c: &Centroids| assign(&all, n, &|i| i, c, threads, false).1.inertia;

            // the kernel, against the scan it replaced, on 64k points
            let probe = Centroids::new(points[..k * d].to_vec(), d);
            let m = n.min(1 << 16);
            let started = Instant::now();
            let scan: f64 = (0..m)
                .map(|i| {
                    let x = &points[i * d..i * d + d];
                    (0..k)
                        .map(|j| distance(x, &probe.c[j * d..j * d + d]))
                        .fold(f64::INFINITY, f64::min)
                })
                .sum();
            let scanned = started.elapsed();
            let started = Instant::now();
            let mut out = vec![(0, 0.); m];
            probe.nearest(&points[..m * d], &mut out);
            let blocked = started.elapsed();
            let kernel: f64 = out.iter().map(|o| o.1).sum();
            assert!((kernel - scan).abs() < 1e-6 * scan.max(1.));

            // Lloyd's, as spectral clustering runs it
            let started = Instant::now();
            let sample = default_sample(k).clamp(k, n);
            let first = Permutation::new(n, 5, u64::MAX);
            let mut sampled = vec![0f64; sample * d];
            for (i, x) in sampled.chunks_exact_mut(d).enumerate() {
                read(first.at(i), x);
            }
            let c = lloyd(&sampled, d, k, 4, 5, threads);
            let seeded = started.elapsed();
            let lloyd_labels = refine(&all, c, 3, threads);
            let lloyd_time = started.elapsed();
            let lloyd_c = means_of(&points, d, k, &lloyd_labels);

            // e-means
            let started = Instant::now();
            let batch = default_batch(n, k, d, 3);
            let step = default_step(n, k, batch, 3);
            let (e_c, e_labels) = emeans(&all, k, 3, batch, step, 5, threads);
            let e_time = started.elapsed();

            let nmi = crate::communities::spectral::test::nmi;
            println!(
                "n {n:>8} k {k:>5} d {d}: kernel {:>5.2}x the scan | Lloyd's {:>7.2?} (sample {:.2?}) \
                 inertia {:.1} nmi {:.3} | e-means {:>7.2?} (batch {batch}, step {step:.3}) inertia {:.1} \
                 nmi {:.3} | {:.2}x",
                scanned.as_secs_f64() / blocked.as_secs_f64(),
                lloyd_time,
                seeded,
                nearest_inertia(&lloyd_c),
                nmi(&lloyd_labels, &truth),
                e_time,
                nearest_inertia(&e_c),
                nmi(&e_labels, &truth),
                lloyd_time.as_secs_f64() / e_time.as_secs_f64(),
            );
        }
    }

    /// The means of `points` by `labels`.
    fn means_of(points: &[f64], d: usize, k: usize, labels: &[usize]) -> Centroids {
        let mut sums = Sums {
            counts: vec![0.; k],
            sums: vec![0.; k * d],
            inertia: 0.,
        };
        for (x, &l) in points.chunks_exact(d).zip(labels) {
            sums.counts[l] += 1.;
            for (s, v) in sums.sums[l * d..l * d + d].iter_mut().zip(x) {
                *s += v;
            }
        }
        means(&sums, &Centroids::new(vec![0.; k * d], d))
    }
}
