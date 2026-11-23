use super::GraphMemoryMap;

#[allow(dead_code)]
impl<
    N: crate::graph::N,
    E: crate::graph::E,
    Ix: crate::graph::IndexType,
    Dir: crate::graph::Directedness,
> GraphMemoryMap<N, E, Ix, Dir>
{
    #[inline(always)]
    pub(super) fn is_neighbour_impl(&self, u: usize, v: usize) -> Option<usize> {
        assert!(
            u < self.size(),
            "{} is not smaller than max node id |V| = {} --- node doesn't exist",
            u,
            self.size()
        );

        // SAFETY: `u < size()` (asserted above), so offset `u` is within the offsets map's
        // `size() + 1` `Ix`s (CSR invariants 1, 3).
        let mut floor = unsafe { (self.index.as_ptr() as *const Ix).add(u).read().index() };
        // SAFETY: `u + 1 <= size()`: the offsets map's last value at most (CSR invariants 1, 3).
        let mut ceil = unsafe { (self.index.as_ptr() as *const Ix).add(u + 1).read().index() };
        // binary search for `v` in `u`'s (sorted) row, the half-open `floor..ceil`
        while floor < ceil {
            let m = floor + (ceil - floor) / 2;
            // SAFETY: `offsets[u] <= floor <= m < ceil <= offsets[u + 1] <= width()` (CSR
            // invariant 2), so `m` is within `u`'s row of the neighbours map (CSR invariant 1).
            let dest = unsafe { (self.graph.as_ptr() as *const Ix).add(m).read().index() };
            match dest.cmp(&v) {
                std::cmp::Ordering::Equal => return Some(m),
                std::cmp::Ordering::Greater => ceil = m,
                std::cmp::Ordering::Less => floor = m + 1,
            }
        }
        None
    }

    pub(super) fn is_triangle_impl(&self, u: usize, v: usize, w: usize) -> Option<(usize, usize)> {
        let mut index_a = None;
        let mut index_b = None;
        let switch = v < u;

        if let Ok(mut iter) = self.neighbours(w) {
            loop {
                if let Some((index, n)) = iter._next_with_offset() {
                    if index_a.is_none() {
                        match (if switch { v } else { u }).cmp(&n) {
                            std::cmp::Ordering::Less => {
                                return None;
                            }
                            std::cmp::Ordering::Equal => {
                                if let Some(b) = index_b {
                                    return Some((index, b));
                                }
                                index_a = Some(index);
                            }
                            _ => {}
                        };
                    } else {
                        match (if switch { u } else { v }).cmp(&n) {
                            std::cmp::Ordering::Less => {
                                return None;
                            }
                            std::cmp::Ordering::Equal => {
                                if let Some(a) = index_a {
                                    return Some(if switch { (index, a) } else { (a, index) });
                                }
                            }
                            _ => {}
                        };
                    }
                } else {
                    return None;
                }
                if let Some((index, n)) = iter._next_back_with_offset() {
                    if index_b.is_none() {
                        match (if switch { u } else { v }).cmp(&n) {
                            std::cmp::Ordering::Greater => return None,
                            std::cmp::Ordering::Equal => {
                                if let Some(a) = index_a {
                                    return Some((a, index));
                                }
                                index_b = Some(index);
                            }
                            _ => {}
                        };
                    } else {
                        match (if switch { v } else { u }).cmp(&n) {
                            std::cmp::Ordering::Greater => return None,
                            std::cmp::Ordering::Equal => {
                                if let Some(b) = index_b {
                                    return Some(if switch { (b, index) } else { (index, b) });
                                }
                            }
                            _ => {}
                        };
                    }
                } else {
                    return None;
                }
            }
        }
        None
    }
}
