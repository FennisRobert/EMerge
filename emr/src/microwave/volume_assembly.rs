// [Written by Claude] All code in this module was written by Claude (AI).
//! Assembly of the curl-curl and mass matrices straight into a fixed CSC pattern, without COO entries.
//!
//! * `clique_pattern` builds the pattern from the sets of DoFs that are coupled to each other: the DoFs of a tet, of
//!   a boundary triangle or of a wave port. It only looks at DoF numbers, never at values.
//! * `assemble_volume` adds the element matrices to the data arrays of such a pattern. An entry that is not in the
//!   pattern is an error, so a wrong pattern can not give a wrong matrix. Blocks of tets are colored such that two
//!   blocks of one color share no DoF, so threads never write to the same column. The sum of every entry has the
//!   order of the colors, hence the result does not depend on the number of threads.
//!
//! The element matrices use the covariance of the basis: with J the map from the reference tet, N = J^-T N_ref and
//! curl N = J curl_ref N_ref / det J. The integrals of the products of the reference functions are tabulated for every
//! orientation of the edges and faces that is present, and the element matrix is their sum weighted with the entries
//! of J^-1 M J^-T |V| (or J^T M J |V| / det²). For curved tets the same is done per quadrature point.
use super::curlcurl::{curved_rule, displacement_gradient, tet_dof_ijk};
use crate::compiled::ccbf::{_eval_curl_f_3d, _eval_f_3d, parse_dofcode};
use crate::mth::complex::{mat3_at, matinv, CM3};
use crate::mth::csc_cast::Idx;
use crate::mth::float::{det3, inv3, M3};
use crate::mth::quadrature::keast;
use crate::SyncPtr;
use ndarray::{Array2, ArrayView2, ArrayView3};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

/// Tets per block of the coloring. Fixed, since the order of summation depends on it.
const BLOCK: usize = 64;
/// Columns per task of the pattern.
const COLUMNS: usize = 2048;
/// Columns longer than this are searched instead of scanned (the dense block of a wave port).
const LONG_COLUMN: usize = 256;

// ---------------------------------------------------------------------------
//                                  PATTERN
// ---------------------------------------------------------------------------

/// The sorted CSC pattern (column pointers, row indices) in which all DoFs of every clique are coupled.
/// The cliques are the columns tetids of tet_to_field and the slices offsets[k]..offsets[k+1] of extra.
pub fn clique_pattern<I: Idx>(
    n: usize,
    tet_to_field: &ArrayView2<i64>,
    tetids: &[i64],
    extra: &[i64],
    offsets: &[i64],
) -> Result<(Vec<usize>, Vec<I>), String> {
    let (ndof, ntet) = (tet_to_field.nrows(), tetids.len());
    if tetids.iter().any(|&t| t < 0 || t as usize >= tet_to_field.ncols()) {
        return Err("A tet index is out of range.".into());
    }
    if offsets.first() != Some(&0)
        || offsets.windows(2).any(|w| w[1] < w[0])
        || *offsets.last().unwrap() as usize != extra.len()
    {
        return Err("The clique offsets do not match the DoFs.".into());
    }
    let valid = |d: i64| d >= 0 && (d as usize) < n;
    // The DoFs of all tets, tet by tet
    let mut dofs = vec![0u32; ndof * ntet];
    if n > u32::MAX as usize {
        return Err(format!("{n} degrees of freedom are too many."));
    }
    let ok = dofs
        .par_chunks_mut(ndof.max(1))
        .zip(tetids.par_iter())
        .map(|(out, &t)| {
            let mut good = true;
            for (k, o) in out.iter_mut().enumerate() {
                let d = tet_to_field[[k, t as usize]];
                good &= valid(d);
                *o = d as u32;
            }
            good
        })
        .reduce(|| true, |a, b| a && b);
    if !ok || extra.iter().any(|&d| !valid(d)) {
        return Err("A DoF index is out of range.".into());
    }

    // The cliques of every DoF: ids below ntet are tets
    let mut start = vec![0usize; n + 1];
    dofs.iter().for_each(|&d| start[d as usize + 1] += 1);
    extra.iter().for_each(|&d| start[d as usize + 1] += 1);
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut next = start[..n].to_vec();
    let mut cliques = vec![0usize; start[n]];
    let mut put = |d: usize, k: usize| {
        cliques[next[d]] = k;
        next[d] += 1;
    };
    for (k, tet) in dofs.chunks(ndof.max(1)).enumerate() {
        tet.iter().for_each(|&d| put(d as usize, k));
    }
    for (k, w) in offsets.windows(2).enumerate() {
        extra[w[0] as usize..w[1] as usize].iter().for_each(|&d| put(d as usize, ntet + k));
    }
    drop(next);

    let parts: Vec<(Vec<usize>, Vec<I>)> = (0..n.div_ceil(COLUMNS))
        .into_par_iter()
        .map_init(
            || vec![u32::MAX; n],
            |seen, part| {
                let (mut lengths, mut rows): (Vec<usize>, Vec<I>) = (Vec::with_capacity(COLUMNS), Vec::with_capacity(64 * COLUMNS));
                for c in part * COLUMNS..((part + 1) * COLUMNS).min(n) {
                    let first = rows.len();
                    let mut add = |d: usize| {
                        if seen[d] != c as u32 {
                            seen[d] = c as u32;
                            rows.push(I::from_usize(d));
                        }
                    };
                    for &k in &cliques[start[c]..start[c + 1]] {
                        if k < ntet {
                            dofs[k * ndof..(k + 1) * ndof].iter().for_each(|&d| add(d as usize));
                        } else {
                            let k = k - ntet;
                            extra[offsets[k] as usize..offsets[k + 1] as usize].iter().for_each(|&d| add(d as usize));
                        }
                    }
                    rows[first..].sort_unstable();
                    lengths.push(rows.len() - first);
                }
                (lengths, rows)
            },
        )
        .collect();

    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0usize);
    let mut total = 0;
    for l in parts.iter().flat_map(|p| p.0.iter()) {
        total += l;
        indptr.push(total);
    }
    let mut indices = vec![I::default(); total];
    let mut slices = Vec::with_capacity(parts.len());
    let mut rest = indices.as_mut_slice();
    for (_, rows) in &parts {
        let (a, b) = rest.split_at_mut(rows.len());
        slices.push(a);
        rest = b;
    }
    slices.into_par_iter().zip(parts.par_iter()).for_each(|(out, (_, rows))| out.copy_from_slice(rows));
    Ok((indptr, indices))
}

// ---------------------------------------------------------------------------
//                              REFERENCE ELEMENTS
// ---------------------------------------------------------------------------

/// Position of (i, j) with i <= j in the packed upper triangle.
#[inline(always)]
fn packed(i: usize, j: usize) -> usize {
    j * (j + 1) / 2 + i
}

/// How the edges and faces of a tet lie on its vertices, with the sign of its orientation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Orientation {
    pub edges: [[u8; 2]; 6],
    pub faces: [[u8; 3]; 4],
    pub negative: bool,
}

/// The connectivity of the tets with their edges and faces.
pub(super) struct Topology<'a> {
    pub nodes: ArrayView2<'a, f64>,
    pub tets: ArrayView2<'a, i64>,
    pub edges: ArrayView2<'a, i64>,
    pub tris: ArrayView2<'a, i64>,
    pub tet_to_edge: ArrayView2<'a, i64>,
    pub tet_to_tri: ArrayView2<'a, i64>,
}

impl Topology<'_> {
    /// J with the edge vectors from vertex 0 as columns.
    pub fn jacobian(&self, t: usize) -> M3 {
        let v: [usize; 4] = std::array::from_fn(|k| self.tets[[k, t]] as usize);
        std::array::from_fn(|r| std::array::from_fn(|c| self.nodes[[r, v[c + 1]]] - self.nodes[[r, v[0]]]))
    }

    pub fn orientation(&self, t: usize) -> Orientation {
        let v: [i64; 4] = std::array::from_fn(|k| self.tets[[k, t]]);
        let local = |g: i64| v.iter().position(|&x| x == g).unwrap_or(0) as u8;
        Orientation {
            edges: std::array::from_fn(|e| std::array::from_fn(|r| local(self.edges[[r, self.tet_to_edge[[e, t]] as usize]]))),
            faces: std::array::from_fn(|f| std::array::from_fn(|r| local(self.tris[[r, self.tet_to_tri[[f, t]] as usize]]))),
            negative: det3(&self.jacobian(t)) < 0.0,
        }
    }
}

/// The different orientations, sorted.
pub(super) fn unique_orientations(orientations: &[Orientation]) -> Vec<Orientation> {
    let mut unique = orientations
        .par_chunks(4096)
        .flat_map_iter(|c| {
            let mut u = c.to_vec();
            u.sort_unstable();
            u.dedup();
            u
        })
        .collect::<Vec<_>>();
    unique.sort_unstable();
    unique.dedup();
    unique
}

/// The values and curls of the basis functions of the reference tet at the points of a quadrature rule.
struct Samples {
    weights: Vec<f64>,
    lam: Vec<[f64; 4]>,
    /// per point, per component: the values of all functions
    value: Vec<[Vec<f64>; 3]>,
    curl: Vec<[Vec<f64>; 3]>,
}

impl Samples {
    fn new(o: &Orientation, rule: usize, codes: &[i64]) -> Self {
        let (typearry, indexarry) = parse_dofcode(codes);
        let dpts = keast(rule);
        let n = dpts.ncols();
        // λ = (1-x-y-z, x, y, z). The basis functions are evaluated with -λ in a tet of negative orientation.
        let s = if o.negative { -1.0 } else { 1.0 };
        let coeff = Array2::from_shape_fn((4, 4), |(r, m)| {
            s * match (r, m) {
                (0, 0) => 1.0,
                (_, 0) => -1.0,
                _ if r == m => 1.0,
                _ => 0.0,
            }
        });
        let coords = Array2::from_shape_fn((3, n), |(r, q)| dpts[[r + 2, q]]);
        let edges = Array2::from_shape_fn((2, 6), |(r, e)| o.edges[e][r] as i64);
        let faces = Array2::from_shape_fn((3, 4), |(r, f)| o.faces[f][r] as i64);
        let empty = || (0..n).map(|_| std::array::from_fn(|_| vec![0.0; codes.len()])).collect::<Vec<[Vec<f64>; 3]>>();
        let (mut value, mut curl) = (empty(), empty());
        let mut f = Array2::<c64>::zeros((3, n));
        for (d, &code) in codes.iter().enumerate() {
            let (i, j, k) = tet_dof_ijk(typearry[d], indexarry[d], &edges, &faces);
            _eval_f_3d(&coeff.view(), &coords.view(), i, j, k, code, &mut f.view_mut());
            (0..n).for_each(|q| (0..3).for_each(|r| value[q][r][d] = f[[r, q]].re));
            _eval_curl_f_3d(&coeff.view(), &coords.view(), i, j, k, code, &mut f.view_mut());
            (0..n).for_each(|q| (0..3).for_each(|r| curl[q][r][d] = f[[r, q]].re));
        }
        Samples {
            weights: dpts.row(0).to_vec(),
            lam: (0..n).map(|q| std::array::from_fn(|i| dpts[[1 + i, q]])).collect(),
            value,
            curl,
        }
    }

    /// ∫ f_i[b] f_j[a] for i <= j (packed), for the 9 pairs (a, b).
    fn products(&self, f: &[[Vec<f64>; 3]]) -> [Vec<f64>; 9] {
        let nd = f[0][0].len();
        std::array::from_fn(|ab| {
            let mut out = vec![0.0; nd * (nd + 1) / 2];
            for (w, v) in self.weights.iter().zip(f) {
                for j in 0..nd {
                    for i in 0..=j {
                        out[packed(i, j)] += w * v[ab % 3][i] * v[ab / 3][j];
                    }
                }
            }
            out
        })
    }
}

/// The integrals of the products of reference functions: for the 9 entries of a general tensor, and for the 6 of a
/// symmetric one in the order xx yy zz xy xz yz.
struct Integrals {
    general: [Vec<f64>; 9],
    symmetric: [Vec<f64>; 6],
}

const SYMMETRIC: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

impl Integrals {
    fn new(general: [Vec<f64>; 9]) -> Self {
        let symmetric = SYMMETRIC.map(|(a, b)| {
            let (x, y) = (&general[3 * a + b], &general[3 * b + a]);
            if a == b { x.clone() } else { x.iter().zip(y).map(|(p, q)| p + q).collect() }
        });
        Integrals { general, symmetric }
    }

    /// The packed element matrix of a constant tensor.
    fn contract(&self, m: &M3, symmetric: bool, out: &mut [f64]) {
        let n = out.len();
        if symmetric {
            let [t0, t1, t2, t3, t4, t5] = std::array::from_fn(|k| &self.symmetric[k][..n]);
            let [c0, c1, c2, c3, c4, c5] = SYMMETRIC.map(|(a, b)| m[a][b]);
            for p in 0..n {
                out[p] = c0 * t0[p] + c1 * t1[p] + c2 * t2[p] + c3 * t3[p] + c4 * t4[p] + c5 * t5[p];
            }
        } else {
            out.fill(0.0);
            for (ab, t) in self.general.iter().enumerate() {
                let c = m[ab / 3][ab % 3];
                out.iter_mut().zip(t).for_each(|(o, t)| *o += c * t);
            }
        }
    }
}

struct Reference {
    value: Integrals,
    curl: Integrals,
    /// The samples of the rules for curved tets (6, 7 and 8), if there are any
    curved: Vec<Samples>,
}

// ---------------------------------------------------------------------------
//                              ELEMENT MATRICES
// ---------------------------------------------------------------------------

/// A material tensor as its real and imaginary part (None if zero).
struct Tensor {
    re: M3,
    im: Option<M3>,
    symmetric: bool,
}

impl Tensor {
    fn new(m: &CM3) -> Self {
        let im = m.map(|r| r.map(|v| v.im));
        Tensor {
            re: m.map(|r| r.map(|v| v.re)),
            im: im.iter().flatten().any(|&v| v != 0.0).then_some(im),
            symmetric: (0..3).all(|a| (0..a).all(|b| m[a][b] == m[b][a])),
        }
    }

    /// scale * Qᵀ M Q
    fn transformed(&self, q: &M3, scale: f64) -> Tensor {
        let f = |m: &M3| -> M3 {
            let mq: M3 = std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| m[r][k] * q[k][c]).sum()));
            let mut t: M3 = std::array::from_fn(|r| std::array::from_fn(|c| scale * (0..3).map(|k| q[k][r] * mq[k][c]).sum::<f64>()));
            if self.symmetric {
                // Equal to the last bit
                (0..3).for_each(|a| (0..a).for_each(|b| t[a][b] = t[b][a]));
            }
            t
        };
        Tensor { re: f(&self.re), im: self.im.as_ref().map(f), symmetric: self.symmetric }
    }
}

/// A packed element matrix.
struct Element {
    re: Vec<f64>,
    im: Vec<f64>,
    complex: bool,
}

impl Element {
    fn new(np: usize) -> Self {
        Element { re: vec![0.0; np], im: vec![0.0; np], complex: false }
    }

    fn straight(&mut self, integrals: &Integrals, m: &Tensor) {
        integrals.contract(&m.re, m.symmetric, &mut self.re);
        self.complex = m.im.is_some();
        if let Some(im) = &m.im {
            integrals.contract(im, m.symmetric, &mut self.im);
        }
    }

    fn clear(&mut self, complex: bool) {
        self.complex = complex;
        self.re.fill(0.0);
        if complex {
            self.im.fill(0.0);
        }
    }

    /// Adds the contribution of one quadrature point with the functions f and the tensor m.
    fn add_point(&mut self, f: &[Vec<f64>; 3], m: &Tensor) {
        let nd = f[0].len();
        let add = |t: &M3, out: &mut [f64]| {
            for j in 0..nd {
                let y: [f64; 3] = std::array::from_fn(|b| t[0][b] * f[0][j] + t[1][b] * f[1][j] + t[2][b] * f[2][j]);
                let p = packed(0, j);
                let (f0, f1, f2, o) = (&f[0][..=j], &f[1][..=j], &f[2][..=j], &mut out[p..=p + j]);
                for i in 0..=j {
                    o[i] += y[0] * f0[i] + y[1] * f1[i] + y[2] * f2[i];
                }
            }
        };
        add(&m.re, &mut self.re);
        if let Some(im) = &m.im {
            add(im, &mut self.im);
        }
    }
}

// ---------------------------------------------------------------------------
//                                  ASSEMBLY
// ---------------------------------------------------------------------------

/// The mesh, the basis and the pattern of an assembly.
pub(super) struct Assembly<'a, I> {
    pub mesh: Topology<'a>,
    pub tet_to_field: ArrayView2<'a, i64>,
    pub tetids: &'a [i64],
    pub codes: &'a [i64],
    pub curved: Option<(&'a [i64], ArrayView3<'a, f64>)>,
    pub indptr: &'a [I],
    pub indices: &'a [I],
}

/// One matrix to assemble: its material tensors (3, 3, n_tets) and the data array it is added to.
pub struct Target<'a> {
    pub material: ArrayView3<'a, c64>,
    pub data: &'a mut [c64],
}

/// The tets along a space filling curve (Morton order of their centers). The tets of a mesh have no spatial order,
/// and blocks of tets that lie all over the mesh share DoFs with most other blocks.
pub(super) fn spatial_order(nodes: &ArrayView2<f64>, tets: &ArrayView2<i64>, tetids: &[i64]) -> Vec<i64> {
    let center = |t: i64| -> [f64; 3] {
        std::array::from_fn(|r| (0..4).map(|k| nodes[[r, tets[[k, t as usize]] as usize]]).sum::<f64>() / 4.0)
    };
    let (low, high) = tetids
        .par_iter()
        .map(|&t| (center(t), center(t)))
        .reduce(
            || ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            |a, b| (std::array::from_fn(|r| a.0[r].min(b.0[r])), std::array::from_fn(|r| a.1[r].max(b.1[r]))),
        );
    let size = (0..3).map(|r| high[r] - low[r]).fold(f64::MIN_POSITIVE, f64::max);
    // Ties are broken by the index, so the order is unique
    let mut keys: Vec<(u64, i64)> = tetids
        .par_iter()
        .map(|&t| {
            let x = center(t);
            let cell: [u64; 3] = std::array::from_fn(|r| ((x[r] - low[r]) / size * 1048575.0) as u64);
            ((0..20).map(|b| (0..3).map(|r| (cell[r] >> b & 1) << (3 * b + r)).sum::<u64>()).sum(), t)
        })
        .collect();
    keys.par_sort_unstable();
    keys.into_iter().map(|k| k.1).collect()
}

/// Groups the blocks of tets by color: no two blocks of a color share a DoF.
fn color_blocks(tet_to_field: &ArrayView2<i64>, tetids: &[i64], n: usize) -> Vec<Vec<usize>> {
    let nblock = tetids.len().div_ceil(BLOCK);
    let ndof = tet_to_field.nrows();
    let mut used = vec![0u128; n];
    let mut colors: Vec<Vec<usize>> = Vec::new();
    // A block that touches DoFs of all 128 colors is assembled on its own
    let mut alone: Vec<Vec<usize>> = Vec::new();
    for b in 0..nblock {
        let tets = &tetids[b * BLOCK..((b + 1) * BLOCK).min(tetids.len())];
        let mut taken = 0u128;
        for k in 0..ndof {
            let row = tet_to_field.row(k);
            tets.iter().for_each(|&t| taken |= used[row[t as usize] as usize]);
        }
        let color = (!taken).trailing_zeros() as usize;
        if color >= 128 {
            alone.push(vec![b]);
            continue;
        }
        for k in 0..ndof {
            let row = tet_to_field.row(k);
            tets.iter().for_each(|&t| used[row[t as usize] as usize] |= 1u128 << color);
        }
        if color == colors.len() {
            colors.push(Vec::new());
        }
        colors[color].push(b);
    }
    colors.extend(alone);
    colors
}

/// Buffers of one thread.
struct Scratch {
    stiff: Element,
    mass: Element,
    /// local DoFs by ascending global DoF, and these global DoFs
    order: Vec<usize>,
    rows: Vec<usize>,
    /// per edge and face: the positions of the rows in the last column of a DoF on it
    guess: Vec<Vec<u32>>,
}

/// Finds the positions of the ascending rows in the sorted column. False if one is missing.
fn locate<I: Idx>(column: &[I], rows: &[usize], at: &mut Vec<u32>) -> bool {
    // The columns of the DoFs on one edge or face usually have the same rows
    if at.len() == rows.len() && at.iter().zip(rows).all(|(&p, &r)| column.get(p as usize).is_some_and(|c| c.to_usize() == r)) {
        return true;
    }
    at.clear();
    let mut p = 0;
    for &r in rows {
        if column.len() > LONG_COLUMN {
            p += column[p..].partition_point(|c| c.to_usize() < r);
        } else {
            while p < column.len() && column[p].to_usize() < r {
                p += 1;
            }
        }
        if p >= column.len() || column[p].to_usize() != r {
            at.clear();
            return false;
        }
        at.push(p as u32);
    }
    true
}

impl<I: Idx> Assembly<'_, I> {
    fn check(&self, targets: [&Option<Target>; 2]) -> Result<(), String> {
        let (n, nt) = (self.indptr.len().wrapping_sub(1), self.mesh.tets.ncols());
        let nnz = self.indptr.last().map_or(0, |v| v.to_usize());
        if self.indptr.is_empty()
            || self.indptr[0].to_usize() != 0
            || self.indptr.par_windows(2).any(|w| w[1] < w[0])
            || self.indices.len() != nnz
            || targets.iter().any(|t| t.as_ref().is_some_and(|t| t.data.len() != nnz || t.material.dim() != (3, 3, nt)))
        {
            return Err("The data, pattern and material arrays do not match.".into());
        }
        if self.tet_to_field.dim() != (self.codes.len(), nt)
            || self.tetids.par_iter().any(|&t| t < 0 || t as usize >= nt)
            || self.tet_to_field.axis_iter(ndarray::Axis(0)).into_par_iter().any(|r| r.iter().any(|&d| d < 0 || d as usize >= n))
        {
            return Err("A tet or DoF index is out of range.".into());
        }
        // A tet that is listed twice would be added twice
        let mut seen = vec![false; nt];
        if self.tetids.iter().any(|&t| std::mem::replace(&mut seen[t as usize], true)) {
            return Err("A tet is listed twice.".into());
        }
        Ok(())
    }

    /// Computes the element matrices of tet t that are asked for.
    fn elements(&self, t: usize, o: &Orientation, reference: &Reference, stiff: Option<&CM3>, mass: Option<&CM3>, s: &mut Scratch) {
        let j = self.mesh.jacobian(t);
        let det = det3(&j);
        let volume = det.abs() / 6.0;
        let inverse_t = |m: &M3| -> M3 {
            let i = inv3(m);
            std::array::from_fn(|r| std::array::from_fn(|c| i[c][r]))
        };
        let (stiff, mass) = (stiff.map(Tensor::new), mass.map(Tensor::new));
        let position = self.curved.as_ref().and_then(|(ids, d)| Some((ids.binary_search(&(t as i64)).ok()?, d)));
        let Some((c, d)) = position else {
            if let Some(m) = &stiff {
                s.stiff.straight(&reference.curl, &m.transformed(&j, volume / (det * det)));
            }
            if let Some(m) = &mass {
                s.mass.straight(&reference.value, &m.transformed(&inverse_t(&j), volume));
            }
            return;
        };
        // The displacements are functions of λ, with their gradients in the reference tet F = J + ∂u/∂ξ
        let disp: [[f64; 3]; 6] = std::array::from_fn(|e| std::array::from_fn(|r| d[[c, e, r]]));
        let ends = o.edges.map(|e| (e[0] as usize, e[1] as usize));
        let grads = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let jinv = inv3(&j);
        let distortion = (0..4)
            .map(|k| {
                let g = displacement_gradient(&disp, &ends, &grads, &std::array::from_fn::<f64, 4, _>(|i| (i == k) as u8 as f64));
                (0..3)
                    .flat_map(|r| (0..3).map(move |c| (r, c)))
                    .map(|(r, c)| (0..3).map(|k| g[r][k] * jinv[k][c]).sum::<f64>().powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0.0, f64::max);
        let samples = &reference.curved[curved_rule(distortion) - CURVED_RULES[0]];
        s.stiff.clear(stiff.as_ref().is_some_and(|m| m.im.is_some()));
        s.mass.clear(mass.as_ref().is_some_and(|m| m.im.is_some()));
        for (q, w) in samples.weights.iter().enumerate() {
            let mut f = displacement_gradient(&disp, &ends, &grads, &samples.lam[q]);
            (0..3).for_each(|r| (0..3).for_each(|c| f[r][c] += j[r][c]));
            let det = det3(&f);
            let scale = w * det.abs() / 6.0;
            if let Some(m) = &stiff {
                s.stiff.add_point(&samples.curl[q], &m.transformed(&f, scale / (det * det)));
            }
            if let Some(m) = &mass {
                s.mass.add_point(&samples.value[q], &m.transformed(&inverse_t(&f), scale));
            }
        }
    }

    /// Adds the stiffness matrix with the inverse of the tensors of stiff, and the mass matrix with those of mass.
    pub fn run<'t>(&self, stiff: Option<Target<'t>>, mass: Option<Target<'t>>) -> Result<(), String> {
        self.check([&stiff, &mass])?;
        let n = self.indptr.len() - 1;
        let nd = self.codes.len();
        let np = nd * (nd + 1) / 2;

        let tetids = spatial_order(&self.mesh.nodes, &self.mesh.tets, self.tetids);
        let orientations: Vec<Orientation> = tetids.par_iter().map(|&t| self.mesh.orientation(t as usize)).collect();
        let unique = unique_orientations(&orientations);
        let has_curved = self.curved.as_ref().is_some_and(|(ids, _)| !ids.is_empty());
        let references: Vec<Reference> = unique
            .par_iter()
            .map(|o| {
                let s = Samples::new(o, 5, self.codes);
                Reference {
                    value: Integrals::new(s.products(&s.value)),
                    curl: Integrals::new(s.products(&s.curl)),
                    curved: if has_curved { CURVED_RULES.map(|r| Samples::new(o, r, self.codes)).into() } else { Vec::new() },
                }
            })
            .collect();

        // The entity (edge or face) of every local DoF
        let (typearry, indexarry) = parse_dofcode(self.codes);
        let entity: Vec<usize> = (0..nd).map(|d| if typearry[d] == 0 { indexarry[d] as usize } else { 6 + indexarry[d] as usize }).collect();
        let position: Vec<usize> = (0..nd * nd).map(|k| packed((k / nd).min(k % nd), (k / nd).max(k % nd))).collect();

        let split = |t: Option<Target<'t>>| t.map(|t| (t.material, SyncPtr(t.data.as_mut_ptr())));
        let (stiff, mass) = (split(stiff), split(mass));
        let missing = AtomicBool::new(false);
        let add_tet = |k: usize, s: &mut Scratch| {
            let t = tetids[k] as usize;
            let o = &orientations[k];
            let reference = &references[unique.binary_search(o).unwrap()];
            let urinv = stiff.as_ref().map(|(m, _)| matinv(&mat3_at(&m.view(), t)));
            let er = mass.as_ref().map(|(m, _)| mat3_at(&m.view(), t));
            self.elements(t, o, reference, urinv.as_ref(), er.as_ref(), s);

            let Scratch { stiff: es, mass: em, order, rows, guess } = s;
            let global = |d: usize| self.tet_to_field[[d, t]] as usize;
            order.sort_unstable_by_key(|&d| global(d));
            rows.clear();
            rows.extend(order.iter().map(|&d| global(d)));
            guess.iter_mut().for_each(|g| g.clear());
            for d in 0..nd {
                let c = global(d);
                let (a, b) = (self.indptr[c].to_usize(), self.indptr[c + 1].to_usize());
                let at = &mut guess[entity[d]];
                if !locate(&self.indices[a..b], rows, at) {
                    missing.store(true, Ordering::Relaxed);
                    return;
                }
                let place = &position[d * nd..(d + 1) * nd];
                for (target, e) in [(&stiff, &*es), (&mass, &*em)] {
                    let Some((_, data)) = target else { continue };
                    // Safety: a + p < b <= nnz, and no other block of this color has a DoF in column c.
                    if e.complex {
                        for (&p, &i) in at.iter().zip(order.iter()) {
                            unsafe { data.add_assign(a + p as usize, c64::new(e.re[place[i]], e.im[place[i]])) };
                        }
                    } else {
                        for (&p, &i) in at.iter().zip(order.iter()) {
                            unsafe { (*data.at(a + p as usize)).re += e.re[place[i]] };
                        }
                    }
                }
            }
        };
        let scratch = || Scratch {
            stiff: Element::new(np),
            mass: Element::new(np),
            order: (0..nd).collect(),
            rows: Vec::with_capacity(nd),
            guess: vec![Vec::with_capacity(nd); 10],
        };
        for blocks in color_blocks(&self.tet_to_field, &tetids, n) {
            blocks.par_iter().for_each_init(scratch, |s, &b| {
                for k in b * BLOCK..((b + 1) * BLOCK).min(tetids.len()) {
                    add_tet(k, s);
                }
            });
            if missing.load(Ordering::Relaxed) {
                return Err("An element couples DoFs that are not coupled in the sparsity pattern.".into());
            }
        }
        Ok(())
    }
}

/// The rules that curved_rule can return.
const CURVED_RULES: [usize; 3] = [6, 7, 8];

// ---------------------------------------------------------------------------
//                                   PYTHON
// ---------------------------------------------------------------------------

fn contiguous<'a, T: numpy::Element>(a: &'a PyReadonlyArray1<T>) -> PyResult<&'a [T]> {
    a.as_slice().map_err(|_| PyValueError::new_err("The arrays must be contiguous."))
}

/// clique_pattern(n, tet_to_field, tetids, extra, offsets) -> (indptr, indices), int32 if all fits, else int64.
#[pyfunction]
#[pyo3(name = "clique_pattern")]
fn py_clique_pattern(
    py: Python<'_>,
    n: usize,
    tet_to_field: PyReadonlyArray2<i64>,
    tetids: PyReadonlyArray1<i64>,
    extra: PyReadonlyArray1<i64>,
    offsets: PyReadonlyArray1<i64>,
) -> PyResult<PyObject> {
    let (t2f, ids, ex, of) = (tet_to_field.as_array(), contiguous(&tetids)?, contiguous(&extra)?, contiguous(&offsets)?);
    if n >= i32::MAX as usize {
        return Err(PyValueError::new_err(format!("{n} degrees of freedom: DoFs are indexed with int32 (at most 2^31 - 1).")));
    }
    let (indptr, indices) = py
        .allow_threads(|| crate::pool::install(|| clique_pattern::<i32>(n, &t2f, ids, ex, of)))
        .map_err(PyValueError::new_err)?;
    if indices.len() < i32::MAX as usize {
        let indptr: Vec<i32> = indptr.into_iter().map(|v| v as i32).collect();
        Ok((indptr.into_pyarray_bound(py), indices.into_pyarray_bound(py)).into_py(py))
    } else {
        let indptr: Vec<i64> = indptr.into_iter().map(|v| v as i64).collect();
        let indices: Vec<i64> = indices.into_iter().map(|v| v as i64).collect();
        Ok((indptr.into_pyarray_bound(py), indices.into_pyarray_bound(py)).into_py(py))
    }
}

/// assemble_volume(...): adds the curl-curl matrix with μr⁻¹ to stiff and the mass matrix with εr to mass, in place.
///
/// stiff and mass are complex data arrays of the CSC pattern (indptr, indices), or None to skip that matrix.
/// Raises ValueError if an entry is not part of the pattern.
#[pyfunction]
#[pyo3(name = "assemble_volume", signature = (nodes, tets, tris, edges, tet_to_field, tet_to_edge, tet_to_tri, tetids, dofcodes, indptr, indices, ur, stiff, er, mass, curved_tets = None, curved_displacements = None))]
fn py_assemble_volume<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<'py, f64>,
    tets: PyReadonlyArray2<'py, i64>,
    tris: PyReadonlyArray2<'py, i64>,
    edges: PyReadonlyArray2<'py, i64>,
    tet_to_field: PyReadonlyArray2<'py, i64>,
    tet_to_edge: PyReadonlyArray2<'py, i64>,
    tet_to_tri: PyReadonlyArray2<'py, i64>,
    tetids: PyReadonlyArray1<'py, i64>,
    dofcodes: PyReadonlyArray1<'py, i64>,
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    ur: PyReadonlyArray3<'py, c64>,
    mut stiff: Option<PyReadwriteArray1<'py, c64>>,
    er: PyReadonlyArray3<'py, c64>,
    mut mass: Option<PyReadwriteArray1<'py, c64>>,
    curved_tets: Option<PyReadonlyArray1<'py, i64>>,
    curved_displacements: Option<PyReadonlyArray3<'py, f64>>,
) -> PyResult<()> {
    let curved = match (&curved_tets, &curved_displacements) {
        (Some(t), Some(d)) => {
            let (t, d) = (contiguous(t)?, d.as_array());
            if d.dim() != (t.len(), 6, 3) || t.windows(2).any(|w| w[1] <= w[0]) {
                return Err(PyValueError::new_err("The curved tets must be sorted, with (n, 6, 3) displacements."));
            }
            Some((t, d))
        }
        _ => None,
    };
    let not_contiguous = || PyValueError::new_err("The data arrays must be contiguous.");
    let s = stiff.as_mut().map(|a| a.as_slice_mut()).transpose().map_err(|_| not_contiguous())?;
    let m = mass.as_mut().map(|a| a.as_slice_mut()).transpose().map_err(|_| not_contiguous())?;
    macro_rules! run {
        ($t:ty) => {{
            let (ip, ix): (PyReadonlyArray1<$t>, PyReadonlyArray1<$t>) = (indptr.extract()?, indices.extract()?);
            let assembly = Assembly::<$t> {
                mesh: Topology {
                    nodes: nodes.as_array(),
                    tets: tets.as_array(),
                    edges: edges.as_array(),
                    tris: tris.as_array(),
                    tet_to_edge: tet_to_edge.as_array(),
                    tet_to_tri: tet_to_tri.as_array(),
                },
                tet_to_field: tet_to_field.as_array(),
                tetids: contiguous(&tetids)?,
                codes: contiguous(&dofcodes)?,
                curved,
                indptr: contiguous(&ip)?,
                indices: contiguous(&ix)?,
            };
            let (stiff, mass) =
                (s.map(|data| Target { material: ur.as_array(), data }), m.map(|data| Target { material: er.as_array(), data }));
            py.allow_threads(|| crate::pool::install(|| assembly.run(stiff, mass)))
        }};
    }
    let result = if indices.downcast::<PyArray1<i32>>().is_ok() { run!(i32) } else { run!(i64) };
    result.map_err(PyValueError::new_err)
}

/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_clique_pattern, m)?)?;
    m.add_function(wrap_pyfunction!(py_assemble_volume, m)?)?;
    Ok(())
}
