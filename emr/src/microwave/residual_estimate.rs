// [Written by Claude]
//! Error estimate for adaptive mesh refinement: what the next higher functions of the elements would add to a solution.
//!
//! The solution E fulfils Maxwell's equations only for the test functions of its elements. For a function ψ or v that is
//! not among them, a residual is left over,
//!
//!     charge   R(ψ) = -∫ ε E·∇ψ,        current   R(v) = ∫ μ⁻¹ ∇×E·∇×v - k0² ε E·v,
//!
//! and the energy of the error field that one function takes out is ½ |R(ψ)|² / a(ψ, ψ), with a the energy of the function
//! itself. The estimate adds these energies for the functions of the next order, each on all tetrahedra on which it lives
//! (Deuflhard, Leinen and Yserentant 1989, for edge elements Beck, Hiptmair, Hoppe and Wohlmuth 2000):
//!
//! - potentials for the charge: one function per edge, one or two per face and λ1 λ2 λ3 λ4,
//! - vector potentials for the current: λa λb λc times a vector for every face and λ1 λ2 λ3 λ4 times a vector.
//!
//! No length has to be chosen and no jump to be divided between two tetrahedra, so the flat tetrahedra of a thin substrate
//! count as they are. Every tetrahedron gets the energy that the functions have in it, the electric and the magnetic part
//! on their own. Where the error comes from the fields at metal edges, both find the same share of the true error within
//! 40 % (first order elements: within a factor of 2); for smooth fields, as in an empty waveguide, they differ more.
//!
//! The material tensors enter in full. With a scalar ε and μ the residual of a perfectly matched layer, whose tensors
//! are stretched, is the largest of the whole model.
//!
//! The field of the Nedelec elements up to the second order is a quadratic polynomial at most. It is evaluated at the four
//! corners and the six edge midpoints, all integrals that follow from these ten values are exact.
use crate::compiled::ccbf::{_eval_f_3d, parse_dofcode};
use crate::constants::EPS0;
use crate::mth::complex::{mat3_at, matinv, C3, CM3};
use crate::mth::float::tet_coefficients;
use crate::mth::index::{col, gather_cols, local_mapping};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

const ZERO: c64 = c64::new(0.0, 0.0);
/// The corners at the ends of the six edges. The edge midpoints follow the four corners in this order.
const ENDS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
/// The corners of the four faces, face f lies opposite to corner f.
const FACE: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
type M3 = [[f64; 3]; 3];

/// A polynomial in the barycentric coordinates: factors and exponents.
#[derive(Clone)]
struct Poly(Vec<(f64, [u32; 4])>);

impl Poly {
    fn one(factor: f64) -> Poly {
        Poly(vec![(factor, [0; 4])])
    }
    fn lambda(v: usize) -> Poly {
        let mut e = [0; 4];
        e[v] = 1;
        Poly(vec![(1.0, e)])
    }
    fn times(&self, o: &Poly) -> Poly {
        let pair = |a: &(f64, [u32; 4]), b: &(f64, [u32; 4])| (a.0 * b.0, [0, 1, 2, 3].map(|i| a.1[i] + b.1[i]));
        Poly(self.0.iter().flat_map(|a| o.0.iter().map(move |b| pair(a, b))).collect())
    }
    fn plus(&self, factor: f64, o: &Poly) -> Poly {
        Poly(self.0.iter().copied().chain(o.0.iter().map(|t| (factor * t.0, t.1))).collect())
    }
    fn diff(&self, v: usize) -> Poly {
        let lower = |t: &(f64, [u32; 4])| {
            let mut e = t.1;
            e[v] -= 1;
            (t.0 * t.1[v] as f64, e)
        };
        Poly(self.0.iter().filter(|t| t.1[v] > 0).map(lower).collect())
    }
    /// The mean over a tet: 3! α! / (|α| + 3)! for every product λ^α.
    fn mean(&self) -> f64 {
        let fact = |n: u32| (1..=n).map(|i| i as f64).product::<f64>();
        let term = |t: &(f64, [u32; 4])| {
            t.0 * 6.0 * t.1.iter().map(|&e| fact(e)).product::<f64>() / fact(t.1.iter().sum::<u32>() + 3)
        };
        self.0.iter().map(term).sum()
    }
}

/// Means over a tet of a function ψ and its derivatives ∂ψ/∂λ_a: with the quadratic functions of the ten points, with
/// those of the corners and with one another.
struct Means {
    grad: [[f64; 4]; 10],
    lin: [[f64; 4]; 4],
    val: [f64; 10],
    pair: [[f64; 4]; 4],
}

impl Means {
    /// For the function p; pair holds the products of its derivatives with those of q.
    fn new(p: &Poly, q: &Poly) -> Means {
        let l = [0, 1, 2, 3].map(Poly::lambda);
        let point = |m: usize| {
            if m < 4 {
                l[m].times(&l[m]).plus(1.0, &l[m].times(&l[m])).plus(-1.0, &l[m])
            } else {
                l[ENDS[m - 4].0].times(&l[ENDS[m - 4].1]).times(&Poly::one(4.0))
            }
        };
        let (dp, dq) = ([0, 1, 2, 3].map(|a| p.diff(a)), [0, 1, 2, 3].map(|a| q.diff(a)));
        Means {
            grad: std::array::from_fn(|m| [0, 1, 2, 3].map(|a| point(m).times(&dp[a]).mean())),
            lin: [0, 1, 2, 3].map(|b| [0, 1, 2, 3].map(|a| l[b].times(&dp[a]).mean())),
            val: std::array::from_fn(|m| point(m).times(p).mean()),
            pair: [0, 1, 2, 3].map(|a| [0, 1, 2, 3].map(|b| dp[a].times(&dq[b]).mean())),
        }
    }
}

/// The functions of the next order on a tet.
struct Functions {
    /// λ1 λ2 λ3 λ4
    inner: Means,
    /// One per edge, of degree 2, 3 or 4. That of degree 3 changes its sign with the direction of the edge.
    edge: [Means; 6],
    /// λa λb λc per face
    face: [Means; 4],
    /// λa λb λc λv per face and corner v of the face, [f][v][w]: derivatives times those of corner w. Only for elements
    /// whose potentials hold λa λb λc already.
    quartic: Option<[[[Means; 3]; 3]; 4]>,
}

impl Functions {
    /// For elements with the gradients of all potentials up to a degree of 1, 2 or 3.
    fn new(degree: usize) -> Functions {
        let l = [0, 1, 2, 3].map(Poly::lambda);
        let square = |p: &Poly| Means::new(p, p);
        let bubble = |f: usize| l[FACE[f][0]].times(&l[FACE[f][1]]).times(&l[FACE[f][2]]);
        let edge = |e: usize| {
            let (a, b) = ENDS[e];
            let d = l[a].plus(-1.0, &l[b]);
            let along = match degree {
                1 => Poly::one(1.0),
                2 => d,
                _ => d.times(&d).times(&Poly::one(5.0)).plus(-1.0, &Poly::one(1.0)),
            };
            square(&l[a].times(&l[b]).times(&along))
        };
        let quartic = |f: usize| {
            [0, 1, 2].map(|v| {
                [0, 1, 2].map(|w| Means::new(&bubble(f).times(&l[FACE[f][v]]), &bubble(f).times(&l[FACE[f][w]])))
            })
        };
        Functions {
            inner: square(&l[0].times(&bubble(0))),
            edge: [0, 1, 2, 3, 4, 5].map(edge),
            face: [0, 1, 2, 3].map(|f| square(&bubble(f))),
            quartic: (degree == 3).then(|| [0, 1, 2, 3].map(quartic)),
        }
    }
}

/// Shape and material of a tet, with the field where it is needed.
struct Tet {
    vol: f64,
    grad: [[f64; 3]; 4],
    /// |ε_ii| and |μ⁻¹_ii|
    eps: [f64; 3],
    nu: [f64; 3],
    /// Order of the global numbers of the corners
    rank: [usize; 4],
}

impl Tet {
    fn new(x: &[[f64; 3]; 4], ids: &[i64; 4], er: &CM3, uinv: &CM3) -> (Tet, Array2<f64>) {
        let (a, b, c, d, v) = tet_coefficients(&x.map(|p| p[0]), &x.map(|p| p[1]), &x.map(|p| p[2]));
        let rows = [a, b, c, d];
        let coeff = Array2::from_shape_fn((4, 4), |(r, m)| rows[r][m] / (6.0 * v));
        let grad = [0, 1, 2, 3].map(|m| [coeff[[1, m]], coeff[[2, m]], coeff[[3, m]]]);
        let rank = ids.map(|i| ids.iter().filter(|&&j| j < i).count());
        let eps = [0, 1, 2].map(|i| er[i][i].norm());
        let nu = [0, 1, 2].map(|i| uinv[i][i].norm());
        (Tet { vol: v.abs(), grad, eps, nu, rank }, coeff)
    }
    /// ∫ ∇p ∇qᵀ
    fn outer(&self, m: &Means) -> M3 {
        let mut s = [[0.0; 3]; 3];
        for (a, row) in m.pair.iter().enumerate() {
            for (b, w) in row.iter().enumerate() {
                for i in 0..3 {
                    for j in 0..3 {
                        s[i][j] += self.vol * w * self.grad[a][i] * self.grad[b][j];
                    }
                }
            }
        }
        s
    }
    /// ∫ ∇p·ε ∇q
    fn electric(&self, m: &Means) -> f64 {
        let s = self.outer(m);
        (0..3).map(|i| self.eps[i] * s[i][i]).sum()
    }
    /// ∫ ∇×(p e_i)·μ⁻¹ ∇×(p e_j)
    fn magnetic(&self, m: &Means) -> M3 {
        let (s, n) = (self.outer(m), self.nu);
        [
            [n[1] * s[2][2] + n[2] * s[1][1], -n[2] * s[0][1], -n[1] * s[0][2]],
            [-n[2] * s[0][1], n[0] * s[2][2] + n[2] * s[0][0], -n[0] * s[1][2]],
            [-n[1] * s[0][2], -n[0] * s[1][2], n[0] * s[1][1] + n[1] * s[0][0]],
        ]
    }
    /// 1, or -1 for the function of an edge that changes its sign (odd) and runs against the global order.
    fn sign(&self, e: usize, odd: bool) -> f64 {
        if !odd || self.rank[ENDS[e].0] < self.rank[ENDS[e].1] {
            1.0
        } else {
            -1.0
        }
    }
    /// The corners of a face (0, 1, 2) in the global order.
    fn order(&self, f: usize) -> [usize; 3] {
        let mut o = [0, 1, 2];
        o.sort_by_key(|&v| self.rank[FACE[f][v]]);
        o
    }
    /// ∫ ∇p·ε ∇q of the two functions λa λb λc (λa - λb) and λa λb λc (λb - λc) of a face.
    fn electric_pair(&self, q: &[[Means; 3]; 3], f: usize) -> [[f64; 2]; 2] {
        let o = self.order(f);
        let s = [0, 1, 2].map(|v| [0, 1, 2].map(|w| self.electric(&q[o[v]][o[w]])));
        let d = |i: usize, j: usize| s[i][j] - s[i + 1][j] - s[i][j + 1] + s[i + 1][j + 1];
        [[d(0, 0), d(0, 1)], [d(1, 0), d(1, 1)]]
    }
}

/// The residual of the functions of a tet on its edges and faces.
struct Residual {
    edge: [c64; 6],
    /// λa λb λc of every face, or its two functions of degree 4
    face: [[c64; 2]; 4],
    current: [C3; 4],
}

/// ε E at the ten points and μ⁻¹ ∇×E at the corners, for the values e of the field at the ten points.
fn fluxes(e: &[C3; 10], grad: &[[f64; 3]; 4], er: &CM3, uinv: &CM3) -> ([C3; 10], [C3; 4]) {
    let times = |m: &CM3, v: &C3| [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
    let h = [0, 1, 2, 3].map(|c| {
        // ∇×E = Σ ∇N × E at corner c
        let mut curl = [ZERO; 3];
        let mut add = |w: f64, v: usize, f: &C3| {
            let g = &grad[v];
            curl[0] += w * (g[1] * f[2] - g[2] * f[1]);
            curl[1] += w * (g[2] * f[0] - g[0] * f[2]);
            curl[2] += w * (g[0] * f[1] - g[1] * f[0]);
        };
        for v in 0..4 {
            add(if v == c { 3.0 } else { -1.0 }, v, &e[v]);
        }
        for (m, &(a, b)) in ENDS.iter().enumerate() {
            if a == c {
                add(4.0, b, &e[4 + m]);
            } else if b == c {
                add(4.0, a, &e[4 + m]);
            }
        }
        times(uinv, &curl)
    });
    (std::array::from_fn(|m| times(er, &e[m])), h)
}

/// The residual of the functions of a tet, and the electric and the magnetic energy |R|² / a of its inner ones.
fn residual(t: &Tet, fun: &Functions, degree: usize, d: &[C3; 10], h: &[C3; 4], k0: f64) -> (Residual, [f64; 2]) {
    // ∇λ_a·ε E at every point
    let flux: [[c64; 4]; 10] = std::array::from_fn(|m| t.grad.map(|g| g[0] * d[m][0] + g[1] * d[m][1] + g[2] * d[m][2]));
    let charge = |f: &Means| {
        let mut r = ZERO;
        for m in 0..10 {
            for a in 0..4 {
                r -= t.vol * f.grad[m][a] * flux[m][a];
            }
        }
        r
    };
    let current = |f: &Means| {
        let mut r = [ZERO; 3];
        for b in 0..4 {
            let g = [0, 1, 2].map(|i| (0..4).map(|a| f.lin[b][a] * t.grad[a][i]).sum::<f64>() * t.vol);
            r[0] += g[1] * h[b][2] - g[2] * h[b][1];
            r[1] += g[2] * h[b][0] - g[0] * h[b][2];
            r[2] += g[0] * h[b][1] - g[1] * h[b][0];
        }
        for m in 0..10 {
            for i in 0..3 {
                r[i] += k0 * k0 * t.vol * f.val[m] * d[m][i];
            }
        }
        r.map(|v| -v)
    };
    let face = |f: usize| match &fun.quartic {
        None => [charge(&fun.face[f]), ZERO],
        Some(q) => {
            let r = t.order(f).map(|v| charge(&q[f][v][v]));
            [r[0] - r[1], r[1] - r[2]]
        }
    };
    let m = t.magnetic(&fun.inner);
    let own = [
        charge(&fun.inner).norm_sqr() / t.electric(&fun.inner),
        form(&m, &solve3(&m, &current(&fun.inner))) / (k0 * k0),
    ];
    let shared = Residual {
        edge: [0, 1, 2, 3, 4, 5].map(|e| charge(&fun.edge[e]) * t.sign(e, degree == 2)),
        face: [0, 1, 2, 3].map(face),
        current: [0, 1, 2, 3].map(|f| current(&fun.face[f])),
    };
    (shared, own)
}

/// x with M x = r for a symmetric positive definite M.
fn solve3(m: &M3, r: &C3) -> C3 {
    let scale = (m[0][0] + m[1][1] + m[2][2]) / 3.0;
    let inv = matinv(&m.map(|row| row.map(|v| c64::new(v / scale, 0.0))));
    [0, 1, 2].map(|i| (inv[i][0] * r[0] + inv[i][1] * r[1] + inv[i][2] * r[2]) / scale)
}

/// x with A x = r, for one function (A[1][1] = 0) or two.
fn solve2(a: &[[f64; 2]; 2], r: &[c64; 2]) -> [c64; 2] {
    if a[1][1] == 0.0 {
        return [r[0] / a[0][0], ZERO];
    }
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    [(a[1][1] * r[0] - a[0][1] * r[1]) / det, (a[0][0] * r[1] - a[1][0] * r[0]) / det]
}

/// xᴴ A x
fn form<const N: usize>(a: &[[f64; N]; N], x: &[c64; N]) -> f64 {
    let mut s = 0.0;
    for i in 0..N {
        for j in 0..N {
            s += a[i][j] * (x[i].conj() * x[j]).re;
        }
    }
    s.max(0.0)
}

/// The functions of an edge or a face, summed over its tets: A and R, later the solution of A x = R.
#[derive(Clone)]
struct Shared<const N: usize> {
    a: [[f64; N]; N],
    r: [c64; N],
}

impl<const N: usize> Shared<N> {
    fn zero() -> Self {
        Shared { a: [[0.0; N]; N], r: [ZERO; N] }
    }
    fn add(&mut self, a: &[[f64; N]; N], r: &[c64; N]) {
        for i in 0..N {
            self.r[i] += r[i];
            for j in 0..N {
                self.a[i][j] += a[i][j];
            }
        }
    }
}

/// The energies of the functions of a tet, with A of every edge and face in it.
struct Local {
    edge: [f64; 6],
    face: [[[f64; 2]; 2]; 4],
    current: [M3; 4],
}

impl Local {
    fn new(t: &Tet, fun: &Functions) -> Local {
        Local {
            edge: [0, 1, 2, 3, 4, 5].map(|e| t.electric(&fun.edge[e])),
            face: [0, 1, 2, 3].map(|f| match &fun.quartic {
                None => [[t.electric(&fun.face[f]), 0.0], [0.0, 0.0]],
                Some(q) => t.electric_pair(&q[f], f),
            }),
            current: [0, 1, 2, 3].map(|f| t.magnetic(&fun.face[f])),
        }
    }
}

/// One active tet: its edges and faces in the order of ENDS and FACE, and what it adds to their functions.
struct Row {
    it: usize,
    edges: [usize; 6],
    faces: [usize; 4],
    res: Residual,
    loc: Local,
    own: [f64; 2],
}

/// The electric and the magnetic energy (J) that the functions would take out of every tet, as (2, n_tets), and its
/// longest edge.
///
/// Tets that are not active (conductors, voids) have no error. fixed: triangles on which the tangential field is given or
/// tied by a boundary condition (conductors, ports, open boundaries); no function lives there. The same holds for every
/// triangle without an active tet on both sides.
#[allow(clippy::too_many_arguments)]
pub fn compute_missing_energy(
    nodes: &ArrayView2<f64>,
    tets: &ArrayView2<i64>,
    tris: &ArrayView2<i64>,
    edges: &ArrayView2<i64>,
    efield: &ArrayView1<c64>,
    edge_lengths: &ArrayView1<f64>,
    tet_to_edge: &ArrayView2<i64>,
    tet_to_tri: &ArrayView2<i64>,
    tet_to_field: &ArrayView2<i64>,
    er: &ArrayView3<c64>,
    ur: &ArrayView3<c64>,
    active: &ArrayView1<bool>,
    fixed: &ArrayView1<i64>,
    k0: f64,
    dofcodes3d: &ArrayView1<i64>,
) -> (Array2<f64>, Array1<f64>) {
    let codes = dofcodes3d.to_vec();
    let (types, indices) = parse_dofcode(&codes);
    // 6 functions per tet: first order, 12 or 20: complete first or mixed second order, 30: complete second order
    let degree = match codes.len() {
        0..=6 => 1,
        7..=20 => 2,
        _ => 3,
    };
    let fun = Functions::new(degree);
    let n = tets.shape()[1];

    // a face is free between two active tets, an edge when all its faces are
    let mut count = vec![0u8; tris.shape()[1]];
    for it in (0..n).filter(|&it| active[it]) {
        for m in 0..4 {
            count[tet_to_tri[[m, it]] as usize] += 1;
        }
    }
    let mut free_face: Vec<bool> = count.iter().map(|&c| c == 2).collect();
    for &t in fixed.iter() {
        free_face[t as usize] = false;
    }

    let rows: Vec<Row> = crate::pool::install(|| {
        (0..n)
            .into_par_iter()
            .filter(|&it| active[it])
            .map(|it| {
                let ids = col(tets, it);
                let x = [0, 1, 2, 3].map(|v| [0, 1, 2].map(|r| nodes[[r, ids[v] as usize]]));
                let (erc, uinv) = (mat3_at(er, it), matinv(&mat3_at(ur, it)));
                let (tet, coeff) = Tet::new(&x, &[0, 1, 2, 3].map(|v| ids[v]), &erc, &uinv);
                let ledge = local_mapping(&ids, &gather_cols(edges, &col(tet_to_edge, it)));
                let ltri = local_mapping(&ids, &gather_cols(tris, &col(tet_to_tri, it)));
                // the edges and faces in the order of ENDS and FACE
                let mut my_edges = [0usize; 6];
                for m in 0..6 {
                    let (a, b) = (ledge[[0, m]] as usize, ledge[[1, m]] as usize);
                    let slot = ENDS.iter().position(|&e| e == (a.min(b), a.max(b))).unwrap();
                    my_edges[slot] = tet_to_edge[[m, it]] as usize;
                }
                let mut my_faces = [0usize; 4];
                for m in 0..4 {
                    let corners: usize = (0..3).map(|i| ltri[[i, m]] as usize).sum();
                    my_faces[6 - corners] = tet_to_tri[[m, it]] as usize;
                }
                let pts = Array2::from_shape_fn((3, 10), |(r, p)| {
                    if p < 4 {
                        x[p][r]
                    } else {
                        0.5 * (x[ENDS[p - 4].0][r] + x[ENDS[p - 4].1][r])
                    }
                });
                let mut e = [[ZERO; 3]; 10];
                let mut f = Array2::<c64>::zeros((3, 10));
                for d in 0..codes.len() {
                    let n = indices[d] as usize;
                    let (i, j, k) = if types[d] == 0 {
                        (ledge[[0, n]] as usize, ledge[[1, n]] as usize, 0)
                    } else {
                        (ltri[[0, n]] as usize, ltri[[1, n]] as usize, ltri[[2, n]] as usize)
                    };
                    _eval_f_3d(&coeff.view(), &pts.view(), i, j, k, codes[d], &mut f.view_mut());
                    let amp = efield[tet_to_field[[d, it]] as usize];
                    for (p, v) in e.iter_mut().enumerate() {
                        for (r, o) in v.iter_mut().enumerate() {
                            *o += amp * f[[r, p]];
                        }
                    }
                }
                let (d, h) = fluxes(&e, &tet.grad, &erc, &uinv);
                let (res, own) = residual(&tet, &fun, degree, &d, &h, k0);
                Row { it, edges: my_edges, faces: my_faces, res, loc: Local::new(&tet, &fun), own }
            })
            .collect()
    });

    let mut free_edge = vec![true; edges.shape()[1]];
    for row in &rows {
        for f in (0..4).filter(|&f| !free_face[row.faces[f]]) {
            for (e, &(a, b)) in ENDS.iter().enumerate() {
                if a != f && b != f {
                    free_edge[row.edges[e]] = false;
                }
            }
        }
    }
    let mut on_edge = vec![Shared::<1>::zero(); edges.shape()[1]];
    let mut on_face = vec![Shared::<2>::zero(); tris.shape()[1]];
    let mut current = vec![Shared::<3>::zero(); tris.shape()[1]];
    for Row { edges, faces, res, loc, .. } in &rows {
        for e in 0..6 {
            on_edge[edges[e]].add(&[[loc.edge[e]]], &[res.edge[e]]);
        }
        for f in 0..4 {
            on_face[faces[f]].add(&loc.face[f], &res.face[f]);
            current[faces[f]].add(&loc.current[f], &res.current[f]);
        }
    }
    for (s, free) in on_edge.iter_mut().zip(&free_edge) {
        s.r = if *free && s.a[0][0] > 0.0 { [s.r[0] / s.a[0][0]] } else { [ZERO] };
    }
    for ((s, c), free) in on_face.iter_mut().zip(current.iter_mut()).zip(&free_face) {
        if *free {
            s.r = solve2(&s.a, &s.r);
            c.r = solve3(&c.a, &c.r);
        } else {
            s.r = [ZERO; 2];
            c.r = [ZERO; 3];
        }
    }

    // the energy in every tet: ½ ε0 ε |e|² and ½ ν |∇×e|² / (ω² μ0) = ½ ε0 ν |∇×e|² / k0²
    let energies: Vec<[f64; 2]> = crate::pool::install(|| {
        rows.par_iter()
            .map(|Row { edges, faces, loc, own, .. }| {
                let [mut electric, mut magnetic] = *own;
                for e in 0..6 {
                    electric += loc.edge[e] * on_edge[edges[e]].r[0].norm_sqr();
                }
                for f in 0..4 {
                    electric += form(&loc.face[f], &on_face[faces[f]].r);
                    magnetic += form(&loc.current[f], &current[faces[f]].r) / (k0 * k0);
                }
                [0.5 * EPS0 * electric, 0.5 * EPS0 * magnetic]
            })
            .collect()
    });
    let mut energy = Array2::<f64>::zeros((2, n));
    for (row, e) in rows.iter().zip(energies) {
        energy[[0, row.it]] = e[0];
        energy[[1, row.it]] = e[1];
    }
    let longest =
        |it: usize| (0..6).map(|e| edge_lengths[tet_to_edge[[e, it]] as usize]).fold(f64::NEG_INFINITY, f64::max);
    (energy, (0..n).map(longest).collect())
}

#[pyfunction]
#[pyo3(name = "compute_missing_energy")]
#[allow(clippy::too_many_arguments)]
fn py_compute_missing_energy<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    tets: PyReadonlyArray2<i64>,
    tris: PyReadonlyArray2<i64>,
    edges: PyReadonlyArray2<i64>,
    efield: PyReadonlyArray1<c64>,
    edge_lengths: PyReadonlyArray1<f64>,
    tet_to_edge: PyReadonlyArray2<i64>,
    tet_to_tri: PyReadonlyArray2<i64>,
    tet_to_field: PyReadonlyArray2<i64>,
    er: PyReadonlyArray3<c64>,
    ur: PyReadonlyArray3<c64>,
    active: PyReadonlyArray1<bool>,
    fixed: PyReadonlyArray1<i64>,
    k0: f64,
    dofcodes3d: PyReadonlyArray1<i64>,
) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>) {
    let (no, te, tr, ed, ef, le) =
        (nodes.as_array(), tets.as_array(), tris.as_array(), edges.as_array(), efield.as_array(), edge_lengths.as_array());
    let (tte, ttt, ttf) = (tet_to_edge.as_array(), tet_to_tri.as_array(), tet_to_field.as_array());
    let (e, u, ac, fi, dc) = (er.as_array(), ur.as_array(), active.as_array(), fixed.as_array(), dofcodes3d.as_array());
    let (energy, sizes) = py
        .allow_threads(|| compute_missing_energy(&no, &te, &tr, &ed, &ef, &le, &tte, &ttt, &ttf, &e, &u, &ac, &fi, k0, &dc));
    (energy.into_pyarray_bound(py), sizes.into_pyarray_bound(py))
}

/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_compute_missing_energy, m)?)?;
    Ok(())
}
