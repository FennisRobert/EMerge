// [Written by Claude] All code in this module was written by Claude (AI).
//! A-posteriori error estimation of Nedelec-2 solutions for adaptive refinement.
//!
//! On a straight tet the covariant components v = Jᵀ E of the field are quadratic polynomials of the reference
//! coordinates. Their coefficients are a sum over the DoFs with tables that only depend on how the edges and faces lie
//! on the tet (`Reference`), and all terms of the indicator follow from them:
//!
//!   E = J⁻ᵀ v,   ∇×E = J ∇ᵣ×v / det J,   ∇·E = Σ (J⁻¹J⁻ᵀ)ab ∂a vb,   ∇×∇×E = J ∇ᵣ×(JᵀJ ∇ᵣ×v) / det²J
//!
//! The tets are handled in blocks of neighbours. A block computes the traces on both sides of the faces of its own
//! tets, so no traces of the whole mesh are stored and the result does not depend on the number of threads.
use super::volume_assembly::{spatial_order, unique_orientations, Orientation, Topology};
use crate::compiled::ccbf::{_eval_curl_f_3d, _eval_f_3d, parse_dofcode};
use crate::microwave::curlcurl::tet_dof_ijk;
use crate::mth::complex::C3;
use crate::mth::float::{calc_inward_normal, col3, cross, det3, dot, inv3, normalize, sub, M3, V3};
use crate::mth::quadrature::{keast, strang};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView4};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const MISSING_ID: i64 = -1234;

/// Quadrature points of a face (strang(5)) and of a tet (keast(4))
const N2D: usize = 6;
const N3D: usize = 11;
/// Monomials 1, x, y, z, x², y², z², xy, xz, yz of the reference coordinates (λ1, λ2, λ3)
const NM: usize = 10;
/// Tets per block
const BLOCK: usize = 512;
const ZERO: c64 = c64::new(0.0, 0.0);

/// The coefficients of a vector field with quadratic components.
type Quadratic = [[f64; NM]; 3];
/// The coefficients 1, x, y, z of a linear function.
type Linear = [f64; 4];

fn monomials(x: &V3) -> [f64; NM] {
    let [x, y, z] = *x;
    [1.0, x, y, z, x * x, y * y, z * z, x * y, x * z, y * z]
}

/// d[a][b] = ∂a v_b
fn derivatives(v: &Quadratic) -> [[Linear; 3]; 3] {
    let d = |a: usize, p: &[f64; NM]| -> Linear {
        match a {
            0 => [p[1], 2.0 * p[4], p[7], p[8]],
            1 => [p[2], p[7], 2.0 * p[5], p[9]],
            _ => [p[3], p[8], p[9], 2.0 * p[6]],
        }
    };
    std::array::from_fn(|a| std::array::from_fn(|b| d(a, &v[b])))
}

fn curl(d: &[[Linear; 3]; 3]) -> [Linear; 3] {
    [(1, 2), (2, 0), (0, 1)].map(|(b, c)| std::array::from_fn(|m| d[b][c][m] - d[c][b][m]))
}

fn matmul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c]))
}

fn transpose(a: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| a[c][r]))
}

/// Σ_m c[m] table[m], for the values at the points of a table (monomial, point).
#[inline(always)]
fn evaluate<const M: usize, const P: usize>(c: &[f64; M], table: &[[f64; P]]) -> [f64; P] {
    let mut out = [0.0; P];
    for (c, row) in c.iter().zip(table) {
        for (o, t) in out.iter_mut().zip(row) {
            *o += c * t;
        }
    }
    out
}

/// a[0] x[0] + a[1] x[1] + a[2] x[2] per point
#[inline(always)]
fn combine<const P: usize>(a: &V3, x: &[[f64; P]; 3]) -> [f64; P] {
    std::array::from_fn(|q| a[0] * x[0][q] + a[1] * x[1][q] + a[2] * x[2][q])
}

/// The tables of the tets with one orientation.
struct Reference {
    /// The covariant components of every basis function
    functions: Vec<Quadratic>,
    /// Per face: the monomials at its quadrature points
    face: [[[f64; N2D]; NM]; 4],
    /// Per face: the monomials at its vertices and the midpoints of the edges (0,1), (1,2), (0,2)
    patch: [[[f64; 6]; NM]; 4],
}

impl Reference {
    fn new(o: &Orientation, codes: &[i64]) -> Result<Self, String> {
        let (types, indices) = parse_dofcode(codes);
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
        let edges = Array2::from_shape_fn((2, 6), |(r, e)| o.edges[e][r] as i64);
        let faces = Array2::from_shape_fn((3, 4), |(r, f)| o.faces[f][r] as i64);
        // The vertices and midpoints determine the coefficients, the quadrature points check them
        let dpts = keast(4);
        let nodes: [V3; NM] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ];
        let point = |p: usize| if p < NM { nodes[p] } else { std::array::from_fn(|r| dpts[[r + 2, p - NM]]) };
        let coords = Array2::from_shape_fn((3, NM + N3D), |(r, p)| point(p)[r]);
        let mut f = Array2::<c64>::zeros((3, NM + N3D));
        let mut functions = Vec::with_capacity(codes.len());
        for (d, &code) in codes.iter().enumerate() {
            let (i, j, k) = tet_dof_ijk(types[d], indices[d], &edges, &faces);
            _eval_f_3d(&coeff.view(), &coords.view(), i, j, k, code, &mut f.view_mut());
            let v: Quadratic = std::array::from_fn(|r| {
                let at = |p: usize| f[[r, p]].re;
                let mut c = [0.0; NM];
                c[0] = at(0);
                for a in 0..3 {
                    c[1 + a] = 4.0 * at(4 + a) - at(1 + a) - 3.0 * at(0);
                    c[4 + a] = 2.0 * at(1 + a) + 2.0 * at(0) - 4.0 * at(4 + a);
                }
                for (m, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                    c[7 + m] = 4.0 * (at(7 + m) - c[0]) - 2.0 * (c[1 + a] + c[1 + b]) - (c[4 + a] + c[4 + b]);
                }
                c
            });
            let rot = curl(&derivatives(&v));
            let differs = |f: &Array2<c64>, value: &dyn Fn(usize, &[f64; NM]) -> f64| {
                (NM..NM + N3D).any(|p| {
                    let m = monomials(&point(p));
                    (0..3).any(|r| (f[[r, p]] - value(r, &m)).norm() > 1e-10)
                })
            };
            let mut wrong = differs(&f, &|r, m| (0..NM).map(|i| v[r][i] * m[i]).sum());
            _eval_curl_f_3d(&coeff.view(), &coords.view(), i, j, k, code, &mut f.view_mut());
            wrong |= differs(&f, &|r, m| (0..4).map(|i| rot[r][i] * m[i]).sum());
            if wrong {
                return Err(format!("Basis function {d} (code {code}) is not quadratic, the error estimate supports no other."));
            }
            functions.push(v);
        }
        let dpts = strang(5);
        // The monomials at the point with barycentric coordinates w on a face
        let at = |face: usize, w: V3| {
            let mut x = [0.0; 4];
            (0..3).for_each(|v| x[o.faces[face][v] as usize] += w[v]);
            monomials(&[x[1], x[2], x[3]])
        };
        let corners: [V3; 6] =
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]];
        let table = |face: usize, w: &dyn Fn(usize) -> V3| -> [[f64; 6]; NM] {
            let rows: [[f64; NM]; 6] = std::array::from_fn(|q| at(face, w(q)));
            std::array::from_fn(|m| std::array::from_fn(|q| rows[q][m]))
        };
        Ok(Reference {
            functions,
            face: std::array::from_fn(|f| table(f, &|q| std::array::from_fn(|v| dpts[[v + 1, q]]))),
            patch: std::array::from_fn(|f| table(f, &|q| corners[q])),
        })
    }
}

/// Face kinds of the residual estimator, one per mesh triangle (see `compute_residuals`).
pub const FACE_SKIP: i64 = 0;
pub const FACE_JUMP: i64 = 1;
pub const FACE_SHEET: i64 = 2;
pub const FACE_BOUNDARY: i64 = 3;

/// The boundary conditions of the mesh faces as the assembled system imposes them.
///
/// With F = μr⁻¹ ∇×E and the outward normal n, a face with a boundary term satisfies
/// n×F = γ E_t + c_curl ∇ₜ×∇ₜ×E - c_div ∇ₜ∇ₜ·E + U
/// where the sum over both sides replaces n×F on a sheet inside the mesh.
pub struct FaceConditions<'a> {
    /// (n_tris,) The face kind, FACE_*
    pub kind: ArrayView1<'a, i64>,
    /// (n_tris,) The Robin coefficient γ
    pub gamma: ArrayView1<'a, c64>,
    /// (2, n_tris) The second order ABC coefficients c_curl and c_div
    pub abc2: ArrayView2<'a, c64>,
    /// (n_tris,) The column of the triangle in `source`, -1 if it has no source
    pub source_index: ArrayView1<'a, i64>,
    /// (n_fields, 3, n_quad, n_source) Per solution the source U at the strang(5) points of the triangles
    pub source: ArrayView4<'a, c64>,
}

/// The two Cartesian vectors ∇ₜ×∇ₜ×E and ∇ₜ∇ₜ·E of the tangential part of a quadratic field on a triangle, from the
/// field at its three vertices and the midpoints of the edges (0,1), (1,2), (0,2). Both are constant.
pub fn surface_second_derivatives(tv: &[V3; 3], e: &[[c64; 6]; 3]) -> (C3, C3) {
    let (e1, e2) = (sub(&tv[1], &tv[0]), sub(&tv[2], &tv[0]));
    let n = cross(&e1, &e2);
    let n2 = dot(&n, &n);
    // Surface gradients of the barycentric coordinates
    let g1 = cross(&e2, &n).map(|v| v / n2);
    let g2 = cross(&n, &e1).map(|v| v / n2);
    let g0 = [-g1[0] - g2[0], -g1[1] - g2[1], -g1[2] - g2[2]];
    let g = [g0, g1, g2];
    let t1 = normalize(&e1);
    let t2 = normalize(&cross(&n, &e1));
    // d[v] = (∂1 λv, ∂2 λv)
    let d = g.map(|gv| [dot(&gv, &t1), dot(&gv, &t2)]);
    let et = |c: usize, q: usize| -> c64 {
        let t = if c == 0 { &t1 } else { &t2 };
        e[0][q] * t[0] + e[1][q] * t[1] + e[2][q] * t[2]
    };
    // Second derivative ∂a∂b of the tangential component c
    let hess = |c: usize, a: usize, b: usize| -> c64 {
        let mut h = c64::new(0.0, 0.0);
        for v in 0..3 {
            h += et(c, v) * (4.0 * d[v][a] * d[v][b]);
        }
        for (m, (i, j)) in [(0, 1), (1, 2), (0, 2)].into_iter().enumerate() {
            h += et(c, 3 + m) * (4.0 * (d[i][a] * d[j][b] + d[j][a] * d[i][b]));
        }
        h
    };
    let grad_div = [hess(0, 0, 0) + hess(1, 0, 1), hess(0, 0, 1) + hess(1, 1, 1)];
    let curl_curl = [hess(1, 0, 1) - hess(0, 1, 1), hess(0, 0, 1) - hess(1, 0, 0)];
    let cart = |v: [c64; 2]| -> C3 { [0, 1, 2].map(|k| v[0] * t1[k] + v[1] * t2[k]) };
    (cart(curl_curl), cart(grad_div))
}

/// The covariant field of one solution in a tet, as its real and imaginary part.
struct Solution {
    parts: [Quadratic; 2],
}

/// Per quadrature point of a face: n×F (minus the boundary terms) and n·εr E, with the outward normal n.
type Trace = [[c64; N2D]; 4];

/// The part of a face that does not depend on the solution.
struct Face {
    tri: usize,
    kind: i64,
    /// The outward normal n
    normal: V3,
    /// n×(J c) / det J = curl_map c, and n·(J⁻ᵀ v) = normal_map · v
    curl_map: M3,
    normal_map: V3,
    /// h_F |F|
    scale: f64,
    /// Where the trace of the other side is stored
    partner: Option<usize>,
}

/// The part of a tet that does not depend on the solution.
struct Tet {
    id: usize,
    reference: usize,
    active: bool,
    size: f64,
    volume: f64,
    /// J⁻ᵀ
    covariant: M3,
    /// J⁻¹J⁻ᵀ
    metric: M3,
    /// JᵀJ
    gram: M3,
    /// J / det²J
    curl_curl_map: M3,
    /// The four faces of a tet of the block, or the one face of a neighbour
    faces: Vec<(usize, Face)>,
}

/// The input of `compute_residuals`.
pub(super) struct Residuals<'a> {
    pub mesh: Topology<'a>,
    /// One solution vector per excitation
    pub fields: Vec<ArrayView1<'a, c64>>,
    pub edge_lengths: ArrayView1<'a, f64>,
    pub areas: ArrayView1<'a, f64>,
    pub tri_to_edge: ArrayView2<'a, i64>,
    pub tri_to_tet: ArrayView2<'a, i64>,
    pub tet_to_field: ArrayView2<'a, i64>,
    pub er: ArrayView1<'a, c64>,
    pub ur: ArrayView1<'a, c64>,
    pub active: ArrayView1<'a, bool>,
    pub faces: FaceConditions<'a>,
    pub k0: f64,
    pub codes: Vec<i64>,
}

impl Residuals<'_> {
    fn tet(&self, id: usize, reference: usize, faces: &[usize]) -> Tet {
        let mesh = &self.mesh;
        let j = mesh.jacobian(id);
        let det = det3(&j);
        let (jinv, jt) = (inv3(&j), transpose(&j));
        let covariant = transpose(&jinv);
        let active = self.active[id];
        let face = |iface: usize| -> Face {
            let tri = mesh.tet_to_tri[[iface, id]] as usize;
            let tv: [V3; 3] = [0, 1, 2].map(|v| col3(&mesh.nodes, mesh.tris[[v, tri]] as usize));
            // Outward normal: away from the vertex opposite to the face
            let opposite = (0..4)
                .find(|&v| (0..3).all(|t| mesh.tris[[t, tri]] != mesh.tets[[v, id]]))
                .expect("a tet has one vertex that is not on its face");
            let outward = sub(&tv[0], &col3(&mesh.nodes, mesh.tets[[opposite, id]] as usize));
            let normal = calc_inward_normal(&tv[0], &tv[1], &tv[2], &outward);
            let columns = jt.map(|column| cross(&normal, &column).map(|v| v / det));
            let h = (0..3).map(|e| self.edge_lengths[self.tri_to_edge[[e, tri]] as usize]).fold(f64::NEG_INFINITY, f64::max);
            Face {
                tri,
                kind: self.faces.kind[tri],
                normal,
                curl_map: transpose(&columns),
                normal_map: std::array::from_fn(|a| dot(&jinv[a], &normal)),
                scale: h * self.areas[tri],
                partner: None,
            }
        };
        Tet {
            id,
            reference,
            active,
            size: (0..6)
                .map(|e| self.edge_lengths[mesh.tet_to_edge[[e, id]] as usize])
                .fold(f64::NEG_INFINITY, f64::max),
            volume: det.abs() / 6.0,
            covariant,
            metric: matmul(&jinv, &covariant),
            gram: matmul(&jt, &j),
            curl_curl_map: j.map(|r| r.map(|v| v / (det * det))),
            faces: if active { faces.iter().map(|&f| (f, face(f))).collect() } else { vec![] },
        }
    }

    fn solution(&self, field: &ArrayView1<c64>, dofs: &[usize], reference: &Reference) -> Solution {
        let mut parts = [[[0.0; NM]; 3]; 2];
        for (&dof, function) in dofs.iter().zip(&reference.functions) {
            let e = field[dof];
            for (part, a) in parts.iter_mut().zip([e.re, e.im]) {
                for (p, f) in part.iter_mut().zip(function) {
                    for (p, f) in p.iter_mut().zip(f) {
                        *p += a * f;
                    }
                }
            }
        }
        Solution { parts }
    }

    /// The volume and the charge residual.
    fn volume_terms(&self, tet: &Tet, s: &Solution, table: &[[f64; N3D]; NM], weights: &[f64; N3D]) -> (f64, f64) {
        let k02 = self.k0 * self.k0;
        let (er, ur_inv) = (self.er[tet.id], 1.0 / self.ur[tet.id]);
        let part = |v: &Quadratic| -> ([[f64; N3D]; 3], [f64; N3D], V3) {
            let values = [0, 1, 2].map(|r| evaluate(&v[r], table));
            let d = derivatives(v);
            let mut div = [0.0; 4];
            for a in 0..3 {
                for b in 0..3 {
                    (0..4).for_each(|m| div[m] += tet.metric[a][b] * d[a][b][m]);
                }
            }
            let c = curl(&d);
            // grad[b][k] = ∂b (JᵀJ c)_k
            let grad: M3 = std::array::from_fn(|b| {
                std::array::from_fn(|k| (0..3).map(|l| tet.gram[k][l] * c[l][1 + b]).sum())
            });
            let w = [grad[1][2] - grad[2][1], grad[2][0] - grad[0][2], grad[0][1] - grad[1][0]];
            (
                [0, 1, 2].map(|r| combine(&tet.covariant[r], &values)),
                evaluate(&div, &table[..4]),
                tet.curl_curl_map.map(|r| dot(&r, &w)),
            )
        };
        let ([e_re, e_im], [div_re, div_im], [cc_re, cc_im]) = {
            let (a, b) = (part(&s.parts[0]), part(&s.parts[1]));
            ([a.0, b.0], [a.1, b.1], [a.2, b.2])
        };
        let er_k = k02 * er;
        let (mut r2, mut d2) = (0.0, 0.0);
        for k in 0..3 {
            let cc = ur_inv * c64::new(cc_re[k], cc_im[k]);
            for q in 0..N3D {
                let re = cc.re - (er_k.re * e_re[k][q] - er_k.im * e_im[k][q]);
                let im = cc.im - (er_k.re * e_im[k][q] + er_k.im * e_re[k][q]);
                r2 += weights[q] * (re * re + im * im);
            }
        }
        for q in 0..N3D {
            d2 += weights[q] * (div_re[q] * div_re[q] + div_im[q] * div_im[q]);
        }
        let scale = tet.size * tet.size * tet.volume;
        // The rule has a negative weight, so a zero residual may round to a tiny negative number
        (zero_if_negative(scale * r2), zero_if_negative(scale * k02 * er.norm_sqr() * d2))
    }

    /// The trace of a face, with the boundary terms of excitation number.
    fn trace(&self, tet: &Tet, iface: usize, face: &Face, s: &Solution, reference: &Reference, number: usize) -> Trace {
        let ur_inv = 1.0 / self.ur[tet.id];
        let table = &reference.face[iface];
        let values = s.parts.map(|p| p.map(|c| evaluate(&c, table)));
        let en = [0, 1].map(|i| combine(&face.normal_map, &values[i]));
        let nxc = s.parts.map(|p| {
            let c = curl(&derivatives(&p)).map(|c| evaluate(&c, &table[..4]));
            face.curl_map.map(|r| combine(&r, &c))
        });
        let mut out: Trace = [[ZERO; N2D]; 4];
        for k in 0..3 {
            for q in 0..N2D {
                out[k][q] = ur_inv * c64::new(nxc[0][k][q], nxc[1][k][q]);
            }
        }
        if face.kind == FACE_JUMP {
            // A sheet carries surface charge, so only here the normal component has to be continuous
            let er = self.er[tet.id];
            out[3] = std::array::from_fn(|q| er * c64::new(en[0][q], en[1][q]));
            return out;
        }
        let conditions = &self.faces;
        let (gamma, abc2) = (conditions.gamma[face.tri], [0, 1].map(|c| conditions.abc2[[c, face.tri]]));
        let mut second_order: C3 = [ZERO; 3];
        if abc2 != [ZERO; 2] {
            let patch = s.parts.map(|p| {
                let v = p.map(|c| evaluate(&c, &reference.patch[iface]));
                tet.covariant.map(|r| combine(&r, &v))
            });
            let e: [[c64; 6]; 3] = std::array::from_fn(|k| std::array::from_fn(|p| c64::new(patch[0][k][p], patch[1][k][p])));
            let tv = [0, 1, 2].map(|v| col3(&self.mesh.nodes, self.mesh.tris[[v, face.tri]] as usize));
            let (curl_curl, grad_div) = surface_second_derivatives(&tv, &e);
            second_order = [0, 1, 2].map(|k| abc2[0] * curl_curl[k] - abc2[1] * grad_div[k]);
        }
        let e = values.map(|v| tet.covariant.map(|r| combine(&r, &v)));
        let slot = conditions.source_index[face.tri];
        // Both tets of a sheet carry half of its current
        let share = if face.kind == FACE_SHEET { 0.5 } else { 1.0 };
        let n = &face.normal;
        for q in 0..N2D {
            let en = c64::new(en[0][q], en[1][q]);
            let u: C3 = [0, 1, 2].map(|k| if slot < 0 { ZERO } else { conditions.source[[number, k, q, slot as usize]] });
            let un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
            for k in 0..3 {
                let et = c64::new(e[0][k][q], e[1][k][q]) - en * n[k];
                out[k][q] -= share * (gamma * et + second_order[k] + (u[k] - un * n[k]));
            }
        }
        out
    }

    /// The terms of the tets ids[range] summed over the excitations, and their longest edges.
    /// position is the index in ids of every tet, orientation the reference of every tet of ids.
    fn block(
        &self,
        ids: &[i64],
        range: std::ops::Range<usize>,
        position: &[usize],
        orientation: &[usize],
        references: &[Reference],
    ) -> Vec<([f64; 4], f64)> {
        let k02 = self.k0 * self.k0;
        let count = range.len();
        let mut tets: Vec<Tet> =
            range.clone().map(|p| self.tet(ids[p] as usize, orientation[p], &[0, 1, 2, 3])).collect();
        // The other side of the interior faces: a trace of this block, or one of a tet outside of it
        let mut neighbours: Vec<Tet> = vec![];
        for i in 0..count {
            for f in 0..tets[i].faces.len() {
                let (id, face) = (tets[i].id, &tets[i].faces[f].1);
                if face.kind != FACE_JUMP && face.kind != FACE_SHEET {
                    continue;
                }
                let Some(other) = (0..2)
                    .map(|j| self.tri_to_tet[[j, face.tri]])
                    .find(|&t| t != id as i64 && t != MISSING_ID)
                    .map(|t| t as usize)
                else {
                    continue;
                };
                let Some(g) = (0..4).find(|&g| self.mesh.tet_to_tri[[g, other]] == face.tri as i64) else {
                    continue;
                };
                let p = position[other];
                let partner = if range.contains(&p) {
                    4 * (p - range.start) + g
                } else {
                    neighbours.push(self.tet(other, orientation[p], &[g]));
                    4 * count + neighbours.len() - 1
                };
                tets[i].faces[f].1.partner = Some(partner);
            }
        }
        let dofs: Vec<usize> = tets
            .iter()
            .chain(&neighbours)
            .flat_map(|t| self.tet_to_field.column(t.id).into_iter().map(|&d| d as usize))
            .collect();
        let nd = self.codes.len();
        let (dpts_3d, dpts_2d) = (keast(4), strang(5));
        let weights: [f64; N3D] = std::array::from_fn(|q| dpts_3d[[0, q]]);
        let points: [[f64; NM]; N3D] = std::array::from_fn(|q| monomials(&std::array::from_fn(|r| dpts_3d[[r + 2, q]])));
        let table: [[f64; N3D]; NM] = std::array::from_fn(|m| std::array::from_fn(|q| points[q][m]));

        let mut out: Vec<([f64; 4], f64)> = tets.iter().map(|t| ([0.0; 4], t.size)).collect();
        // A tet that is not active has no trace, which stays zero
        let mut traces: Vec<Trace> = vec![[[ZERO; N2D]; 4]; 4 * count + neighbours.len()];
        for (number, field) in self.fields.iter().enumerate() {
            for (i, tet) in tets.iter().enumerate().filter(|(_, t)| t.active) {
                let reference = &references[tet.reference];
                let s = self.solution(field, &dofs[i * nd..(i + 1) * nd], reference);
                let (volume, charge) = self.volume_terms(tet, &s, &table, &weights);
                let terms = &mut out[i].0;
                terms[0] += volume;
                terms[1] += charge;
                for (f, face) in tet.faces.iter().filter(|(_, face)| face.kind != FACE_SKIP) {
                    let trace = self.trace(tet, *f, face, &s, reference, number);
                    if face.kind == FACE_BOUNDARY {
                        let g2: f64 =
                            (0..N2D).map(|q| dpts_2d[[0, q]] * (0..3).map(|k| trace[k][q].norm_sqr()).sum::<f64>()).sum();
                        terms[3] += face.scale * g2;
                    } else {
                        traces[4 * i + f] = trace;
                    }
                }
            }
            for (i, tet) in neighbours.iter().enumerate().filter(|(_, t)| t.active) {
                let reference = &references[tet.reference];
                let i = count + i;
                let s = self.solution(field, &dofs[i * nd..(i + 1) * nd], reference);
                let (f, face) = &tet.faces[0];
                traces[3 * count + i] = self.trace(tet, *f, face, &s, reference, number);
            }
            // The outward normals of the two tets are opposite, so the jump is the sum of the traces
            for (i, tet) in tets.iter().enumerate() {
                for (f, face) in &tet.faces {
                    let Some(partner) = face.partner else { continue };
                    let (own, other) = (&traces[4 * i + f], &traces[partner]);
                    let jump = |k: usize, q: usize| (own[k][q] + other[k][q]).norm_sqr();
                    let j2: f64 = (0..N2D)
                        .map(|q| dpts_2d[[0, q]] * (jump(0, q) + jump(1, q) + jump(2, q) + k02 * jump(3, q)))
                        .sum();
                    out[i].0[2] += 0.5 * face.scale * j2;
                }
            }
        }
        out
    }

    fn check(&self) -> Result<(), String> {
        let (nt, nr) = (self.mesh.tets.ncols(), self.mesh.tris.ncols());
        let f = &self.faces;
        if f.source.dim().0 != self.fields.len() || f.source.dim().1 != 3 || f.source.dim().2 != N2D {
            return Err(format!("source must have shape ({}, 3, {N2D}, n)", self.fields.len()));
        }
        if [self.er.len(), self.ur.len(), self.active.len(), self.tet_to_field.ncols()].iter().any(|&n| n != nt)
            || [f.kind.len(), f.gamma.len(), f.abc2.ncols(), f.source_index.len(), self.tri_to_tet.ncols()].iter().any(|&n| n != nr)
            || self.tet_to_field.nrows() != self.codes.len()
        {
            return Err("The arrays of the error estimate do not match the mesh.".into());
        }
        Ok(())
    }
}

/// The squared terms of the residual error indicator summed over the solutions, and the longest edge of every tet.
///
/// Returns (4, n_tets) with per tet K, all integrated as |·|² with quadrature (F = μr⁻¹ ∇×E):
///  - 0: volume residual h_K² ‖∇×F - k0² εr E‖²
///  - 1: charge residual h_K² k0² ‖∇·(εr E)‖²
///  - 2: interior faces ½ Σ h_F (‖[n×F]‖² + k0² ‖[n·εr E]‖²)
///  - 3: boundary faces Σ h_F ‖n×F - γ E_t - ... - U‖² (see `FaceConditions`)
///
/// A sheet (a Robin boundary condition with the field on both sides) is an interior face: the jump of n×F is
/// compared with the sheet current, and the normal jump is left out because a sheet carries surface charge.
/// Tets that are not `active` (conductor interiors) have no residual, and are no neighbour of a face.
pub(super) fn compute_residuals(input: &Residuals) -> Result<(Array2<f64>, Array1<f64>), String> {
    input.check()?;
    let n_tets = input.mesh.tets.ncols();
    let ids = spatial_order(&input.mesh.nodes, &input.mesh.tets, &(0..n_tets as i64).collect::<Vec<_>>());
    let mut position = vec![0usize; n_tets];
    ids.iter().enumerate().for_each(|(p, &t)| position[t as usize] = p);
    let orientations: Vec<Orientation> = ids.par_iter().map(|&t| input.mesh.orientation(t as usize)).collect();
    let unique = unique_orientations(&orientations);
    let references = unique.par_iter().map(|o| Reference::new(o, &input.codes)).collect::<Result<Vec<_>, _>>()?;
    let orientation: Vec<usize> =
        orientations.par_iter().map(|o| unique.binary_search(o).expect("every orientation is listed")).collect();

    let results: Vec<_> = (0..n_tets.div_ceil(BLOCK))
        .into_par_iter()
        .map(|b| input.block(&ids, b * BLOCK..((b + 1) * BLOCK).min(n_tets), &position, &orientation, &references))
        .collect();

    let (mut terms, mut sizes) = (Array2::<f64>::zeros((4, n_tets)), Array1::<f64>::zeros(n_tets));
    for (&t, (values, size)) in ids.iter().zip(results.iter().flatten()) {
        sizes[t as usize] = *size;
        (0..4).for_each(|k| terms[[k, t as usize]] = values[k]);
    }
    // No term is negative, so a non-finite value of one solution can not disappear in the sum
    if let Some(t) = (0..n_tets).find(|&t| (0..4).any(|k| !terms[[k, t]].is_finite())) {
        return Err(format!(
            "Non-finite value in the a-posteriori error estimate (tet {}, er = {}, ur = {})",
            t, input.er[t], input.ur[t]
        ));
    }
    Ok((terms, sizes))
}

/// Zero for negative input. Unlike f64::max it keeps a NaN.
fn zero_if_negative(v: f64) -> f64 {
    if v < 0.0 {
        0.0
    } else {
        v
    }
}

#[pyfunction]
#[pyo3(name = "compute_residuals")]
#[allow(clippy::too_many_arguments)]
fn py_compute_residuals<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    tets: PyReadonlyArray2<i64>,
    tris: PyReadonlyArray2<i64>,
    edges: PyReadonlyArray2<i64>,
    efields: Vec<PyReadonlyArray1<c64>>,
    edge_lengths: PyReadonlyArray1<f64>,
    areas: PyReadonlyArray1<f64>,
    tet_to_edge: PyReadonlyArray2<i64>,
    tet_to_tri: PyReadonlyArray2<i64>,
    tri_to_edge: PyReadonlyArray2<i64>,
    tri_to_tet: PyReadonlyArray2<i64>,
    tet_to_field: PyReadonlyArray2<i64>,
    er: PyReadonlyArray1<c64>,
    ur: PyReadonlyArray1<c64>,
    active: PyReadonlyArray1<bool>,
    face_kind: PyReadonlyArray1<i64>,
    face_gamma: PyReadonlyArray1<c64>,
    face_abc2: PyReadonlyArray2<c64>,
    source_index: PyReadonlyArray1<i64>,
    source: PyReadonlyArray4<c64>,
    k0: f64,
    dofcodes3d: PyReadonlyArray1<i64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let input = Residuals {
        mesh: Topology {
            nodes: nodes.as_array(),
            tets: tets.as_array(),
            edges: edges.as_array(),
            tris: tris.as_array(),
            tet_to_edge: tet_to_edge.as_array(),
            tet_to_tri: tet_to_tri.as_array(),
        },
        fields: efields.iter().map(|e| e.as_array()).collect(),
        edge_lengths: edge_lengths.as_array(),
        areas: areas.as_array(),
        tri_to_edge: tri_to_edge.as_array(),
        tri_to_tet: tri_to_tet.as_array(),
        tet_to_field: tet_to_field.as_array(),
        er: er.as_array(),
        ur: ur.as_array(),
        active: active.as_array(),
        faces: FaceConditions {
            kind: face_kind.as_array(),
            gamma: face_gamma.as_array(),
            abc2: face_abc2.as_array(),
            source_index: source_index.as_array(),
            source: source.as_array(),
        },
        k0,
        codes: dofcodes3d.as_array().to_vec(),
    };
    let (terms, sizes) =
        py.allow_threads(|| crate::pool::install(|| compute_residuals(&input))).map_err(PyValueError::new_err)?;
    Ok((terms.into_pyarray_bound(py), sizes.into_pyarray_bound(py)))
}

/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_compute_residuals, m)?)?;
    Ok(())
}
