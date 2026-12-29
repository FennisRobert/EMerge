//! A-posteriori error estimation of Nedelec-2 solutions and mesh size field helpers for adaptive refinement.
use crate::compiled::ccbf::{_eval_curl_f_3d, _eval_curlcurl_f_3d, _eval_div_f_3d, _eval_f_3d, parse_dofcode};
use crate::mth::complex::{cross_c, dot_c, C3, CM3};
use crate::mth::float::{calc_inward_normal, col3, compute_volume, cross, dot, normalize, sub, tet_coefficients, V3};
use crate::mth::index::{col, gather_cols, local_mapping};
use crate::mth::quadrature::{keast, strang};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const MISSING_ID: i64 = -1234;

const N2D: usize = 6;
const N3D: usize = 11;

/// Local (i, j, k) vertex indices of a tet DoF.
fn dof_ijk(i_type: i64, i_index: i64, l_edge_ids: &Array2<i64>, l_tri_ids: &Array2<i64>) -> (usize, usize, usize) {
    let ii = i_index as usize;
    if i_type == 0 {
        (l_edge_ids[[0, ii]] as usize, l_edge_ids[[1, ii]] as usize, 0)
    } else {
        (
            l_tri_ids[[0, ii]] as usize,
            l_tri_ids[[1, ii]] as usize,
            l_tri_ids[[2, ii]] as usize,
        )
    }
}

/// Coefficient matrix (4, 4) of the barycentric coordinates of a tet given its (3, 4) vertices.
fn coeff_matrix(vertices: &ArrayView2<f64>) -> Array2<f64> {
    let xs = [0, 1, 2, 3].map(|v| vertices[[0, v]]);
    let ys = [0, 1, 2, 3].map(|v| vertices[[1, v]]);
    let zs = [0, 1, 2, 3].map(|v| vertices[[2, v]]);
    let (a, b, c, d, v) = tet_coefficients(&xs, &ys, &zs);
    let rows = [a, b, c, d];
    Array2::from_shape_fn((4, 4), |(r, m)| rows[r][m] / (6.0 * v))
}

/// Nedelec field (3, N) of the tet DoF vector Etet at coords.
pub fn compute_field(
    coords: &ArrayView2<f64>,
    vertices: &ArrayView2<f64>,
    etet: &[c64],
    l_edge_ids: &Array2<i64>,
    l_tri_ids: &Array2<i64>,
    dofcodes: &[i64],
) -> Array2<c64> {
    compute_field_or_curl(coords, vertices, etet, l_edge_ids, l_tri_ids, dofcodes, false)
}

/// Nedelec curl (3, N) of the tet DoF vector Etet at coords.
pub fn compute_curl(
    coords: &ArrayView2<f64>,
    vertices: &ArrayView2<f64>,
    etet: &[c64],
    l_edge_ids: &Array2<i64>,
    l_tri_ids: &Array2<i64>,
    dofcodes: &[i64],
) -> Array2<c64> {
    compute_field_or_curl(coords, vertices, etet, l_edge_ids, l_tri_ids, dofcodes, true)
}

fn compute_field_or_curl(
    coords: &ArrayView2<f64>,
    vertices: &ArrayView2<f64>,
    etet: &[c64],
    l_edge_ids: &Array2<i64>,
    l_tri_ids: &Array2<i64>,
    dofcodes: &[i64],
    curl: bool,
) -> Array2<c64> {
    let n = coords.shape()[1];
    let coeff = coeff_matrix(vertices);
    let (typearray, indexarray) = parse_dofcode(dofcodes);
    let mut out = Array2::<c64>::zeros((3, n));
    let mut f = Array2::<c64>::zeros((3, n));
    for idof in 0..dofcodes.len() {
        let (i1, j1, k1) = dof_ijk(typearray[idof], indexarray[idof], l_edge_ids, l_tri_ids);
        if curl {
            _eval_curl_f_3d(&coeff.view(), coords, i1, j1, k1, dofcodes[idof], &mut f.view_mut());
        } else {
            _eval_f_3d(&coeff.view(), coords, i1, j1, k1, dofcodes[idof], &mut f.view_mut());
        }
        for r in 0..3 {
            for p in 0..n {
                out[[r, p]] += f[[r, p]] * etet[idof];
            }
        }
    }
    out
}

/// Divergence of Um[0, 0] times the Nedelec field at coords (isotropic Um).
pub fn compute_div(
    coords: &ArrayView2<f64>,
    vertices: &ArrayView2<f64>,
    etet: &[c64],
    l_edge_ids: &Array2<i64>,
    l_tri_ids: &Array2<i64>,
    um: &CM3,
    dofcodes: &[i64],
) -> Array1<c64> {
    let n = coords.shape()[1];
    let coeff = coeff_matrix(vertices);
    let u_scalar = um[0][0];
    let (typearray, indexarray) = parse_dofcode(dofcodes);
    let mut dif_e = Array1::<c64>::zeros(n);
    let mut fdiv = Array1::<c64>::zeros(n);
    for idof in 0..dofcodes.len() {
        let (i1, j1, k1) = dof_ijk(typearray[idof], indexarray[idof], l_edge_ids, l_tri_ids);
        _eval_div_f_3d(&coeff.view(), coords, i1, j1, k1, dofcodes[idof], &mut fdiv.view_mut());
        for p in 0..n {
            dif_e[p] += etet[idof] * fdiv[p];
        }
    }
    dif_e.map(|v| u_scalar * v)
}

/// Um times the (constant) curl-curl of the Nedelec field in the tet.
pub fn compute_curl_curl(
    vertices: &ArrayView2<f64>,
    etet: &[c64],
    l_edge_ids: &Array2<i64>,
    l_tri_ids: &Array2<i64>,
    um: &CM3,
    dofcodes: &[i64],
) -> C3 {
    let coeff = coeff_matrix(vertices);
    let dummy_coords = Array2::<f64>::zeros((3, 1));
    let (typearray, indexarray) = parse_dofcode(dofcodes);
    let mut out = [c64::new(0.0, 0.0); 3];
    let mut f = Array2::<c64>::zeros((3, 1));
    for idof in 0..dofcodes.len() {
        let (i1, j1, k1) = dof_ijk(typearray[idof], indexarray[idof], l_edge_ids, l_tri_ids);
        _eval_curlcurl_f_3d(&coeff.view(), &dummy_coords.view(), i1, j1, k1, dofcodes[idof], &mut f.view_mut());
        let (fx, fy, fz) = (f[[0, 0]], f[[1, 0]], f[[2, 0]]);
        for (r, o) in out.iter_mut().enumerate() {
            *o += etet[idof] * (um[r][0] * fx + um[r][1] * fy + um[r][2] * fz);
        }
    }
    out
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
    /// (3, n_quad, n_source) The source U at the strang(5) points of the triangles
    pub source: ArrayView3<'a, c64>,
}

/// The two Cartesian vectors ∇ₜ×∇ₜ×E and ∇ₜ∇ₜ·E of the tangential part of a quadratic field on a triangle, from the
/// field (3, 6) at its three vertices and the midpoints of the edges (0,1), (1,2), (0,2). Both are constant.
pub fn surface_second_derivatives(tv: &[V3; 3], e: &ArrayView2<c64>) -> (C3, C3) {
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
        e[[0, q]] * t[0] + e[[1, q]] * t[1] + e[[2, q]] * t[2]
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

/// Element and boundary terms of one tet, and the traces on its faces that are shared with another tet.
struct TetResidual {
    volume: f64,
    charge: f64,
    boundary: f64,
    size: f64,
    /// Per face and quadrature point: n×F (minus half of the sheet terms) and n·εr E, with the outward normal
    traces: [[[c64; 4]; N2D]; 4],
}

/// The squared terms of the residual error indicator of one solution, and the longest edge of every tet.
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
#[allow(clippy::too_many_arguments)]
pub fn compute_residuals(
    nodes: &ArrayView2<f64>,
    tets: &ArrayView2<i64>,
    tris: &ArrayView2<i64>,
    edges: &ArrayView2<i64>,
    efield: &ArrayView1<c64>,
    edge_lengths: &ArrayView1<f64>,
    areas: &ArrayView1<f64>,
    tet_to_edge: &ArrayView2<i64>,
    tet_to_tri: &ArrayView2<i64>,
    tri_to_edge: &ArrayView2<i64>,
    tri_to_tet: &ArrayView2<i64>,
    tet_to_field: &ArrayView2<i64>,
    er: &ArrayView1<c64>,
    ur: &ArrayView1<c64>,
    active: &ArrayView1<bool>,
    faces: &FaceConditions,
    k0: f64,
    dofcodes3d: &ArrayView1<i64>,
) -> Result<(Array2<f64>, Array1<f64>), String> {
    crate::pool::install(|| {
        let dpts_3d = keast(4);
        let dpts_2d = strang(5);
        let n_tets = tets.shape()[1];
        let codes = dofcodes3d.to_vec();
        let zero = c64::new(0.0, 0.0);
        let k02 = k0 * k0;
        let face_size = |itri: usize| {
            (0..3)
                .map(|e| edge_lengths[tri_to_edge[[e, itri]] as usize])
                .fold(f64::NEG_INFINITY, f64::max)
        };

        let results: Vec<TetResidual> = (0..n_tets)
            .into_par_iter()
            .map(|itet| {
                let size = (0..6)
                    .map(|e| edge_lengths[tet_to_edge[[e, itet]] as usize])
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut res = TetResidual {
                    volume: 0.0,
                    charge: 0.0,
                    boundary: 0.0,
                    size,
                    traces: [[[zero; 4]; N2D]; 4],
                };
                if !active[itet] {
                    return res;
                }
                let (erc, urc) = (er[itet], ur[itet]);
                let mut uinv = [[zero; 3]; 3];
                let mut ermat = [[zero; 3]; 3];
                for d in 0..3 {
                    uinv[d][d] = 1.0 / urc;
                    ermat[d][d] = erc;
                }
                let vertices = Array2::from_shape_fn((3, 4), |(r, v)| nodes[[r, tets[[v, itet]] as usize]]);
                let vv = vertices.view();
                let intpts = Array2::from_shape_fn((3, N3D), |(k, q)| {
                    (0..4).map(|v| dpts_3d[[v + 1, q]] * vertices[[k, v]]).sum::<f64>()
                });
                let g_node_ids = col(tets, itet);
                let triids = col(tet_to_tri, itet);
                let l_edge_ids = local_mapping(&g_node_ids, &gather_cols(edges, &col(tet_to_edge, itet)));
                let l_tri_ids = local_mapping(&g_node_ids, &gather_cols(tris, &triids));
                let xs = [0, 1, 2, 3].map(|v| vertices[[0, v]]);
                let ys = [0, 1, 2, 3].map(|v| vertices[[1, v]]);
                let zs = [0, 1, 2, 3].map(|v| vertices[[2, v]]);
                let tet_volume = compute_volume(&xs, &ys, &zs);
                let ef: Vec<c64> = tet_to_field.column(itet).iter().map(|&f| efield[f as usize]).collect();

                // Volume and charge residual
                let curl_curl = compute_curl_curl(&vv, &ef, &l_edge_ids, &l_tri_ids, &uinv, &codes);
                let field = compute_field(&intpts.view(), &vv, &ef, &l_edge_ids, &l_tri_ids, &codes);
                let div = compute_div(&intpts.view(), &vv, &ef, &l_edge_ids, &l_tri_ids, &ermat, &codes);
                let (mut r2, mut d2) = (0.0, 0.0);
                for q in 0..N3D {
                    let w = dpts_3d[[0, q]] * tet_volume;
                    for k in 0..3 {
                        r2 += w * (curl_curl[k] - k02 * erc * field[[k, q]]).norm_sqr();
                    }
                    d2 += w * div[q].norm_sqr();
                }
                // The rule has a negative weight, so a zero residual may round to a tiny negative number
                res.volume = zero_if_negative(size * size * r2);
                res.charge = zero_if_negative(size * size * k02 * d2);

                // The field at the quadrature points of the four faces
                let mut face_coords = Array2::<f64>::zeros((3, 4 * N2D));
                let tvs: Vec<[V3; 3]> = triids
                    .iter()
                    .map(|&t| [0, 1, 2].map(|v| col3(nodes, tris[[v, t as usize]] as usize)))
                    .collect();
                for (iface, tv) in tvs.iter().enumerate() {
                    for k in 0..3 {
                        for q in 0..N2D {
                            face_coords[[k, iface * N2D + q]] = (0..3).map(|v| dpts_2d[[v + 1, q]] * tv[v][k]).sum();
                        }
                    }
                }
                let e_face = compute_field(&face_coords.view(), &vv, &ef, &l_edge_ids, &l_tri_ids, &codes);
                let curl_face = compute_curl(&face_coords.view(), &vv, &ef, &l_edge_ids, &l_tri_ids, &codes);

                for iface in 0..4 {
                    let itri = triids[iface] as usize;
                    let kind = faces.kind[itri];
                    if kind == FACE_SKIP {
                        continue;
                    }
                    let tv = &tvs[iface];
                    // Outward normal: away from the vertex opposite to the face
                    let opposite = (0..4)
                        .find(|&v| (0..3).all(|t| tris[[t, itri]] != tets[[v, itet]]))
                        .expect("a tet has one vertex that is not on its face");
                    let outward = sub(&tv[0], &[xs[opposite], ys[opposite], zs[opposite]]);
                    let n = calc_inward_normal(&tv[0], &tv[1], &tv[2], &outward);
                    let nc: C3 = n.map(|v| c64::new(v, 0.0));
                    let has_condition = kind != FACE_JUMP;
                    let mut second_order: C3 = [zero; 3];
                    let abc2 = [faces.abc2[[0, itri]], faces.abc2[[1, itri]]];
                    if has_condition && (abc2[0] != zero || abc2[1] != zero) {
                        let mid = |a: usize, b: usize, k: usize| 0.5 * (tv[a][k] + tv[b][k]);
                        let pts = Array2::from_shape_fn((3, 6), |(k, p)| match p {
                            0..=2 => tv[p][k],
                            3 => mid(0, 1, k),
                            4 => mid(1, 2, k),
                            _ => mid(0, 2, k),
                        });
                        let e6 = compute_field(&pts.view(), &vv, &ef, &l_edge_ids, &l_tri_ids, &codes);
                        let (cc, gd) = surface_second_derivatives(tv, &e6.view());
                        second_order = [0, 1, 2].map(|k| abc2[0] * cc[k] - abc2[1] * gd[k]);
                    }
                    let islot = faces.source_index[itri];
                    let mut g2 = 0.0;
                    for q in 0..N2D {
                        let p = iface * N2D + q;
                        let e: C3 = [0, 1, 2].map(|k| e_face[[k, p]]);
                        let f: C3 = [0, 1, 2].map(|k| curl_face[[k, p]] / urc);
                        let mut nxf = cross_c(&nc, &f);
                        let en = dot_c(&nc, &e);
                        if has_condition {
                            let u: C3 = [0, 1, 2].map(|k| if islot < 0 { zero } else { faces.source[[k, q, islot as usize]] });
                            let un = dot_c(&nc, &u);
                            // Both tets of a sheet carry half of its current
                            let share = if kind == FACE_SHEET { 0.5 } else { 1.0 };
                            for k in 0..3 {
                                let imposed = faces.gamma[itri] * (e[k] - en * n[k]) + second_order[k] + (u[k] - un * n[k]);
                                nxf[k] -= share * imposed;
                            }
                        }
                        if kind == FACE_BOUNDARY {
                            g2 += dpts_2d[[0, q]] * nxf.iter().map(|v| v.norm_sqr()).sum::<f64>();
                        } else {
                            let dn = if kind == FACE_SHEET { zero } else { erc * en };
                            res.traces[iface][q] = [nxf[0], nxf[1], nxf[2], dn];
                        }
                    }
                    res.boundary += face_size(itri) * areas[itri] * g2;
                }
                res
            })
            .collect();

        // The jumps: the outward normals of the two tets are opposite, so the jump is the sum of the traces
        let interior: Vec<f64> = (0..n_tets)
            .into_par_iter()
            .map(|itet| {
                if !active[itet] {
                    return 0.0;
                }
                let mut total = 0.0;
                for iface in 0..4 {
                    let itri = tet_to_tri[[iface, itet]] as usize;
                    if faces.kind[itri] != FACE_JUMP && faces.kind[itri] != FACE_SHEET {
                        continue;
                    }
                    let Some(iadj) = (0..2)
                        .map(|j| tri_to_tet[[j, itri]])
                        .find(|&t| t != itet as i64 && t != MISSING_ID)
                        .map(|t| t as usize)
                    else {
                        continue;
                    };
                    let Some(iface_adj) = (0..4).find(|&j| tet_to_tri[[j, iadj]] == itri as i64) else {
                        continue;
                    };
                    let (own, other) = (&results[itet].traces[iface], &results[iadj].traces[iface_adj]);
                    let mut j2 = 0.0;
                    for q in 0..N2D {
                        let jump = |k: usize| (own[q][k] + other[q][k]).norm_sqr();
                        j2 += dpts_2d[[0, q]] * (jump(0) + jump(1) + jump(2) + k02 * jump(3));
                    }
                    total += 0.5 * face_size(itri) * areas[itri] * j2;
                }
                total
            })
            .collect();

        let mut out = Array2::<f64>::zeros((4, n_tets));
        for (itet, r) in results.iter().enumerate() {
            let terms = [r.volume, r.charge, interior[itet], r.boundary];
            if terms.iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "Non-finite value in the a-posteriori error estimate (tet {}, er = {}, ur = {})",
                    itet, er[itet], ur[itet]
                ));
            }
            for (k, v) in terms.into_iter().enumerate() {
                out[[k, itet]] = v;
            }
        }
        Ok((out, Array1::from_iter(results.iter().map(|r| r.size))))
    })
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
    efield: PyReadonlyArray1<c64>,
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
    source: PyReadonlyArray3<c64>,
    k0: f64,
    dofcodes3d: PyReadonlyArray1<i64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (no, te, tr, ed, ef) = (nodes.as_array(), tets.as_array(), tris.as_array(), edges.as_array(), efield.as_array());
    let (el, ar, tte, ttt) = (edge_lengths.as_array(), areas.as_array(), tet_to_edge.as_array(), tet_to_tri.as_array());
    let (rte, rtt, ttf) = (tri_to_edge.as_array(), tri_to_tet.as_array(), tet_to_field.as_array());
    let (e, u, ac, dc) = (er.as_array(), ur.as_array(), active.as_array(), dofcodes3d.as_array());
    let faces = FaceConditions {
        kind: face_kind.as_array(),
        gamma: face_gamma.as_array(),
        abc2: face_abc2.as_array(),
        source_index: source_index.as_array(),
        source: source.as_array(),
    };
    if faces.source.shape()[0] != 3 || faces.source.shape()[1] != N2D {
        return Err(PyValueError::new_err(format!("source must have shape (3, {N2D}, n)")));
    }
    let r = py.allow_threads(|| {
        compute_residuals(
            &no, &te, &tr, &ed, &ef, &el, &ar, &tte, &ttt, &rte, &rtt, &ttf, &e, &u, &ac, &faces, k0, &dc,
        )
    });
    let (terms, sizes) = r.map_err(PyValueError::new_err)?;
    Ok((terms.into_pyarray_bound(py), sizes.into_pyarray_bound(py)))
}

/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_compute_residuals, m)?)?;
    Ok(())
}
