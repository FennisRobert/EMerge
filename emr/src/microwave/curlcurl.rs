//! Nedelec-2 curl-curl stiffness and mass matrix assembly over tetrahedra.
use crate::compiled::ccbf::{_eval_curl_f_3d, _eval_f_3d, parse_dofcode};
use crate::mth::complex::{mat3_at, matinv, matmul_inplace, CM3};
use crate::mth::float::{det3, inv3, tet_coefficients, M3};
use crate::mth::index::{local_tet_to_edgeid, local_tet_to_triid};
use crate::mth::quadrature::keast;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

/// [Written by Claude] Keast rule of a curved element for its distortion |D - I|. The integrands are of a higher degree
/// than those of straight elements (rule 5) and rational. These limits keep the relative error of the element
/// matrices below about 1e-4.
pub fn curved_rule(distortion: f64) -> usize {
    match distortion {
        d if d < 0.05 => 6,
        d if d < 0.35 => 7,
        _ => 8,
    }
}

/// Tet vertex coordinates (3, 4) of tet itet.
pub fn tet_vertices(nodes: &ArrayView2<f64>, tets: &ArrayView2<i64>, itet: usize) -> Array2<f64> {
    Array2::from_shape_fn((3, 4), |(r, v)| nodes[[r, tets[[v, itet]] as usize]])
}

/// Normalised barycentric coefficient matrix (4, 4) and volume of a tet given its (3, 4) vertices.
pub fn bary_coeff(tet_vertices: &ArrayView2<f64>) -> (Array2<f64>, f64) {
    let txs = [0, 1, 2, 3].map(|v| tet_vertices[[0, v]]);
    let tys = [0, 1, 2, 3].map(|v| tet_vertices[[1, v]]);
    let tzs = [0, 1, 2, 3].map(|v| tet_vertices[[2, v]]);
    let (a, b, c, d, v) = tet_coefficients(&txs, &tys, &tzs);
    let rows = [a, b, c, d];
    (Array2::from_shape_fn((4, 4), |(r, m)| rows[r][m] / (6.0 * v)), v)
}

/// Global coordinates (3, N) of the barycentric quadrature points dpts (rows 1..5) in the tet.
pub fn quad_coords(tet_vertices: &ArrayView2<f64>, dpts: &ArrayView2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((3, dpts.ncols()), |(r, q)| {
        tet_vertices[[r, 0]] * dpts[[1, q]]
            + tet_vertices[[r, 1]] * dpts[[2, q]]
            + tet_vertices[[r, 2]] * dpts[[3, q]]
            + tet_vertices[[r, 3]] * dpts[[4, q]]
    })
}

/// Local (i, j, k) vertex indices of a tet DoF of the given type and index.
pub fn tet_dof_ijk(i_type: i64, i_index: i64, local_edge_map: &Array2<i64>, local_tri_map: &Array2<i64>) -> (usize, usize, usize) {
    let ii = i_index as usize;
    if i_type == 0 {
        (local_edge_map[[0, ii]] as usize, local_edge_map[[1, ii]] as usize, 0)
    } else {
        (
            local_tri_map[[0, ii]] as usize,
            local_tri_map[[1, ii]] as usize,
            local_tri_map[[2, ii]] as usize,
        )
    }
}

/// Nedelec-2 element stiffness ∫(Ms ∇×N_i)·∇×N_j dV and mass ∫(Mm N_i)·N_j dV matrices of one tet.
#[allow(clippy::too_many_arguments)]
pub fn ned2_tet_stiff_mass(
    tet_vertices: &ArrayView2<f64>,
    local_edge_map: &Array2<i64>,
    local_tri_map: &Array2<i64>,
    ms: &CM3,
    mm: &CM3,
    dofcodes: &[i64],
    typearry: &[i64],
    indexarry: &[i64],
) -> (Array2<c64>, Array2<c64>) {
    let ndof = dofcodes.len();
    let (coeff, v) = bary_coeff(tet_vertices);
    let dpts = keast(5);
    let coords = quad_coords(tet_vertices, &dpts);
    let weights = dpts.row(0).to_slice().unwrap();
    let n = coords.shape()[1];

    let mut all_fdof = Array3::<c64>::zeros((ndof, 3, n));
    let mut all_fdof_curl = Array3::<c64>::zeros((ndof, 3, n));
    let mut all_ms_fdof_curl_w = Array3::<c64>::zeros((ndof, 3, n));
    let mut all_mm_fdof_w = Array3::<c64>::zeros((ndof, 3, n));
    for idof in 0..ndof {
        let (i1, j1, k1) = tet_dof_ijk(typearry[idof], indexarry[idof], local_edge_map, local_tri_map);
        _eval_f_3d(
            &coeff.view(),
            &coords.view(),
            i1,
            j1,
            k1,
            dofcodes[idof],
            &mut all_fdof.index_axis_mut(ndarray::Axis(0), idof),
        );
        _eval_curl_f_3d(
            &coeff.view(),
            &coords.view(),
            i1,
            j1,
            k1,
            dofcodes[idof],
            &mut all_fdof_curl.index_axis_mut(ndarray::Axis(0), idof),
        );
        matmul_inplace(
            ms,
            &all_fdof_curl.index_axis(ndarray::Axis(0), idof),
            &mut all_ms_fdof_curl_w.index_axis_mut(ndarray::Axis(0), idof),
        );
        matmul_inplace(
            mm,
            &all_fdof.index_axis(ndarray::Axis(0), idof),
            &mut all_mm_fdof_w.index_axis_mut(ndarray::Axis(0), idof),
        );
        for c in 0..3 {
            for q in 0..n {
                all_ms_fdof_curl_w[[idof, c, q]] *= weights[q];
                all_mm_fdof_w[[idof, c, q]] *= weights[q];
            }
        }
    }

    let mut mat_stiff = Array2::<c64>::zeros((ndof, ndof));
    let mut mat_mass = Array2::<c64>::zeros((ndof, ndof));
    for idof1 in 0..ndof {
        for idof2 in idof1..ndof {
            let mut acc_s = c64::new(0.0, 0.0);
            let mut acc_m = c64::new(0.0, 0.0);
            for q in 0..n {
                acc_s += all_ms_fdof_curl_w[[idof1, 0, q]] * all_fdof_curl[[idof2, 0, q]]
                    + all_ms_fdof_curl_w[[idof1, 1, q]] * all_fdof_curl[[idof2, 1, q]]
                    + all_ms_fdof_curl_w[[idof1, 2, q]] * all_fdof_curl[[idof2, 2, q]];
                acc_m += all_mm_fdof_w[[idof1, 0, q]] * all_fdof[[idof2, 0, q]]
                    + all_mm_fdof_w[[idof1, 1, q]] * all_fdof[[idof2, 1, q]]
                    + all_mm_fdof_w[[idof1, 2, q]] * all_fdof[[idof2, 2, q]];
            }
            mat_stiff[[idof1, idof2]] = acc_s;
            mat_mass[[idof1, idof2]] = acc_m;
            mat_stiff[[idof2, idof1]] = acc_s;
            mat_mass[[idof2, idof1]] = acc_m;
        }
    }
    (mat_stiff * v, mat_mass * v)
}

/// [Written by Claude] D - I = Σ_e d_e ⊗ ∇φ_e of a curved element at a point with barycentric coordinates lam,
/// with φ_e = 4 λ_i λ_j the quadratic edge functions, d_e the displacements of the edge midpoints and grads the
/// gradients of the barycentric coordinates (K components).
pub fn displacement_gradient<const K: usize>(
    disp: &[[f64; 3]],
    vertices: &[(usize, usize)],
    grads: &[[f64; K]],
    lam: &[f64],
) -> [[f64; K]; 3] {
    let mut g = [[0.0; K]; 3];
    for (d, &(i, j)) in disp.iter().zip(vertices) {
        for k in 0..K {
            let dphi = 4.0 * (lam[i] * grads[j][k] + lam[j] * grads[i][k]);
            for r in 0..3 {
                g[r][k] += d[r] * dphi;
            }
        }
    }
    g
}

/// a^T m b for real a, b and a complex tensor m.
pub fn congruence(a: &M3, m: &CM3, b: &M3, scale: f64) -> CM3 {
    let mut out = [[c64::new(0.0, 0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                for l in 0..3 {
                    out[i][j] += m[k][l] * (a[k][i] * b[l][j] * scale);
                }
            }
        }
    }
    out
}

/// [Written by Claude] As ned2_tet_stiff_mass, for a curved element given by the displacements of its edge midpoints
/// (in the order of local_edge_map).
///
/// The basis functions of the straight element are mapped with the covariant Piola transform. This gives the
/// integrals over the straight element with the position dependent tensors D^T Ms D / det(D) and det(D) D^-1 Mm D^-T.
#[allow(clippy::too_many_arguments)]
pub fn ned2_tet_stiff_mass_curved(
    tet_vertices: &ArrayView2<f64>,
    displacements: &[[f64; 3]; 6],
    local_edge_map: &Array2<i64>,
    local_tri_map: &Array2<i64>,
    ms: &CM3,
    mm: &CM3,
    dofcodes: &[i64],
    typearry: &[i64],
    indexarry: &[i64],
) -> (Array2<c64>, Array2<c64>) {
    let ndof = dofcodes.len();
    let (coeff, v) = bary_coeff(tet_vertices);
    // The coefficients of bary_coeff are divided by |V|, so they have the sign of the orientation
    let l0 = coeff[[0, 0]] + (0..3).map(|r| coeff[[r + 1, 0]] * tet_vertices[[r, 0]]).sum::<f64>();
    let sign = l0.signum();
    let grads: [[f64; 3]; 4] = std::array::from_fn(|i| std::array::from_fn(|r| sign * coeff[[r + 1, i]]));
    let vertices: Vec<(usize, usize)> =
        (0..6).map(|e| (local_edge_map[[0, e]] as usize, local_edge_map[[1, e]] as usize)).collect();
    // D is linear, so its largest deviation is at a vertex
    let distortion = (0..4)
        .map(|k| {
            let g = displacement_gradient(displacements, &vertices, &grads, &std::array::from_fn::<f64, 4, _>(|i| (i == k) as u8 as f64));
            g.iter().flatten().map(|x| x * x).sum::<f64>().sqrt()
        })
        .fold(0.0, f64::max);
    let dpts = keast(curved_rule(distortion));
    let coords = quad_coords(tet_vertices, &dpts);
    let n = dpts.ncols();
    let tensors: Vec<(CM3, CM3)> = (0..n)
        .map(|q| {
            let lam: [f64; 4] = std::array::from_fn(|i| dpts[[1 + i, q]]);
            let mut d = displacement_gradient(displacements, &vertices, &grads, &lam);
            for (r, row) in d.iter_mut().enumerate() {
                row[r] += 1.0;
            }
            let det = det3(&d);
            let inv = inv3(&d);
            let inv_t: M3 = std::array::from_fn(|r| std::array::from_fn(|c| inv[c][r]));
            let w = dpts[[0, q]];
            (congruence(&d, ms, &d, w / det), congruence(&inv_t, mm, &inv_t, w * det))
        })
        .collect();

    // Basis functions are real: (ndof, n) vectors of their value and curl, with and without the tensor
    let mut f = Array2::<c64>::zeros((3, n));
    let mut values = vec![[0.0f64; 3]; ndof * n];
    let mut curls = vec![[0.0f64; 3]; ndof * n];
    for idof in 0..ndof {
        let (i1, j1, k1) = tet_dof_ijk(typearry[idof], indexarry[idof], local_edge_map, local_tri_map);
        _eval_f_3d(&coeff.view(), &coords.view(), i1, j1, k1, dofcodes[idof], &mut f.view_mut());
        (0..n).for_each(|q| values[idof * n + q] = std::array::from_fn(|r| f[[r, q]].re));
        _eval_curl_f_3d(&coeff.view(), &coords.view(), i1, j1, k1, dofcodes[idof], &mut f.view_mut());
        (0..n).for_each(|q| curls[idof * n + q] = std::array::from_fn(|r| f[[r, q]].re));
    }
    let apply = |m: &CM3, x: &[f64; 3]| -> [c64; 3] { std::array::from_fn(|r| m[r][0] * x[0] + m[r][1] * x[1] + m[r][2] * x[2]) };
    let dot = |a: &[c64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    let mut mat_stiff = Array2::<c64>::zeros((ndof, ndof));
    let mut mat_mass = Array2::<c64>::zeros((ndof, ndof));
    let mut row_s = vec![[c64::new(0.0, 0.0); 3]; n];
    let mut row_m = vec![[c64::new(0.0, 0.0); 3]; n];
    for i in 0..ndof {
        for q in 0..n {
            row_s[q] = apply(&tensors[q].0, &curls[i * n + q]);
            row_m[q] = apply(&tensors[q].1, &values[i * n + q]);
        }
        for j in i..ndof {
            let s: c64 = (0..n).map(|q| dot(&row_s[q], &curls[j * n + q])).sum::<c64>() * v;
            let m: c64 = (0..n).map(|q| dot(&row_m[q], &values[j * n + q])).sum::<c64>() * v;
            mat_stiff[[i, j]] = s;
            mat_stiff[[j, i]] = s;
            mat_mass[[i, j]] = m;
            mat_mass[[j, i]] = m;
        }
    }
    (mat_stiff, mat_mass)
}

/// Writes the COO row/col indices of a dense (n, n) element block with global indices into row-major slots.
pub fn write_block_rowcol<T: Copy>(indices: &[T], rows: &mut [T], cols: &mut [T]) {
    let n = indices.len();
    for a in 0..n {
        for b in 0..n {
            rows[a * n + b] = indices[a];
            cols[a * n + b] = indices[b];
        }
    }
}

type CooC = (Array1<c64>, Array1<c64>, Array1<i32>, Array1<i32>);

/// Assembles the COO (dataE, dataB, rows, cols) curl-curl and mass entries of all tets in tetids.
///
/// [Written by Claude] rows and cols are i32 (global DoF indices, the caller checks n_field < 2^31). With
/// with_indices false they are returned empty: a caller that already has the COO→CSC mapping of this assembly
/// only needs the values.
/// curved holds the sorted indices of the curved tets and the displacements (n, 6, 3) of their edge midpoints.
#[allow(clippy::too_many_arguments)]
pub fn _matrix_builder(
    nodes: &ArrayView2<f64>,
    tets: &ArrayView2<i64>,
    tris: &ArrayView2<i64>,
    edges: &ArrayView2<i64>,
    tet_to_field: &ArrayView2<i64>,
    tet_to_edge: &ArrayView2<i64>,
    tet_to_tri: &ArrayView2<i64>,
    ur: &ArrayView3<c64>,
    er: &ArrayView3<c64>,
    tetids: &ArrayView1<i64>,
    dofcodes: &ArrayView1<i64>,
    with_indices: bool,
    curved: Option<(ArrayView1<i64>, ArrayView3<f64>)>,
) -> CooC {
    crate::pool::install(|| {
        let codes = dofcodes.to_vec();
        let ndof = codes.len();
        let nsq = ndof * ndof;
        let nnz = tetids.len() * nsq;
        let (typearry, indexarry) = parse_dofcode(&codes);
        let nidx = if with_indices { nnz } else { 0 };
        let mut rows = vec![0i32; nidx];
        let mut cols = vec![0i32; nidx];
        let mut data_e = vec![c64::new(0.0, 0.0); nnz];
        let mut data_b = vec![c64::new(0.0, 0.0); nnz];
        // Without indices every tet gets an empty row/col chunk, so the zip still pairs tets with their values.
        let chunk = if with_indices { nsq.max(1) } else { 1 };
        let mut empty_r: Vec<Vec<i32>> = Vec::new();
        let mut empty_c: Vec<Vec<i32>> = Vec::new();
        let (row_chunks, col_chunks): (Vec<&mut [i32]>, Vec<&mut [i32]>) = if with_indices {
            (rows.chunks_mut(chunk).collect(), cols.chunks_mut(chunk).collect())
        } else {
            empty_r.resize(tetids.len(), Vec::new());
            empty_c.resize(tetids.len(), Vec::new());
            (empty_r.iter_mut().map(|v| v.as_mut_slice()).collect(), empty_c.iter_mut().map(|v| v.as_mut_slice()).collect())
        };
        row_chunks
            .into_par_iter()
            .zip(col_chunks.into_par_iter())
            .zip(data_e.par_chunks_mut(nsq.max(1)))
            .zip(data_b.par_chunks_mut(nsq.max(1)))
            .enumerate()
            .for_each(|(iassy, (((r, c), de), db))| {
                let itet = tetids[iassy] as usize;
                let urt = mat3_at(ur, itet);
                let ert = mat3_at(er, itet);
                let local_tri_map = local_tet_to_triid(tet_to_tri, tets, tris, itet);
                let local_edge_map = local_tet_to_edgeid(tet_to_edge, tets, edges, itet);
                let verts = tet_vertices(nodes, tets, itet);
                let position = curved.as_ref().and_then(|(ids, d)| {
                    let k = ids.as_slice().unwrap().binary_search(&(itet as i64)).ok()?;
                    Some(std::array::from_fn(|e| std::array::from_fn(|r| d[[k, e, r]])))
                });
                let (verts, urinv) = (verts.view(), matinv(&urt));
                let (esub, bsub) = match &position {
                    None => ned2_tet_stiff_mass(
                        &verts, &local_edge_map, &local_tri_map, &urinv, &ert, &codes, &typearry, &indexarry,
                    ),
                    Some(d) => ned2_tet_stiff_mass_curved(
                        &verts, d, &local_edge_map, &local_tri_map, &urinv, &ert, &codes, &typearry, &indexarry,
                    ),
                };
                if with_indices {
                    let indices: Vec<i32> = (0..ndof).map(|f| tet_to_field[[f, itet]] as i32).collect();
                    write_block_rowcol(&indices, r, c);
                }
                for (k, (e, b)) in esub.iter().zip(bsub.iter()).enumerate() {
                    de[k] = *e;
                    db[k] = *b;
                }
            });
        (Array1::from(data_e), Array1::from(data_b), Array1::from(rows), Array1::from(cols))
    })
}

#[pyfunction]
#[pyo3(name = "_matrix_builder", signature = (nodes, tets, tris, edges, tet_to_field, tet_to_edge, tet_to_tri, ur, er, tetids, dofcodes, with_indices = true, curved_tets = None, curved_displacements = None))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn py_matrix_builder<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    tets: PyReadonlyArray2<i64>,
    tris: PyReadonlyArray2<i64>,
    edges: PyReadonlyArray2<i64>,
    tet_to_field: PyReadonlyArray2<i64>,
    tet_to_edge: PyReadonlyArray2<i64>,
    tet_to_tri: PyReadonlyArray2<i64>,
    ur: PyReadonlyArray3<c64>,
    er: PyReadonlyArray3<c64>,
    tetids: PyReadonlyArray1<i64>,
    dofcodes: PyReadonlyArray1<i64>,
    with_indices: bool,
    curved_tets: Option<PyReadonlyArray1<i64>>,
    curved_displacements: Option<PyReadonlyArray3<f64>>,
) -> (
    Bound<'py, PyArray1<c64>>,
    Bound<'py, PyArray1<c64>>,
    Bound<'py, PyArray1<i32>>,
    Bound<'py, PyArray1<i32>>,
) {
    let (no, te, tr, ed) = (nodes.as_array(), tets.as_array(), tris.as_array(), edges.as_array());
    let (tf, tte, ttt) = (tet_to_field.as_array(), tet_to_edge.as_array(), tet_to_tri.as_array());
    let (u, e, ti, dc) = (ur.as_array(), er.as_array(), tetids.as_array(), dofcodes.as_array());
    let curved = match (&curved_tets, &curved_displacements) {
        (Some(t), Some(d)) => Some((t.as_array(), d.as_array())),
        _ => None,
    };
    let r = py.allow_threads(|| _matrix_builder(&no, &te, &tr, &ed, &tf, &tte, &ttt, &u, &e, &ti, &dc, with_indices, curved));
    (
        r.0.into_pyarray_bound(py),
        r.1.into_pyarray_bound(py),
        r.2.into_pyarray_bound(py),
        r.3.into_pyarray_bound(py),
    )
}

/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_matrix_builder, m)?)?;
    Ok(())
}
