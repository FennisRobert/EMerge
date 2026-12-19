// [Written by Claude] All code in this module was written by Claude (AI).
//! Load vectors of the magnetostatic vector potential formulation:
//! b_i = ∫ N_i · F dV + ∫ (∇×N_i) · G dV with F, G given at the quadrature points of every tet.
//! F is the current density term (μ0 J) and G the remanence term (μr⁻¹ Br) of permanent magnets.
use crate::compiled::ccbf::{_eval_curl_f_3d, _eval_f_3d, parse_dofcode};
use crate::microwave::curlcurl::{bary_coeff, quad_coords, tet_dof_ijk, tet_vertices};
use crate::mth::index::{local_tet_to_edgeid, local_tet_to_triid};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3};
use num_complex::Complex64 as c64;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

// [Written by Claude]
/// Assembles b (n_field) from F (3, nq, n) and G (3, nq, n) at the quadrature points dpts (5, nq) of the tets tetids.
#[allow(clippy::too_many_arguments)]
pub fn _source_builder(
    nodes: &ArrayView2<f64>,
    tets: &ArrayView2<i64>,
    tris: &ArrayView2<i64>,
    edges: &ArrayView2<i64>,
    tet_to_field: &ArrayView2<i64>,
    tet_to_edge: &ArrayView2<i64>,
    tet_to_tri: &ArrayView2<i64>,
    tetids: &ArrayView1<i64>,
    dofcodes: &ArrayView1<i64>,
    dpts: &ArrayView2<f64>,
    fvals: &ArrayView3<f64>,
    gvals: &ArrayView3<f64>,
    n_field: usize,
) -> Array1<f64> {
    crate::pool::install(|| {
        let codes = dofcodes.to_vec();
        let ndof = codes.len();
        let (typearry, indexarry) = parse_dofcode(&codes);
        let nq = dpts.ncols();
        let use_g = gvals.shape()[2] == tetids.len();
        let parts: Vec<(Vec<usize>, Vec<f64>)> = (0..tetids.len())
            .into_par_iter()
            .map(|iassy| {
                let itet = tetids[iassy] as usize;
                let verts = tet_vertices(nodes, tets, itet);
                let (coeff, v) = bary_coeff(&verts.view());
                let coords = quad_coords(&verts.view(), dpts);
                let local_tri_map = local_tet_to_triid(tet_to_tri, tets, tris, itet);
                let local_edge_map = local_tet_to_edgeid(tet_to_edge, tets, edges, itet);
                let mut f = Array2::<c64>::zeros((3, nq));
                let mut cf = Array2::<c64>::zeros((3, nq));
                let mut idx = Vec::with_capacity(ndof);
                let mut val = Vec::with_capacity(ndof);
                for idof in 0..ndof {
                    let (i1, j1, k1) = tet_dof_ijk(typearry[idof], indexarry[idof], &local_edge_map, &local_tri_map);
                    _eval_f_3d(&coeff.view(), &coords.view(), i1, j1, k1, codes[idof], &mut f.view_mut());
                    let mut acc = 0.0;
                    for q in 0..nq {
                        let w = dpts[[0, q]];
                        acc += w * (f[[0, q]].re * fvals[[0, q, iassy]] + f[[1, q]].re * fvals[[1, q, iassy]] + f[[2, q]].re * fvals[[2, q, iassy]]);
                    }
                    if use_g {
                        _eval_curl_f_3d(&coeff.view(), &coords.view(), i1, j1, k1, codes[idof], &mut cf.view_mut());
                        for q in 0..nq {
                            let w = dpts[[0, q]];
                            acc += w * (cf[[0, q]].re * gvals[[0, q, iassy]] + cf[[1, q]].re * gvals[[1, q, iassy]] + cf[[2, q]].re * gvals[[2, q, iassy]]);
                        }
                    }
                    idx.push(tet_to_field[[idof, itet]] as usize);
                    val.push(acc * v);
                }
                (idx, val)
            })
            .collect();
        let mut out = Array1::<f64>::zeros(n_field);
        for (idx, val) in parts {
            for (i, x) in idx.into_iter().zip(val) {
                out[i] += x;
            }
        }
        out
    })
}

// [Written by Claude]
#[pyfunction]
#[pyo3(name = "_source_builder")]
#[allow(clippy::too_many_arguments)]
fn py_source_builder<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    tets: PyReadonlyArray2<i64>,
    tris: PyReadonlyArray2<i64>,
    edges: PyReadonlyArray2<i64>,
    tet_to_field: PyReadonlyArray2<i64>,
    tet_to_edge: PyReadonlyArray2<i64>,
    tet_to_tri: PyReadonlyArray2<i64>,
    tetids: PyReadonlyArray1<i64>,
    dofcodes: PyReadonlyArray1<i64>,
    dpts: PyReadonlyArray2<f64>,
    fvals: PyReadonlyArray3<f64>,
    gvals: PyReadonlyArray3<f64>,
    n_field: usize,
) -> Bound<'py, PyArray1<f64>> {
    let (no, te, tr, ed) = (nodes.as_array(), tets.as_array(), tris.as_array(), edges.as_array());
    let (tf, tte, ttt) = (tet_to_field.as_array(), tet_to_edge.as_array(), tet_to_tri.as_array());
    let (ti, dc, dp, fv, gv) = (tetids.as_array(), dofcodes.as_array(), dpts.as_array(), fvals.as_array(), gvals.as_array());
    let r = py.allow_threads(|| _source_builder(&no, &te, &tr, &ed, &tf, &tte, &ttt, &ti, &dc, &dp, &fv, &gv, n_field));
    r.into_pyarray_bound(py)
}

// [Written by Claude]
/// Registers the functions of this file on the given Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_source_builder, m)?)?;
    Ok(())
}
