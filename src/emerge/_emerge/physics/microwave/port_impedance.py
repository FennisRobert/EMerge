# [Written by Claude] All code in this module was written by Claude (AI).
"""Converged characteristic impedance of TEM wave ports.

The modes of a port are solved on the triangles that the 3D mesh leaves on the port face. Their propagation constant
is right on a coarse face, but their characteristic impedance converges slowly: at the edges of a strip the field is
singular, and the adaptive refinement of the 3D mesh watches the S-parameters, which are normalized to the port mode
and hardly see Zo. A 100 ohm microstrip on 0.508 mm came out at 82 ohm (Zpv) on the 3D mesh.

Here the port face is copied into a mesh of its own and refined there (conforming longest-edge bisection where a
recovery estimate of the transverse field error is largest) until the impedance of the mode has converged. The
eigenproblem is the same as that of the modal analysis (same element space, same materials, same conductors); the
voltage and current are integrated along the same lines; the power is that of the mode on the fine face. Only the
characteristic impedance of the mode is replaced. The mode on the 3D mesh keeps its field, its propagation constant
and its normalization, so the excitation, the absorption and the S-parameters normalized to the port are unchanged
and fit the 3D mesh; the impedance enters the renormalization to a reference impedance and the reports.

The face is refined once per cross-section (ports with the same cross-section share it), at the highest frequency of
the sweep, and reused over the passes of the adaptive refinement. Over frequency the impedance on the 3D mesh is
multiplied by the ratio converged / 3D mesh, which is computed at the lowest and the highest frequency and in between
until linear interpolation holds to settings.mw_port_zo_tol / 2 (see _Ratio).

Switched on with settings.mw_port_zo_refine (off by default).
"""
from __future__ import annotations

import numpy as np
from loguru import logger

from ...const import C0, EPS0

_DORFLER = 0.5          # the triangles that carry this share of the estimated error are refined
_MIN_SHARE = 0.2        # ... and at least this share of the triangles, so every step refines the mesh visibly
_MIN_TRIS = 1000        # no convergence is declared on fewer triangles (a coarse face changes little per step)


# ---------------------------------------------------------------------------------------------------------------
# a port face as a mesh of its own
# ---------------------------------------------------------------------------------------------------------------
def _surface_mesh(nodes: np.ndarray, tris: np.ndarray, normal: np.ndarray):
    """A SurfaceMesh built from node coordinates (3, N) and triangles (3, M) instead of a selection of a Mesh3D."""
    from ...mesh3d import SurfaceMesh

    class _FaceMesh(SurfaceMesh):
        def __init__(self, nodes, tris, normal):
            tris = np.sort(np.asarray(tris, dtype=int), axis=0)   # update() keys the edges by (low, high) node
            self._tri_ids = np.arange(tris.shape[1])
            self.normals = np.repeat(np.asarray(normal, float).reshape(3, 1), tris.shape[1], axis=1)
            self.original = None
            self.original_tris = tris
            self.old_new_node_map = {i: i for i in range(nodes.shape[1])}
            self.nodes = np.asarray(nodes, float)
            self.tris = tris
            self.edge_centers = np.array([])
            self.edge_tris = np.array([])
            self.n_nodes = self.nodes.shape[1]
            self.n_tris = self.tris.shape[1]
            self.n_edges = -1
            self.areas = np.array([])
            self.centroids = np.array([])
            self.tri_to_edge = np.array([])
            self.edge_to_tri = dict()
            self.update()

    return _FaceMesh(nodes, tris, normal)


# [Written by Claude]
class _Bisection:
    """Triangles in 3D with conforming longest-edge bisection (Rivara). Every triangle keeps the material of the
    triangle it was cut from (mat); conductor edges stay conductor edges; the new node of a curved conductor edge
    goes onto its curve (project(point, curve))."""

    def __init__(self, nodes: np.ndarray, tris: np.ndarray, mat: np.ndarray, pec_edges: set, curve: dict,
                 project=None):
        self.p = [np.asarray(nodes[:, i], float) for i in range(nodes.shape[1])]
        self.T = [tuple(int(v) for v in t) for t in np.asarray(tris).T]
        self.mat = [int(m) for m in mat]
        self.alive = [True] * len(self.T)
        self.pec = set(pec_edges)
        self.curve = dict(curve)
        self.project = project
        self.e2t: dict = {}
        self.lng: list = []
        for t, tri in enumerate(self.T):
            self._link(t, tri)

    @staticmethod
    def _key(a, b):
        return (a, b) if a < b else (b, a)

    def _link(self, t, tri):
        a, b, c = tri
        for p, q in ((a, b), (b, c), (c, a)):
            self.e2t.setdefault(self._key(p, q), set()).add(t)
        P = self.p
        lab = float(np.sum((P[a] - P[b]) ** 2))
        lbc = float(np.sum((P[b] - P[c]) ** 2))
        lca = float(np.sum((P[c] - P[a]) ** 2))
        if lab >= lbc and lab >= lca:
            o = (a, b, c)
        elif lbc >= lca:
            o = (b, c, a)
        else:
            o = (c, a, b)
        if t == len(self.lng):
            self.lng.append(o)
        else:
            self.lng[t] = o

    def _halve(self, t, key, m):
        a, b, c = self.T[t]
        for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
            if self._key(p, q) == key:
                break
        self.alive[t] = False
        for u, v in ((a, b), (b, c), (c, a)):
            self.e2t[self._key(u, v)].discard(t)
        for tri in ((p, m, r), (m, q, r)):
            self.T.append(tri)
            self.mat.append(self.mat[t])
            self.alive.append(True)
            self._link(len(self.T) - 1, tri)

    def split(self, t, depth=0):
        if not self.alive[t] or depth > 60:
            return
        a, b, _ = self.lng[t]
        key = self._key(a, b)
        # the neighbour across the longest edge is cut on that same edge: first make it its longest one
        for _ in range(60):
            others = [o for o in self.e2t.get(key, ()) if o != t and self.alive[o]]
            if not others:
                break
            o = others[0]
            oa, ob, _ = self.lng[o]
            if self._key(oa, ob) == key:
                break
            self.split(o, depth + 1)
        m = len(self.p)
        mid = (self.p[a] + self.p[b]) / 2
        if key in self.pec:
            self.pec.add(self._key(a, m))
            self.pec.add(self._key(b, m))
            c = self.curve.get(key)
            if c is not None:
                if self.project is not None:
                    mid = np.asarray(self.project(mid, c), float)
                self.curve[self._key(a, m)] = c
                self.curve[self._key(b, m)] = c
        self.p.append(mid)
        for o in [q for q in self.e2t.get(key, ()) if self.alive[q]]:
            self._halve(o, key, m)

    def living(self) -> list[int]:
        return [i for i in range(len(self.T)) if self.alive[i]]

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keep = self.living()
        return np.array(self.p).T, np.array([self.T[i] for i in keep]).T, np.array([self.mat[i] for i in keep])


# [Written by Claude]
def _gmsh_projector(mesh, edge_curve: dict):
    """project(point, curve) onto a curved gmsh curve, or None when the conductors are straight (or gmsh has no
    model). Mesh coordinates are gmsh coordinates times a scale, found from one curve."""
    curves = {c for c in edge_curve.values() if c is not None}
    if not curves:
        return None
    try:
        import gmsh
        curved = {c for c in curves if gmsh.model.getType(1, int(c)) != "Line"}
    except Exception:  # noqa: BLE001
        return None
    if not curved:
        return None
    scale = 1.0
    try:
        c0 = next(iter(curved))
        bb = np.array(gmsh.model.getBoundingBox(1, int(c0)), float)
        pts = mesh.nodes[:, np.unique(mesh.edges[:, mesh.etag_to_edge[int(c0)]].ravel())]
        ext_g, ext_m = float(np.max(bb[3:] - bb[:3])), float(np.max(np.ptp(pts, axis=1)))
        if ext_g > 0 and ext_m > 0:
            scale = ext_m / ext_g
    except Exception:  # noqa: BLE001
        pass

    def project(p, c):
        if c not in curved:
            return p
        try:
            q, _ = gmsh.model.getClosestPoint(1, int(c), list(np.asarray(p, float) / scale))
            return np.asarray(q, float) * scale
        except Exception:  # noqa: BLE001
            return p
    return project


# [Written by Claude]
def _eig_near(A, B, solve_ids: np.ndarray, shifts: list[float], kmax2: float) -> tuple[np.ndarray, np.ndarray]:
    """The modes A x = λ B x (λ = -β²) next to the known λ of the modes (shifts), with one factorization: on the
    refined face the propagation constants are known to within a few 0.1 %, so a shift-invert Arnoldi search for
    len(shifts) modes converges in a few iterations (also on the unrefined face, where the shifts are its own
    modes). Returns no modes where the search fails (the caller then
    takes the general boundary mode solver)."""
    from scipy.sparse.linalg import splu, eigs, LinearOperator, ArpackNoConvergence

    ids = np.asarray(solve_ids)
    n = ids.shape[0]
    empty = (np.zeros(0, complex), np.zeros((n, 0), complex))
    if n < 3 * len(shifts) + 10:
        return empty
    Ar = A.tocsc()[ids][:, ids].tocsc()
    Br = B.tocsc()[ids][:, ids].tocsc()
    sigma = float(np.mean(shifts)) * (1 + 1e-3)
    try:
        lu = splu((Ar - sigma * Br).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01,
                  options=dict(SymmetricMode=True))
        op = LinearOperator(Ar.shape, matvec=lambda x: lu.solve(Br @ x), dtype=np.complex128)
        k = len(shifts)
        theta, v = eigs(op, k=k, which="LM", ncv=min(n - 1, max(2 * k + 1, 8)), tol=1e-9)
    except (RuntimeError, ArpackNoConvergence):
        return empty
    lam = sigma + 1.0 / theta
    keep = np.isfinite(lam) & (-lam.real > 1e-4 * kmax2) & (-lam.real < 2 * kmax2)
    lam, v = lam[keep], v[:, keep]
    Ax, Bx = Ar @ v, Br @ v
    res = np.linalg.norm(Ax - Bx * lam[None, :], axis=0) / (
        np.linalg.norm(Ax, axis=0) + np.abs(lam) * np.linalg.norm(Bx, axis=0) + 1e-300)
    ok = res < 1e-6
    return lam[ok], v[:, ok]


# ---------------------------------------------------------------------------------------------------------------
# the modes of a face and their impedance
# ---------------------------------------------------------------------------------------------------------------
# [Written by Claude]
class PortFace:
    """The port face of a wave port as a mesh of its own, with the materials, conductors and integration lines of
    its modal analysis, refined until the impedance of its TEM mode(s) has converged."""

    def __init__(self, mw, port, itri_port: np.ndarray, er: np.ndarray, ur: np.ndarray, cond: np.ndarray,
                 inward_normal: np.ndarray):
        mesh = mw.mesh
        self.mw, self.port = mw, port
        self.normal = np.asarray(inward_normal, float)
        itri = np.asarray(itri_port, int)
        tris = mesh.tris[:, itri]
        used = np.unique(tris.ravel())
        remap = -np.ones(mesh.nodes.shape[1], int)
        remap[used] = np.arange(len(used))
        # materials per original triangle (the refined triangles index into these)
        self.er0, self.ur0, self.cond0 = er[:, :, itri].copy(), ur[:, :, itri].copy(), np.asarray(cond)[itri].copy()
        limit = min(mw._settings.mw_3d_peclim, mw._settings.mw_3d_surfimplim)
        self.pec_mat = np.abs(self.cond0) > limit
        # conductor edges: edges of the conductor boundary conditions on the face
        pec_edges, edge_curve = set(), {}
        conductor_edges = set()
        for bc in mw.bc.get_conductors():
            if len(bc.tags) == 0:
                continue
            conductor_edges |= set(mesh.tri_to_edge[:, mesh.get_triangles(bc.tags)].ravel().tolist())
        curve_of = {}
        for tag, el in getattr(mesh, "etag_to_edge", {}).items():
            for e in el:
                curve_of[int(e)] = int(tag)
        for e in set(mesh.tri_to_edge[:, itri].ravel().tolist()):
            a, b = remap[mesh.edges[:, e]]
            if a < 0 or b < 0:
                continue
            key = (min(a, b), max(a, b))
            if e in conductor_edges:
                pec_edges.add(key)
            if e in curve_of:
                edge_curve[key] = curve_of[e]
        self.mesh = _Bisection(mesh.nodes[:, used], remap[tris], np.arange(len(itri)), pec_edges,
                               {k: v for k, v in edge_curve.items() if k in pec_edges},
                               _gmsh_projector(mesh, edge_curve))
        self.history: list[dict] = []
        self.converged = False

    def rebind(self, new: "PortFace") -> "PortFace":
        """This refined face for another simulation or port of the same cross-section: the mesh, its materials and
        the refinement history move to new (built for the new model), which takes the new model's integration lines
        and solver; this face lets go of its old model."""
        new.mesh, new.er0, new.ur0, new.cond0, new.pec_mat = self.mesh, self.er0, self.ur0, self.cond0, self.pec_mat
        new.history, new.converged = self.history, self.converged
        if new.mw is not self.mw:
            new.mesh.project = None      # the gmsh model of the old simulation is gone
        return new

    # -----------------------------------------------------------------------------------------------------------
    def _materials(self, mat: np.ndarray, k0: float):
        er = self.er0[:, :, mat].copy()
        ur = self.ur0[:, :, mat].copy()
        loss = -1j * self.cond0[mat] / (k0 * C0 * EPS0)
        for i in range(3):
            er[i, i, :] = er[i, i, :] + loss
        return er, ur

    def solve(self, k0: float, betas: list[complex]) -> dict:
        """The modes nearest to the propagation constants betas on the current face mesh: their impedance (in the
        port's definition), the field and the data of the error estimate."""
        from ...elements.nedleg2 import NedelecLegrange2
        from .assembly.emr_microwave import generelized_eigenvalue_matrix
        from .port_functions import compute_avg_power_flux, compute_modal_power_flux
        from .bcs.port_bcs import WavePort

        mw, port = self.mw, self.port
        nodes, tris, mat = self.mesh.arrays()
        smesh = _surface_mesh(nodes, tris, self.normal)
        edges = nodes[:, tris] - np.roll(nodes[:, tris], 1, axis=1)
        self._hmin = max(float(np.min(np.linalg.norm(edges, axis=0))), 1e-9 * float(np.ptp(nodes)))
        nlf = NedelecLegrange2(smesh, port.cs, mw.dofset)
        er, ur = self._materials(mat, k0)
        A, B = generelized_eigenvalue_matrix(nlf, er, ur, port.cs._basis, k0)
        # the conductors are PEC, as in Assembler.assemble_bma_matrices
        pec_ids = list(nlf.tri_to_field[:, self.pec_mat[mat]].ravel())
        for a, b in self.mesh.pec:
            ie = smesh.inv_edges.get((a, b))
            if ie is not None:
                pec_ids.extend(nlf.edge_to_field[:, ie])
        edge_pos, face_pos = mw.dofset.unmatched_gradients()
        for i in edge_pos:
            pec_ids.extend(nlf.edge_to_field[i, :])
        for j in face_pos:
            pec_ids.extend(nlf.tri_to_field[3 * nlf.dofset2d.n_edge_dofs + j, :])
        pec = np.zeros(nlf.n_field, bool)
        pec[np.asarray(pec_ids, int)] = True
        solve_ids = np.flatnonzero(~pec)
        kmax2 = float(np.real(k0 ** 2 * np.max(er) * np.max(ur)))
        shifts = [-(complex(b) ** 2).real for b in betas]
        vals, vecs = _eig_near(A, B, solve_ids, shifts, kmax2)
        if vals.shape[0] < len(betas):
            vals, vecs, _ = mw.solveroutine.eig_boundary(A, B, solve_ids, len(betas), shifts, kmax2,
                                                         None, keep_evanescent=False)
        found = np.emath.sqrt(-vals)
        found = np.where(np.imag(found) > 0, np.conj(found), found)
        out = {"z": [], "beta": [], "fields": [], "nlf": nlf, "mat": mat, "smesh": smesh}
        taken = set()
        for b in betas:
            order = [i for i in np.argsort(np.abs(found - b)) if i not in taken]
            if not order:     # the eigen solver found fewer modes than asked for
                out["z"].append(None)
                continue
            i = int(order[0])
            taken.add(i)
            beta = found[i]
            Emode = np.zeros((nlf.n_field,), dtype=np.complex128)
            Emode[solve_ids] = vecs[:, i]
            Emode[: nlf.n_xy] = Emode[: nlf.n_xy] / beta
            Emode[nlf.n_xy:] = Emode[nlf.n_xy:] * 1j
            fE = nlf.interpolate_Ef(Emode)
            fH = nlf.interpolate_Hf(Emode, k0, ur, beta)
            if isinstance(port, WavePort):
                power = abs(compute_modal_power_flux(nlf, fE, fH, self.normal))
            else:
                power = abs(compute_avg_power_flux(nlf, fE, fH, self.normal))
            s = 1 / np.sqrt(power)
            fE = nlf.interpolate_Ef(Emode * s)
            fH = nlf.interpolate_Hf(Emode * s, k0, ur, beta)
            out["z"].append(self._impedance(fE, fH))
            out["beta"].append(beta)
            out["fields"].append(fE)
        return out

    def _impedance(self, fE, fH) -> float | None:
        """The impedance of a mode of 1 W in the port's definition, along the integration lines of its analysis."""
        port = self.port
        kind = port.impedance_definition
        v = i = None
        if "V" in kind:
            if not port.voltage_integration_line:
                return None
            # the line of the analysis, in segments fine enough for the refined face (the field is singular at the
            # edge of a conductor where the line may start)
            v = abs(self._fine(port.voltage_integration_line[0]).line_integral(fE))
        if "I" in kind:
            if not port.current_integration_line:
                return None
            i = abs(self._fine(port.current_integration_line[0]).line_integral(fH.calcHxy))
        if kind == "PV":
            return float(v ** 2 / 2)
        if kind == "PI":
            return float(2 / i ** 2)
        return float(v / i)

    def _fine(self, line):
        """The integration line with segments no longer than the smallest edge of the face mesh."""
        cache = getattr(self, "_fine_lines", None)
        if cache is None:
            cache = self._fine_lines = {}
        n = max(1, int(np.ceil(np.max(np.hypot(np.hypot(line.dxs, line.dys), line.dzs)) / self._hmin)))
        if (id(line), n) not in cache:
            cache[(id(line), n)] = line.subsample(n) if n > 1 else line
        return cache[(id(line), n)]

    def _indicator(self, sol: dict) -> np.ndarray:
        """Recovery estimate of the transverse field error per triangle: the field of each triangle near its corners
        against the area weighted mean of the triangles of the same material at that corner, in the energy norm."""
        smesh, mat = sol["smesh"], sol["mat"]
        P, T = smesh.nodes, smesh.tris
        M = T.shape[1]
        cen = P[:, T].mean(axis=1)                                  # (3, M)
        eta = np.zeros(M)
        area = smesh.areas
        eps = np.real(self.er0[0, 0, mat])
        for fE in sol["fields"]:
            vals = []
            for k in range(3):
                q = 0.98 * P[:, T[k]] + 0.02 * cen
                vals.append(fE.calcExy(q[0], q[1], q[2]))           # (3, M)
            key = T * (int(mat.max()) + 1) + mat[None, :]           # (node, material) pairs
            uk, inv = np.unique(key.ravel(), return_inverse=True)
            inv = inv.reshape(3, M)
            acc = np.zeros((3, len(uk)), complex)
            w = np.zeros(len(uk))
            for k in range(3):
                np.add.at(w, inv[k], area)
                for c in range(3):
                    np.add.at(acc[c], inv[k], area * vals[k][c])
            mean = acc / np.maximum(w, 1e-300)
            e = np.zeros(M)
            for k in range(3):
                d = vals[k] - mean[:, inv[k]]
                e += np.sum(np.abs(d) ** 2, axis=0)
            eta += eps * area * e
        eta[self.pec_mat[mat]] = 0.0
        return eta

    # -----------------------------------------------------------------------------------------------------------
    def converge(self, k0: float, betas: list[complex], tol: float, max_tris: int) -> list[float | None]:
        """Refines the face until the impedance of every mode has converged to tol."""
        hist = []
        while True:
            sol = self.solve(k0, betas)
            z = sol["z"]
            n = sol["smesh"].n_tris
            hist.append(z)
            self.history.append({"triangles": n, "z": list(z)})
            if any(v is None for v in z):
                if len(hist) > 1 and all(v is not None for v in hist[-2]):
                    logger.warning(f"{self.port}: no mode found on the port face at {n} triangles, "
                                   "keeping the impedance of the previous step")
                    return [float(v) for v in hist[-2]]
                return z
            # each step adds 25-35 % triangles and the impedance wanders by a few 0.1 % from step to step
            # (the voltage line may start at the edge of a strip): converged when it changed less than tol over
            # two steps (about twice the triangles), at two steps in a row
            if len(hist) >= 4 and n >= _MIN_TRIS and all(
                    max(abs(hist[-j][m] - hist[-j - 2][m]) / abs(hist[-j][m]) for m in range(len(z))) < tol
                    for j in (1, 2)):
                break
            if n >= max_tris:
                logger.warning(f"{self.port}: port impedance not converged at {n} triangles "
                               f"(last change {abs(hist[-1][0] - hist[-2][0]) / hist[-1][0]:.2%})")
                break
            eta = self._indicator(sol)
            order = np.argsort(-eta)
            cum = np.cumsum(eta[order])
            nmark = max(int(np.searchsorted(cum, _DORFLER * cum[-1])) + 1, int(_MIN_SHARE * len(eta)))
            marked = order[:nmark]
            alive = self.mesh.living()
            for t in marked:
                self.mesh.split(alive[int(t)])
        return [float(v) for v in hist[-1]]


# ---------------------------------------------------------------------------------------------------------------
# entry from Microwave3D.modal_analysis
# ---------------------------------------------------------------------------------------------------------------
def _shape_key(mw, port, itri_port, er: np.ndarray, cond: np.ndarray) -> tuple:
    """A port face independent of how it is meshed: its area, the principal second moments of area, the area share
    of each material, the length of its conductor edges, its centroid, normal and integration lines (rounded). The
    refined face is kept under this key over the passes of the adaptive refinement (and on disk over runs, see
    settings.mw_port_zo_cache_dir)."""
    mesh = mw.mesh
    itri = np.asarray(itri_port)
    P = mesh.nodes[:, mesh.tris[:, itri]]                   # (3, 3 corners, M)
    a = mesh.areas[itri]
    area = float(np.sum(a))
    g = P.mean(axis=1)                                      # (3, M)
    c = (g * a).sum(axis=1, keepdims=True) / area
    d = g - c
    J = (d * a) @ d.T
    for k in range(3):
        e = P[:, k, :] - g
        J += (e * a) @ e.T / 12
    mom = np.sort(np.linalg.eigvalsh(J))[1:] / area ** 2   # the in-plane moments (the normal one is 0)
    eps = np.round(np.real(er[0, 0, itri]), 6)
    mats = tuple(sorted((float(e), round(float(np.sum(a[eps == e])) / area, 3)) for e in np.unique(eps)))
    conductors = set()
    for bc in mw.bc.get_conductors():
        if len(bc.tags) > 0:
            conductors.update(mesh.tri_to_edge[:, mesh.get_triangles(bc.tags)].ravel().tolist())
    face_edges = set(mesh.tri_to_edge[:, itri].ravel().tolist()) & conductors
    pec_len = float(sum(mesh.edge_lengths[e] for e in face_edges)) / np.sqrt(area)
    ncond = int(np.sum(np.abs(cond[itri]) > 1e6))

    def r3(x):
        return float(f"{x:.3g}")
    # where the face lies and its lines (the refined face is a mesh in place, and the impedance depends on the lines)
    grid = 1e-3 * np.sqrt(r3(area))

    def at(x):
        return tuple(int(v) for v in np.round(np.asarray(x, float) / grid))
    n = np.asarray(port.cs._basis, float)[:, 2]
    lines = []
    for ln in list(port.voltage_integration_line or [])[:1] + list(port.current_integration_line or [])[:1]:
        lines.append(at([ln.xs[0], ln.ys[0], ln.zs[0]]) + at([ln.xs[-1], ln.ys[-1], ln.zs[-1]]))
    return (port.impedance_definition, r3(area), tuple(r3(m) for m in mom), mats, r3(pec_len), ncond > 0,
            at(c.ravel()), tuple(np.round(n, 3).tolist()), tuple(lines))


def _mesh_key(mw, itri_port) -> tuple:
    """The 3D mesh of the port face: the ratio of the converged to the 3D-mesh impedance holds while it is the same."""
    nodes = mw.mesh.nodes[:, np.unique(mw.mesh.tris[:, itri_port])]
    return (len(itri_port), hash(np.round(nodes, 12).tobytes()))


# The refined faces by cross-section, kept over simulations of one process (the passes of an adaptive refinement may
# each set up the model anew); the oldest are dropped beyond 32.
_SHAPES: dict[tuple, "_Shape"] = {}


# [Written by Claude]
def _cache_file(settings, skey) -> str | None:
    import hashlib
    import os
    d = getattr(settings, "mw_port_zo_cache_dir", "") or ""
    if not d:
        return None
    return os.path.join(d, "zo_" + hashlib.sha1(repr(skey).encode()).hexdigest()[:20] + ".npz")


# [Written by Claude]
def _save_shape(path: str, shape: "_Shape", skey, tol: float) -> None:
    """The converged face and its impedances, without pickles (np.savez with plain arrays), written atomically."""
    import json
    import os
    f = shape.face
    m = f.mesh
    nodes, tris, mat = m.arrays()
    pec = np.array(sorted(m.pec), int).reshape(-1, 2)
    ks = sorted(shape.fine)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, key=np.array(repr(skey)), tol=np.array(tol), nodes=nodes, tris=tris, mat=mat, pec=pec,
                 er0=f.er0, ur0=f.ur0, cond0=f.cond0, pec_mat=f.pec_mat,
                 history=np.array(json.dumps(f.history)), k=np.array(ks, float),
                 z=np.array([shape.fine[k] for k in ks], float).reshape(len(ks), -1))
        os.replace(tmp, path)
    except OSError as err:
        logger.debug(f"port impedance cache not written ({err})")


# [Written by Claude]
def _load_shape(path: str, face: "PortFace", skey, tol: float) -> "_Shape | None":
    """A face converged in an earlier run with the same key, at a tolerance at least as tight as tol."""
    import json
    import os
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as d:
            if str(d["key"]) != repr(skey) or float(d["tol"]) > tol * (1 + 1e-9):
                return None
            face.mesh = _Bisection(d["nodes"], d["tris"], d["mat"], {tuple(int(v) for v in e) for e in d["pec"]}, {})
            face.er0, face.ur0, face.cond0, face.pec_mat = d["er0"], d["ur0"], d["cond0"], d["pec_mat"]
            face.history = json.loads(str(d["history"]))
            face.converged = True
            shape = _Shape(face)
            shape.fine = {float(k): [float(v) for v in z] for k, z in zip(d["k"], d["z"])}
    except Exception as err:  # noqa: BLE001  (a damaged or old file: converge anew)
        logger.debug(f"port impedance cache not read ({err})")
        return None
    shape.tol = float(tol)
    return shape


# [Written by Claude]
class _Shape:
    """A cross-section: its refined face and the converged impedance at the frequencies where it was solved."""

    def __init__(self, face: "PortFace"):
        self.face = face
        self.fine: dict[float, list] = {}       # k0 -> converged Z0 per mode
        self.file: str | None = None            # the disk cache (settings.mw_port_zo_cache_dir)
        self.key = None
        self.tol = None

    def z(self, k0: float, betas: list[complex], tol: float, max_tris: int, port) -> list | None:
        """The converged impedance at k0 (the face is refined at the first frequency asked, see _Ratio)."""
        if k0 not in self.fine:
            if not self.face.converged:
                z = self.face.converge(k0, betas, tol, max_tris)
                self.face.converged = all(v is not None for v in z)
                if self.face.converged:
                    logger.info(f"Port {port.port_number}: impedance converged on the port face at "
                                f"{k0 * C0 / 2 / np.pi / 1e9:.4g} GHz ({self.face.history[-1]['triangles']} triangles): "
                                + ", ".join(f"{v:.4g}" for v in z) + f" ohm ({port.impedance_definition})")
            else:
                z = self.face.solve(k0, betas)["z"]
            if any(v is None for v in z):
                return None
            self.fine[k0] = list(z)
            if self.file and self.face.converged:
                _save_shape(self.file, self, self.key, tol)
        return self.fine[k0]


# [Written by Claude]
class _Ratio:
    """The ratio converged / 3D-mesh impedance of a port over frequency, on one 3D mesh of its face.

    It is computed at the lowest and the highest frequency and, where linear interpolation between two computed
    frequencies misses the ratio in their middle by more than tol/2, also in the middle (recursively). Between the
    computed frequencies it is interpolated linearly. The 3D-mesh impedance at a frequency is that of the unrefined
    copy of the face (the same triangles, materials and lines as the modal analysis)."""

    def __init__(self, coarse: "PortFace"):
        self.coarse = coarse
        self.k: list[float] = []
        self.r: list[list[float]] = []
        # direct: the values are the converged impedance itself, not a ratio (see build)
        self.direct = False

    def _at(self, shape: _Shape, k: float, betas, settings, port):
        zf = shape.z(k, betas, settings.mw_port_zo_tol, settings.mw_port_zo_max_tris, port)
        if zf is None or self.direct:
            return zf
        zc = self.coarse.solve(k, betas)["z"]
        if any(v is None for v in zc):
            return None
        return [a / b for a, b in zip(zf, zc)]

    def build(self, shape: _Shape, kmin: float, kmax: float, k0: float, beta0, z0_3d, settings, port) -> bool:
        """Computes the ratio over [kmin, kmax]; the modes there are found near beta0 * k / k0.

        The ratio needs the unrefined copy of the face to reproduce the impedance z0_3d of the modal analysis at k0.
        Where it does not (the analysis solved the face differently, for example curved), the converged impedance
        itself is interpolated over frequency, with the same check in the middle."""
        def betas(k):
            return [b * k / k0 for b in beta0]
        tol = settings.mw_port_zo_tol
        zc = self.coarse.solve(k0, betas(k0))["z"]
        if any(v is None for v in zc) or max(abs(a - abs(b)) / abs(b) for a, b in zip(zc, z0_3d)) > tol:
            self.direct = True
        # the face is refined at the highest frequency, where the field is most concentrated
        pts = {}
        for k in (kmax, kmin):
            r = self._at(shape, k, betas(k), settings, port)
            if r is None:
                return False
            pts[k] = r
        todo = [(kmin, kmax, 0)]
        while todo:
            a, b, depth = todo.pop()
            if b / a < 1.02 or depth > 6:
                continue
            m = (a + b) / 2
            r = self._at(shape, m, betas(m), settings, port)
            if r is None:
                return False
            pts[m] = r
            guess = [(ra + rb) / 2 for ra, rb in zip(pts[a], pts[b])]
            if max(abs(g - v) / v for g, v in zip(guess, r)) > tol / 2:
                todo += [(a, m, depth + 1), (m, b, depth + 1)]
        self.k = sorted(pts)
        self.r = [pts[k] for k in self.k]
        return True

    def __call__(self, k0: float) -> list[float]:
        return [float(np.interp(k0, self.k, [r[i] for r in self.r])) for i in range(len(self.r[0]))]


# [Written by Claude]
def refine_port_impedance(mw, port, k0: float, itri_port: np.ndarray, er: np.ndarray, ur: np.ndarray,
                          cond: np.ndarray, inward_normal: np.ndarray) -> None:
    """Replaces the characteristic impedance of the TEM modes that the modal analysis just found at k0 by the
    converged one. The mode on the 3D mesh is not changed otherwise; its impedance on the 3D mesh stays available as
    mode.Z0_mesh.

    Z0 = Z0_3D(k0) * ratio(k0) (or the converged impedance interpolated directly where the unrefined copy of the
    face does not reproduce Z0_3D, see _Ratio.build), with the ratio converged / 3D-mesh impedance of _Ratio: refined once per
    cross-section at the highest frequency (ports with the same cross-section share the face), solved at the lowest
    and the highest frequency and in between until linear interpolation holds to tol/2. The ratio is set mostly by
    the field at the conductor edges and changes slowly with frequency (100 ohm microstrip on 0.508 mm: 1.097 at
    1 GHz, 1.091 at 20 GHz, 1.078 at 60 GHz); the check makes it hold also where it does not.
    """
    # the propagating TEM modes, whose Z0 the analysis just computed (evanescent modes have none)
    modes = [m for m in port.available_modes.get(k0, []) if getattr(m, "modetype", None) == "TEM"
             and m.Z0 is not None and not hasattr(m, "Z0_mesh") and abs(np.imag(m.beta)) < abs(np.real(m.beta))]
    if not modes:
        return
    # Z0 comes from the integration lines of the analysis; without them (no Z0 computed yet) there is nothing to do
    kind = port.impedance_definition
    if ("V" in kind and not port.voltage_integration_line) or ("I" in kind and not port.current_integration_line):
        return
    settings = mw._settings
    skey = _shape_key(mw, port, itri_port, er, cond)
    shape = _SHAPES.get(skey)
    if shape is not None and shape.tol is not None and shape.tol > settings.mw_port_zo_tol * (1 + 1e-9):
        shape = None                    # converged to a looser tolerance than asked for now
    if shape is None:
        face = PortFace(mw, port, itri_port, er, ur, cond, inward_normal)
        path = _cache_file(settings, skey)
        shape = _load_shape(path, face, skey, settings.mw_port_zo_tol) if path else None
        if shape is not None:
            logger.info(f"Port {port.port_number}: converged port face taken from the cache "
                        f"({face.history[-1]['triangles'] if face.history else '?'} triangles)")
        else:
            shape = _Shape(face)
            shape.tol = settings.mw_port_zo_tol
        shape.file, shape.key = path, skey
        _SHAPES[skey] = shape
        while len(_SHAPES) > 32:
            _SHAPES.pop(next(iter(_SHAPES)))
    elif shape.face.mw is not mw or shape.face.port is not port:
        shape.face = shape.face.rebind(PortFace(mw, port, itri_port, er, ur, cond, inward_normal))
    port._zo_faces = (skey, shape.face)
    # the frequency range: the sweep, widened to k0
    ks = [2 * np.pi * f / C0 for f in mw.frequencies] + [k0]
    kmin, kmax = min(ks), max(ks)
    mkey = (_mesh_key(mw, itri_port), len(modes))
    ratio = getattr(port, "_zo_ratio", None)
    if ratio is None or ratio[0] != mkey or not (ratio[1].k[0] <= k0 * (1 + 1e-9) and k0 <= ratio[1].k[-1] * (1 + 1e-9)):
        r = _Ratio(PortFace(mw, port, itri_port, er, ur, cond, inward_normal))
        if not r.build(shape, kmin, kmax, k0, [m.beta for m in modes], [m.Z0 for m in modes], settings, port):
            return
        port._zo_ratio = ratio = (mkey, r)
        if r.direct:
            logger.info(f"Port {port.port_number}: converged impedance (the face of the modal analysis differs from "
                        f"its unrefined copy) " + ", ".join(f"{k * C0 / 2 / np.pi / 1e9:.4g} GHz {v[0]:.4g} ohm"
                                                            for k, v in zip(r.k, r.r)))
        else:
            logger.info(f"Port {port.port_number}: converged / 3D-mesh impedance "
                        + ", ".join(f"{k * C0 / 2 / np.pi / 1e9:.4g} GHz {v[0]:.4f}" for k, v in zip(r.k, r.r)))
    for m, f in zip(modes, ratio[1](k0)):
        m.Z0_mesh = m.Z0
        m.Z0 = f if ratio[1].direct else abs(m.Z0) * f
