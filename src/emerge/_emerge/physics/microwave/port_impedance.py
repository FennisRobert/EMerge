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
            self.displacements = None             # flat triangles: new nodes on a curve lie on it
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

    def translated(self, d: np.ndarray) -> "_Bisection":
        """A copy of the current mesh moved by d (its living triangles; no curve projection)."""
        nodes, tris, mat = self.arrays()
        return _Bisection(nodes + np.asarray(d, float)[:, None], tris, mat, set(self.pec), {})


# [Written by Claude]
def _gmsh_projector(mesh, edge_curve: dict, nodes: np.ndarray | None = None, normal: np.ndarray | None = None):
    """project(point, curve) onto a curved conductor edge of the face, or None when the conductors are straight.

    The point goes onto the gmsh curve (mesh coordinates are gmsh coordinates times a scale, found from one curve).
    Where gmsh has no model, does not know the curve, or puts the point out of the plane of the face or farther than
    half an edge away (a curve tag that names another curve), it goes onto the circle through the face's own nodes
    on that curve (exact for circles and arcs, nodes: the face's nodes, edge_curve keys index into them)."""
    curves = {c for c in edge_curve.values() if c is not None}
    if not curves:
        return None
    try:
        import gmsh
        curved = {c for c in curves if gmsh.model.getType(1, int(c)) != "Line"}
        have_gmsh = True
    except Exception:  # noqa: BLE001
        curved, have_gmsh = set(), False
    # the circle of each curve through the face's nodes on it, and its longest edge on the face
    circles, size = {}, {}
    if nodes is not None and normal is not None:
        n = np.asarray(normal, float) / np.linalg.norm(normal)
        e1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        by_curve: dict = {}
        for (a, b), c in edge_curve.items():
            by_curve.setdefault(c, set()).update((a, b))
            size[c] = max(size.get(c, 0.0), float(np.linalg.norm(nodes[:, a] - nodes[:, b])))
        for c, ids in by_curve.items():
            P = nodes[:, sorted(ids)]
            if P.shape[1] < 3:
                continue
            o = P.mean(axis=1)
            u, v = e1 @ (P - o[:, None]), e2 @ (P - o[:, None])
            A = np.column_stack([u, v, np.ones_like(u)])
            sol, *_ = np.linalg.lstsq(A, u ** 2 + v ** 2, rcond=None)
            cu, cv = sol[0] / 2, sol[1] / 2
            r2 = sol[2] + cu ** 2 + cv ** 2
            if r2 <= 0:
                continue
            r = float(np.sqrt(r2))
            fit = np.abs(np.hypot(u - cu, v - cv) - r)
            if np.max(fit) < 1e-6 * r and r < 1e3 * size[c]:       # the nodes lie on a circle (not a straight line)
                circles[c] = (o + cu * e1 + cv * e2, r, n)
    if not curved and not circles:
        return None
    scale = 1.0
    if curved:
        try:
            c0 = next(iter(curved))
            bb = np.array(gmsh.model.getBoundingBox(1, int(c0)), float)
            pts = mesh.nodes[:, np.unique(mesh.edges[:, mesh.etag_to_edge[int(c0)]].ravel())]
            ext_g, ext_m = float(np.max(bb[3:] - bb[:3])), float(np.max(np.ptp(pts, axis=1)))
            if ext_g > 0 and ext_m > 0:
                scale = ext_m / ext_g
        except Exception:  # noqa: BLE001
            pass

    def on_circle(p, c):
        ctr, r, n = circles[c]
        d = p - ctr
        d = d - (d @ n) * n
        return ctr + d * (r / np.linalg.norm(d)) if np.linalg.norm(d) > 0 else p

    def project(p, c):
        p = np.asarray(p, float)
        if c in curved and have_gmsh:
            try:
                q, _ = gmsh.model.getClosestPoint(1, int(c), list(p / scale))
                q = np.asarray(q, float) * scale
                h = size.get(c)
                ok = h is None or (np.linalg.norm(q - p) < 0.5 * h and abs((q - p) @ n) < 1e-3 * h)
                if ok:
                    return q
            except Exception:  # noqa: BLE001
                pass
        if c in circles:
            return on_circle(p, c)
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
        theta, v = eigs(op, k=k, which="LM", ncv=min(n - 1, max(2 * k + 1, 8)), tol=1e-9,
                         v0=np.ones(n, dtype=complex))   # a fixed start: the same face gives the same refinement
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
        self.mw, self.port = mw, port         # held weakly (see the properties below)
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
                               _gmsh_projector(mesh, edge_curve, mesh.nodes[:, used], self.normal))
        self.history: list[dict] = []
        self.converged = False
        self.coarse_nodes = mesh.nodes[:, used].copy()      # the face as the 3D mesh has it

    # The face outlives its simulation in the cache of converged faces (_SHAPES); a strong reference to the solver
    # and the port would keep every simulation of a session in memory.
    @property
    def mw(self):
        ref = self.__dict__.get("_mw")
        return ref() if ref is not None else None

    @mw.setter
    def mw(self, value):
        import weakref
        self.__dict__["_mw"] = weakref.ref(value) if value is not None else None

    @property
    def port(self):
        ref = self.__dict__.get("_port")
        return ref() if ref is not None else None

    @port.setter
    def port(self, value):
        import weakref
        self.__dict__["_port"] = weakref.ref(value) if value is not None else None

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

    def solve(self, k0: float, betas: list[complex], spec: "_Spec") -> dict:
        """The modes nearest to the propagation constants betas on the current face mesh, each normalized to 1 W:
        their voltages along the voltage lines and currents along the current lines of spec (one record per
        entry of betas, None where no mode was found), the fields and the data of the error estimate."""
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
        # one mode more than asked for: a neighbour of the same propagation constant shows a degenerate pair
        vals, vecs = _eig_near(A, B, solve_ids, shifts + [shifts[-1]], kmax2)
        if vals.shape[0] < len(betas):
            vals, vecs, _ = mw.solveroutine.eig_boundary(A, B, solve_ids, len(betas) + 1, shifts, kmax2,
                                                         None, keep_evanescent=False)
        found = np.emath.sqrt(-vals)
        found = np.where(np.imag(found) > 0, np.conj(found), found)
        out = {"modes": [], "fields": [], "nlf": nlf, "mat": mat, "smesh": smesh}
        taken = set()
        for b in betas:
            order = [i for i in np.argsort(np.abs(found - b)) if i not in taken]
            if not order:     # the eigen solver found fewer modes than asked for
                out["modes"].append(None)
                continue
            i = int(order[0])
            taken.add(i)
            beta = found[i]
            degenerate = any(j != i and abs(found[j] - beta) < 1e-3 * abs(beta) for j in range(len(found)))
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
            # the lines in segments fine enough for the refined face (the field is singular at the edge of a
            # conductor where a line may start)
            rec = {"beta": complex(beta), "degenerate": bool(degenerate),
                   "V": {lk: complex(self._fine(ln, lk, snap=True).line_integral(fE)) for lk, ln in spec.vlines.items()},
                   "I": {lk: complex(self._fine(ln, lk).line_integral(fH.calcHxy)) for lk, ln in spec.ilines.items()}}
            out["modes"].append(rec)
            out["fields"].append(fE)
        return out

    def _fine(self, line, lk, snap: bool = False):
        """The line with segments no longer than the smallest edge of the face mesh, its ends on the conductors of
        the refined face for a straight voltage line (snap, see _snap_ends)."""
        cache = getattr(self, "_fine_lines", None)
        if cache is None:
            cache = self._fine_lines = {}
        key = (lk, len(self.mesh.p))
        if key not in cache:
            ln = self._snap_ends(line) if snap else line
            n = max(1, int(np.ceil(np.max(np.hypot(np.hypot(ln.dxs, ln.dys), ln.dzs)) / self._hmin)))
            cache[key] = ln.subsample(n) if n > 1 else ln
        return cache[key]

    # [Written by Claude]
    def _snap_ends(self, line):
        """The line with each end moved onto the nearest conductor edge of the refined face, where that is closer
        than a fifth of the line. A line from conductor to conductor drawn on the 3D mesh may end on a chord of a
        curved conductor (for example the middle of a coarse edge of a coax conductor): on the refined face, whose
        conductor edges follow the curve, such an end lies inside the metal or short of it, and the voltage misses
        the field next to that conductor. Ends already on a conductor stay where they are."""
        from ...coord import Line
        m = self.mesh       # conductor edges of the current triangles (a split edge stays in m.pec)
        keys = np.array(sorted(k for k in m.pec if any(m.alive[t] for t in m.e2t.get(k, ()))), int).reshape(-1, 2)
        if len(keys) == 0:
            return line
        P = np.array(self.mesh.p)
        a, b = P[keys[:, 0]], P[keys[:, 1]]
        ab = b - a
        L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-300)
        xs, ys, zs = np.asarray(line.xs), np.asarray(line.ys), np.asarray(line.zs)
        ends = [np.array([xs[0], ys[0], zs[0]], float), np.array([xs[-1], ys[-1], zs[-1]], float)]
        length = float(np.linalg.norm(ends[1] - ends[0]))
        pts = np.stack([xs, ys, zs], axis=1)
        u = (ends[1] - ends[0]) / max(length, 1e-300)
        off = (pts - ends[0]) - np.outer((pts - ends[0]) @ u, u)
        if length == 0 or np.max(np.linalg.norm(off, axis=1)) > 1e-6 * length:      # not a straight line
            return line
        moved = False
        for i, q in enumerate(ends):
            t = np.clip(np.sum((q - a) * ab, axis=1) / L2, 0.0, 1.0)
            c = a + t[:, None] * ab
            d = np.linalg.norm(c - q, axis=1)
            j = int(np.argmin(d))
            if 1e-9 * length < d[j] < 0.2 * length:
                ends[i], moved = c[j], True
        if not moved:
            return line
        return Line.from_points(ends[0], ends[1], len(xs))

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
    def converge(self, k0: float, betas: list[complex], spec: "_Spec", tol: float, max_tris: int) -> tuple[list, bool]:
        """Refines the face until every quantity of spec (the impedance of each mode, the terminal voltages) has
        converged to tol. Returns the mode records of the last step and whether they can be used (not where a step
        found no mode before the values converged)."""
        hist, recs = [], []
        while True:
            sol = self.solve(k0, betas, spec)
            q = spec.quantities(sol["modes"])
            n = sol["smesh"].n_tris
            self.history.append({"triangles": n, "q": None if q is None else list(q)})
            if q is None:
                logger.warning(f"{self.port}: no mode found on the port face at {n} triangles before the port "
                               "impedance converged; the port keeps the values of the 3D mesh")
                return sol["modes"], False
            if any(r.get("degenerate") for r in sol["modes"]):
                logger.info(f"{self.port}: a port mode has a second mode of the same propagation constant (lines in a "
                            "homogeneous dielectric); the port keeps the impedance of the 3D mesh")
                return sol["modes"], False
            hist.append(q)
            recs.append(sol["modes"])
            # each step adds 25-35 % triangles and the values wander by a few 0.1 % from step to step (a line may
            # start at the edge of a strip): converged when they changed less than tol over two steps (about twice
            # the triangles), at two steps in a row
            if len(hist) >= 4 and n >= _MIN_TRIS and all(
                    max(abs(hist[-j][m] - hist[-j - 2][m]) / max(abs(hist[-j][m]), 1e-30) for m in range(len(q)))
                    < tol for j in (1, 2)):
                break
            if n >= max_tris:
                ch = max(abs(a - b) / max(abs(a), 1e-30) for a, b in zip(hist[-1], hist[-2])) if len(hist) > 1 else 1
                logger.warning(f"{self.port}: port impedance not converged at {n} triangles (last change {ch:.2%}); "
                               "taking the values of the finest face")
                break
            eta = self._indicator(sol)
            order = np.argsort(-eta)
            cum = np.cumsum(eta[order])
            nmark = max(int(np.searchsorted(cum, _DORFLER * cum[-1])) + 1, int(_MIN_SHARE * len(eta)))
            marked = order[:nmark]
            alive = self.mesh.living()
            for t in marked:
                self.mesh.split(alive[int(t)])
        return recs[-1], True


# ---------------------------------------------------------------------------------------------------------------
# entry from Microwave3D.modal_analysis
# ---------------------------------------------------------------------------------------------------------------
# [Written by Claude]
class _Spec:
    """What is wanted of the TEM modes of a port: per mode the lines of its impedance (the port's integration lines,
    or for a mode with a line of its own in port.zo_mode_lines {mode number: (start, end)} that voltage line) and the
    voltages along the terminal lines of port.zo_terminal_lines [(start, end), ...]. Lines are named by their end
    points on a grid of 1e-4 of the face size, so the records of a face can be reused for the same lines."""

    def __init__(self, port, mode_numbers: list[int], grid: float):
        from ...coord import Line
        self.kind = port.impedance_definition
        self.vlines: dict = {}
        self.ilines: dict = {}

        def name(prefix, ln):
            pts = [ln.xs[0], ln.ys[0], ln.zs[0], ln.xs[-1], ln.ys[-1], ln.zs[-1]]
            return prefix + ",".join(str(int(v)) for v in np.round(np.asarray(pts, float) / grid))

        def vline(ln):
            lk = name("V", ln)
            self.vlines.setdefault(lk, ln)
            return lk
        own = getattr(port, "zo_mode_lines", None) or {}
        pv = vline(port.voltage_integration_line[0]) if port.voltage_integration_line else None
        pi = None
        if port.current_integration_line:
            pi = name("I", port.current_integration_line[0])
            self.ilines[pi] = port.current_integration_line[0]
        self.zv, self.zi, self.own = [], [], []
        for nr in mode_numbers:
            if nr in own:
                a, b = own[nr]
                v, o = vline(Line.from_points(np.asarray(a, float), np.asarray(b, float), 101)), True
            else:
                v, o = pv, False
            ok = ("V" not in self.kind or v is not None) and ("I" not in self.kind or pi is not None)
            self.zv.append(v if ok else None)
            self.zi.append(pi if ok else None)
            self.own.append(o)
        self.has_z = [("V" not in self.kind or v is not None) and ("I" not in self.kind or i is not None)
                      and (v is not None or i is not None) for v, i in zip(self.zv, self.zi)]
        self.terms = [vline(Line.from_points(np.asarray(a, float), np.asarray(b, float), 101))
                      for a, b in (getattr(port, "zo_terminal_lines", None) or [])]

    def wanted(self) -> bool:
        return any(self.has_z) or bool(self.terms)

    def z(self, i: int, rec: dict) -> float | None:
        if not self.has_z[i]:
            return None
        v = abs(rec["V"][self.zv[i]]) if self.zv[i] is not None else None
        c = abs(rec["I"][self.zi[i]]) if self.zi[i] is not None else None
        if self.kind == "PV":
            return float(v ** 2 / 2)
        if self.kind == "PI":
            return float(2 / c ** 2)
        return float(v / c)

    def v(self, rec: dict) -> np.ndarray | None:
        """The terminal voltages of a mode, turned so that the first one of at least a third of the largest is
        real and positive (a mode has no sign of its own; the first, not the largest, so that a mode with equal and
        opposite voltages keeps one sign over frequency)."""
        if not self.terms:
            return None
        v = np.array([rec["V"][lk] for lk in self.terms], complex)
        a = np.abs(v)
        if not np.any(a > 0):
            return v
        ref = v[int(np.flatnonzero(a >= a.max() / 3)[0])]
        return v * (np.conj(ref) / abs(ref))

    def quantities(self, recs: list) -> list[float] | None:
        """The values that must converge: the impedance of each mode and its terminal voltages (magnitudes, relative
        to the largest of the mode, so a terminal that the mode hardly drives does not hold up the convergence)."""
        if any(r is None for r in recs):
            return None
        q = []
        for i, r in enumerate(recs):
            z = self.z(i, r)
            if z is not None:
                q.append(z)
            v = self.v(r)
            if v is not None:
                q += list(np.maximum(np.abs(v), 1e-3 * np.max(np.abs(v))) / np.max(np.abs(v)))
        return q


# [Written by Claude]
def _shape_key(mw, port, itri_port, er: np.ndarray, cond: np.ndarray) -> tuple:
    """A port face independent of how it is meshed: its area, the principal second moments of area, the area share
    of each material, the length of its conductor edges, its centroid and normal (rounded). The refined face is kept
    under this key over the passes of the adaptive refinement (and on disk over runs, see
    settings.mw_port_zo_cache_dir); the lines are not part of it (records keep the values per line)."""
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
    grid = 1e-3 * np.sqrt(r3(area))
    n = np.asarray(port.cs._basis, float)[:, 2]
    n = n if n[int(np.argmax(np.abs(n)))] > 0 else -n        # the same plane for both directions
    return (port.impedance_definition, r3(area), tuple(r3(m) for m in mom), mats, r3(pec_len), ncond > 0,
            tuple(int(v) for v in np.round(c.ravel() / grid)), tuple(np.round(n, 3).tolist()),
            _conductor_corners(mesh, face_edges, c, 0.1 * grid))


# [Written by Claude]
def _conductor_corners(mesh, face_edges: set, centre: np.ndarray, grid: float) -> tuple:
    """The free ends and corners of the conductor edges of a port face, relative to its centroid on a grid: points
    of the geometry, not of the mesh (a node between two edges of the same CAD curve is no corner, also on a coarsely
    meshed circle; without curve tags a turn above 35 degrees is one). Area, moments and conductor length stay the
    same when a trace gets wider and the gaps next to it narrower (a coplanar line in tuning), these points do not."""
    curve_of = {}
    for tag, el in getattr(mesh, "etag_to_edge", {}).items():
        for e in el:
            curve_of[int(e)] = int(tag)
    adj: dict = {}
    for e in face_edges:
        a, b = int(mesh.edges[0, e]), int(mesh.edges[1, e])
        adj.setdefault(a, []).append((b, curve_of.get(int(e))))
        adj.setdefault(b, []).append((a, curve_of.get(int(e))))
    pts = []
    for v, nb in adj.items():
        if len(nb) == 2:
            (n0, c0), (n1, c1) = nb
            if c0 is not None and c0 == c1:          # inside one curve of the geometry
                continue
            if c0 is None or c1 is None:
                u = mesh.nodes[:, n0] - mesh.nodes[:, v]
                w = mesh.nodes[:, n1] - mesh.nodes[:, v]
                cos = -float(u @ w) / max(float(np.linalg.norm(u) * np.linalg.norm(w)), 1e-300)
                if cos > np.cos(np.radians(35)):    # (nearly) straight on
                    continue
        pts.append(tuple(int(x) for x in np.round((mesh.nodes[:, v] - centre.ravel()) / grid)))
    return tuple(sorted(pts))


# [Written by Claude]
def _mesh_key(mw, itri_port) -> tuple:
    """The triangles of the port face on the current 3D mesh (the ratio holds for one mesh of the face)."""
    nodes = mw.mesh.nodes[:, np.unique(mw.mesh.tris[:, itri_port])]
    return (len(itri_port), hash(np.round(nodes, 12).tobytes()))


# The refined faces by cross-section, kept over simulations of one process (the passes of an adaptive refinement may
# each set up the model anew); the oldest are dropped beyond 32.
_SHAPES: dict[tuple, "_Shape"] = {}


# [Written by Claude]
def _match(recs: list, betas: list[complex]) -> list | None:
    """The records for the propagation constants betas: each the nearest one not taken yet (modes that change
    places from pass to pass keep their values)."""
    if recs is None or len(recs) < len(betas) or any(r is None for r in recs):
        return None
    out, taken = [], set()
    for b in betas:
        i = min((j for j in range(len(recs)) if j not in taken), key=lambda j: abs(recs[j]["beta"] - b))
        taken.add(i)
        out.append(recs[i])
    return out


# [Written by Claude]
def _cache_file(settings, skey) -> str | None:
    import hashlib
    import os
    d = getattr(settings, "mw_port_zo_cache_dir", "") or ""
    if not d:
        return None
    return os.path.join(d, "zo_" + hashlib.sha1(repr(skey).encode()).hexdigest()[:20] + ".npz")


def _c2j(z: complex) -> list:
    return [float(np.real(z)), float(np.imag(z))]


# [Written by Claude]
def _save_shape(path: str, shape: "_Shape", skey, tol: float) -> None:
    """The converged face and its mode records, without pickles (np.savez with plain arrays and JSON text),
    written atomically."""
    import json
    import os
    f = shape.face
    m = f.mesh
    nodes, tris, mat = m.arrays()
    pec = np.array(sorted(m.pec), int).reshape(-1, 2)
    fine = {repr(float(k)): [{"beta": _c2j(r["beta"]), "V": {lk: _c2j(v) for lk, v in r["V"].items()},
                              "I": {lk: _c2j(v) for lk, v in r["I"].items()}} for r in recs]
            for k, recs in shape.fine.items()}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.tmp.npz"
        np.savez(tmp, version=np.array(2), key=np.array(repr(skey)), tol=np.array(tol), nodes=nodes, tris=tris,
                 mat=mat, pec=pec, er0=f.er0, ur0=f.ur0, cond0=f.cond0, pec_mat=f.pec_mat,
                 history=np.array(json.dumps(f.history)), fine=np.array(json.dumps(fine)))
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
            if int(d["version"]) != 2 or str(d["key"]) != repr(skey) or float(d["tol"]) > tol * (1 + 1e-9):
                return None
            face.mesh = _Bisection(d["nodes"], d["tris"], d["mat"], {tuple(int(v) for v in e) for e in d["pec"]}, {})
            face.er0, face.ur0, face.cond0, face.pec_mat = d["er0"], d["ur0"], d["cond0"], d["pec_mat"]
            face.history = json.loads(str(d["history"]))
            face.converged = True
            shape = _Shape(face)
            for k, recs in json.loads(str(d["fine"])).items():
                shape.fine[float(k)] = [{"beta": complex(*r["beta"]),
                                         "V": {lk: complex(*v) for lk, v in r["V"].items()},
                                         "I": {lk: complex(*v) for lk, v in r["I"].items()}} for r in recs]
    except Exception as err:  # noqa: BLE001  (a damaged or old file: converge anew)
        logger.debug(f"port impedance cache not read ({err})")
        return None
    shape.tol = float(tol)
    return shape


# [Written by Claude]
class _Shape:
    """A cross-section: its refined face and the mode records (voltages and currents along the lines of 1 W modes)
    at the frequencies where the converged face was solved."""

    def __init__(self, face: "PortFace"):
        self.face = face
        self.fine: dict[float, list] = {}       # k0 -> records of the modes
        self.file: str | None = None            # the disk cache (settings.mw_port_zo_cache_dir)
        self.key = None
        self.tol = None
        self.failed = False                     # the face did not converge: the 3D-mesh values stay

    def get(self, k0: float, betas: list[complex], spec: _Spec, tol: float, max_tris: int, port) -> list | None:
        """The records of the converged face at k0 for the modes betas (the face is refined at the first frequency
        asked, see _Ratio)."""
        if self.failed:
            return None
        recs = self.fine.get(k0)
        have = recs is not None and len(recs) >= len(betas) and all(
            set(spec.vlines) <= set(r["V"]) and set(spec.ilines) <= set(r["I"]) for r in recs)
        if not have:
            if not self.face.converged:
                new, ok = self.face.converge(k0, betas, spec, tol, max_tris)
                self.face.converged = ok and all(r is not None for r in new)
                if not self.face.converged:
                    self.failed = True
                    return None
                if self.face.converged:
                    zs = [spec.z(i, r) for i, r in enumerate(new)]
                    logger.info(f"Port {port.port_number}: impedance converged on the port face at "
                                f"{k0 * C0 / 2 / np.pi / 1e9:.4g} GHz ({self.face.history[-1]['triangles']} triangles)"
                                + (": " + ", ".join(f"{v:.4g}" for v in zs if v is not None)
                                   + f" ohm ({spec.kind})" if any(v is not None for v in zs) else ""))
            else:
                new = self.face.solve(k0, betas, spec)["modes"]
            if any(r is None for r in new):
                return None
            if recs is not None:      # keep the values of other lines that were asked for before
                old = _match(recs, [r["beta"] for r in new]) or []
                for r, o in zip(new, old):
                    r["V"] = {**o["V"], **r["V"]}
                    r["I"] = {**o["I"], **r["I"]}
            self.fine[k0] = recs = new
            if self.file and self.face.converged:
                _save_shape(self.file, self, self.key, tol)
        return _match(recs, betas)


# [Written by Claude]
class _Ratio:
    """The values of the TEM modes of a port over frequency, on one 3D mesh of its face: per mode the impedance as
    the ratio converged / 3D-mesh impedance, or the converged impedance itself (direct, see build), and the converged
    terminal voltages.

    They are computed at the lowest and the highest frequency and, where linear interpolation between two computed
    frequencies misses the values in their middle by more than tol/2, also in the middle (recursively). Between the
    computed frequencies they are interpolated linearly. The 3D-mesh impedance at a frequency is that of the
    unrefined copy of the face (the same triangles, materials and lines as the modal analysis)."""

    def __init__(self, coarse: "PortFace", spec: _Spec):
        self.coarse = coarse
        self.spec = spec
        self.k: list[float] = []
        self.r: list[list] = []                 # per frequency, per mode: (z or ratio or None, voltages or None)
        self.direct: list[bool] = []

    def _at(self, shape: _Shape, k: float, betas, settings, port):
        fine = shape.get(k, betas, self.spec, settings.mw_port_zo_tol, settings.mw_port_zo_max_tris, port)
        if fine is None:
            return None
        coarse = None
        if any(h and not d for h, d in zip(self.spec.has_z, self.direct)):
            coarse = self.coarse.solve(k, betas, self.spec)["modes"]
            if any(r is None for r in coarse):
                return None
        out = []
        for i, rf in enumerate(fine):
            z = self.spec.z(i, rf)
            if z is not None and not self.direct[i]:
                z = z / self.spec.z(i, coarse[i])
            out.append((z, self.spec.v(rf)))
        return out

    @staticmethod
    def _miss(guess, val) -> float:
        e = 0.0
        for (zg, vg), (z, v) in zip(guess, val):
            if z is not None:
                e = max(e, abs(zg - z) / abs(z))
            if v is not None:
                e = max(e, float(np.max(np.abs(np.abs(vg) - np.abs(v)))) / float(np.max(np.abs(v))))
        return e

    @staticmethod
    def _align(v, ref):
        """v turned to the phase of ref (a mode has no sign of its own)."""
        p = np.vdot(v, ref)
        return v * (p / abs(p)) if abs(p) > 0 else v

    @classmethod
    def _mean(cls, a, b):
        return [((za + zb) / 2 if za is not None else None,
                 (va + cls._align(vb, va)) / 2 if va is not None else None)
                for (za, va), (zb, vb) in zip(a, b)]

    def build(self, shape: _Shape, kmin: float, kmax: float, k0: float, beta0, z0_3d, settings, port) -> bool:
        """Computes the values over [kmin, kmax]; the modes there are found near beta0 * k / k0.

        The ratio of a mode needs the unrefined copy of the face to reproduce the impedance z0_3d of the modal
        analysis at k0 (same lines). Where it does not (the analysis solved the face differently, for example
        curved), or the mode has a line of its own, the converged impedance itself is interpolated over frequency,
        with the same check in the middle."""
        def betas(k):
            return [b * k / k0 for b in beta0]
        tol = settings.mw_port_zo_tol
        sp = self.spec
        self.neff = [complex(b) / k0 for b in beta0]
        self.direct = [True] * len(beta0)
        if any(h and not o for h, o in zip(sp.has_z, sp.own)):
            coarse = self.coarse.solve(k0, betas(k0), sp)["modes"]
            for i, r in enumerate(coarse):
                if sp.has_z[i] and not sp.own[i] and r is not None and z0_3d[i] is not None:
                    self.direct[i] = abs(sp.z(i, r) - abs(z0_3d[i])) / abs(z0_3d[i]) > tol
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
            if self._miss(self._mean(pts[a], pts[b]), r) > tol / 2:
                todo += [(a, m, depth + 1), (m, b, depth + 1)]
        self.k = sorted(pts)
        self.r = [pts[k] for k in self.k]
        for j in range(1, len(self.r)):       # the terminal voltages of each mode in one phase over frequency
            self.r[j] = [(z, self._align(v, self.r[j - 1][i][1]) if v is not None else None)
                         for i, (z, v) in enumerate(self.r[j])]
        return True

    def __call__(self, k0: float) -> list:
        out = []
        for i in range(len(self.r[0])):
            z = self.r[0][i][0]
            if z is not None:
                z = float(np.interp(k0, self.k, [r[i][0] for r in self.r]))
            v = self.r[0][i][1]
            if v is not None:
                V = np.array([r[i][1] for r in self.r])
                v = np.array([np.interp(k0, self.k, V[:, t].real) + 1j * np.interp(k0, self.k, V[:, t].imag)
                              for t in range(V.shape[1])])
            out.append((z, v))
        return out


# [Written by Claude]
def _translated_shape(face: "PortFace", skey, tol: float) -> "_Shape | None":
    """The converged face of another port with the same cross-section (the other end of a line), moved onto this
    port: only where every node of this port's face is a node of the other face moved by the shift of the centroids,
    so the two faces are the same triangles in another place."""
    for key, other in list(_SHAPES.items()):
        # the same key but for the centroid
        if key[:6] + key[7:] != skey[:6] + skey[7:] or not other.face.converged or other.failed \
                or other.tol is None or other.tol > tol * (1 + 1e-9):
            continue
        A, B = other.face.coarse_nodes, face.coarse_nodes
        if A.shape != B.shape:
            continue
        d = B.mean(axis=1) - A.mean(axis=1)
        size = float(np.max(np.ptp(B, axis=1)))
        a = np.round((A + d[:, None]) / (1e-6 * size)).astype(np.int64)
        b = np.round(B / (1e-6 * size)).astype(np.int64)
        if not np.array_equal(np.unique(a, axis=1), np.unique(b, axis=1)):
            continue
        face.mesh = other.face.mesh.translated(d)
        face.er0, face.ur0, face.cond0, face.pec_mat = other.face.er0, other.face.ur0, other.face.cond0, \
            other.face.pec_mat
        face.history = list(other.face.history)
        face.converged = True
        shape = _Shape(face)
        shape.tol = other.tol
        return shape
    return None


# [Written by Claude]
def refine_port_impedance(mw, port, k0: float, itri_port: np.ndarray, er: np.ndarray, ur: np.ndarray,
                          cond: np.ndarray, inward_normal: np.ndarray) -> None:
    """Replaces the characteristic impedance of the TEM modes that the modal analysis just found at k0 by the
    converged one, and gives each such mode its converged terminal voltages (mode.V_terminals, along the lines of
    port.zo_terminal_lines, for a mode of 1 W, turned so that the largest is real and positive) when the port has
    terminal lines. The mode on the 3D mesh is not changed otherwise; its impedance on the 3D mesh stays available as
    mode.Z0_mesh.

    Z0 = Z0_3D(k0) * ratio(k0) (or the converged impedance interpolated directly where the unrefined copy of the
    face does not reproduce Z0_3D or the mode has a voltage line of its own, port.zo_mode_lines), with the ratio
    converged / 3D-mesh impedance of _Ratio: refined once per port face at the highest frequency, solved at the
    lowest and the highest frequency and in between until linear interpolation holds to tol/2. The ratio is set
    mostly by the field at the conductor edges and changes slowly with frequency (100 ohm microstrip on 0.508 mm:
    1.097 at 1 GHz, 1.091 at 20 GHz, 1.078 at 60 GHz); the check makes it hold also where it does not. The modes of
    the refined face are matched to those of the 3D mesh by their propagation constant; modes of (nearly) the same
    propagation constant (lines in a homogeneous dielectric) may mix, which changes their impedance but not the
    terminal voltages taken together.
    """
    # the propagating TEM modes (evanescent modes have no impedance)
    allm = port.available_modes.get(k0, [])
    nwant = max(int(getattr(port, "_desired_number_of_modes", 0) or 0), int(getattr(port, "_nmodes_solved", 0) or 0))
    nwant = nwant or len(allm)
    numbers = [j + 1 for j, m in enumerate(allm[:nwant]) if getattr(m, "modetype", None) == "TEM"
               and not getattr(m, "_zo_refined", False) and abs(np.imag(m.beta)) < abs(np.real(m.beta))]
    # modes of (nearly) the same propagation constant (lines in a homogeneous dielectric) mix freely: on another
    # mesh they come out as other combinations, so neither their impedance nor their terminal voltages can be
    # matched one by one; they keep the values of the 3D mesh
    betas_all = [complex(allm[j - 1].beta) for j in numbers]
    same = [any(i != q and abs(betas_all[i] - betas_all[q]) < 1e-3 * abs(betas_all[i]) for q in range(len(numbers)))
            for i in range(len(numbers))]
    if any(same) and not getattr(port, "_zo_same_told", False):
        port._zo_same_told = True
        logger.info(f"Port {port.port_number}: modes " + ", ".join(str(j) for j, d in zip(numbers, same) if d)
                    + " have the same propagation constant; they keep the impedance of the 3D mesh")
    numbers = [j for j, d in zip(numbers, same) if not d]
    modes = [allm[j - 1] for j in numbers]
    if not modes:
        return
    settings = mw._settings
    area = float(np.sum(mw.mesh.areas[np.asarray(itri_port)]))
    spec = _Spec(port, numbers, 1e-4 * np.sqrt(area))
    if not spec.wanted():
        return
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
            shape = _translated_shape(face, skey, settings.mw_port_zo_tol)
            if shape is not None:
                logger.info(f"Port {port.port_number}: converged port face of a port with the same cross-section "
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
    band = getattr(settings, "mw_port_zo_band", None)
    ks = [2 * np.pi * f / C0 for f in (band if band else mw.frequencies)] + [k0]
    kmin, kmax = min(ks), max(ks)
    mkey = (_mesh_key(mw, itri_port), len(modes), tuple(spec.vlines), tuple(spec.ilines), tuple(spec.terms))
    ratio = getattr(port, "_zo_ratio", None)
    if ratio is None or ratio[0] != mkey or not (ratio[1].k[0] <= k0 * (1 + 1e-9) and k0 <= ratio[1].k[-1] * (1 + 1e-9)):
        r = _Ratio(PortFace(mw, port, itri_port, er, ur, cond, inward_normal), spec)
        if not r.build(shape, kmin, kmax, k0, [m.beta for m in modes],
                       [m.Z0 if h and not o else None for m, h, o in zip(modes, spec.has_z, spec.own)],
                       settings, port):
            return
        port._zo_ratio = ratio = (mkey, r)

        def show(i, v):
            z, _ = v[i]
            if z is None:
                return "terminal voltages"
            return f"{z:.4g} ohm" if r.direct[i] else f"{z:.4f}"
        for i in range(len(modes)):
            what = ("converged impedance" if r.direct[i] else "converged / 3D-mesh impedance") \
                if spec.has_z[i] else "converged terminal voltages"
            logger.info(f"Port {port.port_number} mode {numbers[i]}: {what} "
                        + ", ".join(f"{k * C0 / 2 / np.pi / 1e9:.4g} GHz {show(i, v)}" for k, v in zip(r.k, r.r)))
    # the modes of this frequency to those the values were computed for, by their effective index (the modal
    # analysis may order them differently at another frequency)
    r = ratio[1]
    vals = r(k0)
    order, taken = [], set()
    for m in modes:
        j = min((j for j in range(len(r.neff)) if j not in taken), key=lambda j: abs(complex(m.beta) / k0 - r.neff[j]))
        taken.add(j)
        order.append(j)
    for m, j in zip(modes, order):
        z, v = vals[j]
        i = j
        m._zo_refined = True
        if z is not None:
            m.Z0_mesh = m.Z0
            m.Z0 = z if ratio[1].direct[i] else abs(m.Z0) * z
        if v is not None:
            m.V_terminals = v
