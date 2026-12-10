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

The refined mesh is kept per cross-section (ports with the same cross-section share it) and reused over the passes of
the adaptive refinement. At other frequencies the impedance on the 3D mesh is scaled by the ratio converged / 3D mesh
of the nearest solved frequency (it is set by the quasi-static field at the conductor edges and hardly depends on
frequency); beyond a factor 1 + settings.mw_port_zo_fstep the refined face is solved again (one eigenproblem).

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
    """The cross-section of a port face, independent of where it lies and how it is turned: its area, the principal
    extents of its nodes, the area share of each material and the length of its conductor edges. Ports with the same
    cross-section (both ends of a line) share one refined face."""
    mesh = mw.mesh
    itri = np.asarray(itri_port)
    nodes = mesh.nodes[:, np.unique(mesh.tris[:, itri])]
    area = float(np.sum(mesh.areas[itri]))
    scale = np.sqrt(area)
    centred = (nodes - nodes.mean(axis=1, keepdims=True)) / scale
    ext = np.sort(np.linalg.eigvalsh(centred @ centred.T / centred.shape[1]))
    eps = np.round(np.real(er[0, 0, itri]), 6)
    mats = tuple(sorted((float(e), round(float(np.sum(mesh.areas[itri][eps == e])) / area, 4))
                        for e in np.unique(eps)))
    conductors = set()
    for bc in mw.bc.get_conductors():
        if len(bc.tags) > 0:
            conductors.update(mesh.tri_to_edge[:, mesh.get_triangles(bc.tags)].ravel().tolist())
    face_edges = set(mesh.tri_to_edge[:, itri].ravel().tolist()) & conductors
    pec_len = round(float(sum(mesh.edge_lengths[e] for e in face_edges)) / scale, 4)
    ncond = int(np.sum(np.abs(cond[itri]) > 1e6))
    return (port.impedance_definition, round(area, 15), tuple(np.round(ext, 4).tolist()), mats, pec_len, ncond > 0)


def _mesh_key(mw, itri_port) -> tuple:
    """The 3D mesh of the port face: the ratio of the converged to the 3D-mesh impedance holds while it is the same."""
    nodes = mw.mesh.nodes[:, np.unique(mw.mesh.tris[:, itri_port])]
    return (len(itri_port), hash(np.round(nodes, 12).tobytes()))


# [Written by Claude]
class _Shape:
    """A cross-section: its refined face and the converged impedance at the frequencies where it was solved."""

    def __init__(self, face: "PortFace"):
        self.face = face
        self.anchors: dict[float, list[float]] = {}     # k0 -> converged Z0 per mode


# [Written by Claude]
def refine_port_impedance(mw, port, k0: float, itri_port: np.ndarray, er: np.ndarray, ur: np.ndarray,
                          cond: np.ndarray, inward_normal: np.ndarray) -> None:
    """Replaces the characteristic impedance of the TEM modes that the modal analysis just found at k0 by the
    converged one of the port face. The mode on the 3D mesh is not changed otherwise; its impedance on the 3D mesh
    stays available as mode.Z0_mesh.

    The face is refined once per cross-section (ports with the same cross-section share it). At the other
    frequencies the ratio of the converged to the 3D-mesh impedance is used: it hardly depends on frequency (100 ohm
    microstrip, 1 to 20 GHz: 1.096 to 1.090), because it is set by the field at the conductor edges. It is taken
    from the nearest frequency solved on the refined face, if that lies within a factor 1 + settings.mw_port_zo_fstep
    and the 3D mesh of the port face has not changed since; otherwise the refined face is solved at this frequency.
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
    shapes = getattr(mw, "_zo_shapes", None)
    if shapes is None:
        shapes = mw._zo_shapes = {}
    skey = _shape_key(mw, port, itri_port, er, cond)
    shape = shapes.get(skey)
    if shape is None:
        shape = shapes[skey] = _Shape(PortFace(mw, port, itri_port, er, ur, cond, inward_normal))
    port._zo_faces = (skey, shape.face)
    # ratios of this port on its current 3D face mesh: k0 -> [converged / 3D-mesh Z0]
    mkey = _mesh_key(mw, itri_port)
    rcache = getattr(port, "_zo_ratios", None)
    if rcache is None or rcache[0] != mkey:
        rcache = port._zo_ratios = (mkey, {})
    ratios = rcache[1]
    z3d = [abs(m.Z0) for m in modes]
    face = shape.face
    z = None
    if k0 in shape.anchors and len(shape.anchors[k0]) == len(modes):
        z = shape.anchors[k0]
    else:
        near = [k for k in ratios if len(ratios[k]) == len(modes) and max(k, k0) / min(k, k0) <= 1 + settings.mw_port_zo_fstep]
        if near:
            ka = min(near, key=lambda k: abs(np.log(k / k0)))
            z = [r * v for r, v in zip(ratios[ka], z3d)]
    if z is None:
        betas = [m.beta for m in modes]
        if not face.converged:
            z = face.converge(k0, betas, settings.mw_port_zo_tol, settings.mw_port_zo_max_tris)
            face.converged = all(v is not None for v in z)
            if face.converged:
                logger.info(f"Port {port.port_number}: impedance converged on the port face "
                            f"({face.history[-1]['triangles']} triangles): "
                            + ", ".join(f"{v:.4g}" for v in z) + f" ohm ({port.impedance_definition})"
                            + ", on the 3D mesh " + ", ".join(f"{v:.4g}" for v in z3d) + " ohm")
        else:
            z = face.solve(k0, betas)["z"]
        if any(v is None for v in z):
            return
        shape.anchors[k0] = list(z)
    if k0 in shape.anchors:
        ratios[k0] = [zc / v for zc, v in zip(shape.anchors[k0], z3d)]
    for m, v in zip(modes, z):
        m.Z0_mesh = m.Z0
        m.Z0 = v
