# EMerge is an open source Python based FEM EM simulation module.
# Copyright (C) 2025  Robert Fennis.

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program; if not, see
# <https://www.gnu.org/licenses/>.

# [Written by Claude]
"""Second order (curved) mesh geometry.

The mesh itself stays a straight sided tetrahedral mesh. The curvature is one displacement vector per curved mesh
edge: the midpoint of the edge on the CAD geometry minus the midpoint of the chord. The curved element is the image
of the straight one under

    x(y) = y + Σ_e d_e φ_e(y),    φ_e = 4 λ_i λ_j,    D = ∂x/∂y = I + Σ_e d_e ⊗ ∇φ_e

* ``gmsh_midpoints``     reads the displacements from the second order mesh of GMSH.
* ``project_midpoints``  computes them for a mesh that GMSH does not know (after adaptive refinement).
* ``CurvedGeometry``     the displacements of the elements that a physics uses as curved elements.
* ``quadratic_triangles`` and the ``tri6_...`` functions  integration and interpolation on curved faces. There a curved
  face is a list of 6 node triangles (6, n): the 3 vertices followed by the midpoints of the edges (0,1), (1,2), (0,2).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import gmsh
import numpy as np
from emsutil import Saveable
from loguru import logger
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from .mesh3d import Mesh3D

_MIN_RELATIVE = 1e-6  # Displacements below this fraction of the edge length are rounding errors
_MAX_RELATIVE = 0.35  # and above it (an arc of about 140 degrees) no usable geometry
_MIN_JACOBIAN = 0.3  # Smallest accepted volume ratio det(D) between the curved and the straight element
_GMSH_TRI6 = 9  # GMSH element type of the 6 node triangle

# The vertices of the 6 edges of a tetrahedron, in the order of Mesh3D.tet_to_edge
_TET_EDGES = np.array([[0, 0, 0, 1, 3, 2], [1, 2, 3, 2, 1, 3]])
# The vertices of the 3 edges of a triangle, in the order of Mesh3D.tri_to_edge
_TRI_EDGES = np.array([[0, 1, 0], [1, 2, 2]])
# The local face (Mesh3D.tet_to_tri) opposite to each vertex of a tetrahedron
_OPPOSITE_FACE = np.array([3, 1, 2, 0])


def _curved_entities() -> tuple[list[int], list[int]]:
    """The tags of the curved curves and the curved surfaces of the GMSH model."""
    curves = [t for _, t in gmsh.model.get_entities(1) if gmsh.model.get_type(1, t) != "Line"]
    faces = [t for _, t in gmsh.model.get_entities(2) if gmsh.model.get_type(2, t) != "Plane"]
    return curves, faces


def _usable(displacement: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Which displacements (3, n) are neither rounding errors nor unusably large."""
    size = np.linalg.norm(displacement, axis=0)
    return (size > _MIN_RELATIVE * length) & (size < _MAX_RELATIVE * length)


def gmsh_midpoints() -> tuple[np.ndarray, np.ndarray]:
    """Reads the curvature of the current GMSH mesh from its second order version. The mesh is left unchanged.

    Must be called before the mesh is scaled, because GMSH places the midpoints on the CAD geometry.

    Returns:
        tuple[np.ndarray, np.ndarray]: The GMSH node tags (2, n) of the curved edges and their displacements (3, n)
    """
    none = np.zeros((2, 0), dtype=np.int64), np.zeros((3, 0))
    if not any(_curved_entities()):
        return none

    tags, coords, _ = gmsh.model.mesh.get_nodes()
    coords = coords.reshape(-1, 3)
    try:
        gmsh.model.mesh.set_order(2)
        tags2, coords2, _ = gmsh.model.mesh.get_nodes()
        _, tri_nodes = gmsh.model.mesh.get_elements_by_type(_GMSH_TRI6)
    except Exception as e:
        logger.warning(f"GMSH could not make a second order mesh, straight elements are used: {e}")
        return none
    finally:
        gmsh.model.mesh.set_order(1)

    coords2 = coords2.reshape(-1, 3)
    index = np.zeros(int(tags2.max()) + 1, dtype=np.int64)
    index[tags2.astype(np.int64)] = np.arange(tags2.shape[0])
    tris = index[tri_nodes.astype(np.int64)].reshape(-1, 6).T
    edges = np.hstack([tris[[0, 1]], tris[[1, 2]], tris[[2, 0]]])
    middle = np.hstack([tris[3], tris[4], tris[5]])
    middle, first = np.unique(middle, return_index=True)
    edges = edges[:, first]

    p1, p2 = coords2[edges[0]].T, coords2[edges[1]].T
    displacement = coords2[middle].T - (p1 + p2) / 2
    keep = _usable(displacement, np.linalg.norm(p2 - p1, axis=0))
    edges, displacement = edges[:, keep], displacement[:, keep]

    # GMSH renumbers the nodes of the second order mesh, but the vertices keep their exact coordinates.
    def rows(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a + 0.0).view([("", np.float64)] * 3).ravel()  # + 0.0: -0.0 becomes 0.0

    key = rows(coords)
    order = np.argsort(key)
    wanted = rows(coords2[edges.ravel()])
    pos = order[np.minimum(np.searchsorted(key[order], wanted), key.shape[0] - 1)]
    found = np.all((key[pos] == wanted).reshape(2, -1), axis=0)
    if not np.all(found):
        logger.warning(f"{np.count_nonzero(~found)} curved mesh edges were not recognized, they stay straight.")
    edge_tags = tags.astype(np.int64)[pos].reshape(2, -1)
    return edge_tags[:, found], displacement[:, found]


def project_midpoints(mesh: Mesh3D, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Computes the curvature of a mesh that was refined outside of GMSH, from the CAD model that GMSH still has.

    Args:
        mesh (Mesh3D): The mesh, with its geometry tag to face and edge mappings
        scale (float): The size of the mesh divided by the size of the CAD model

    Returns:
        tuple[np.ndarray, np.ndarray]: The curved edge indices (n,), sorted, and their displacements (3, n)
    """
    curves, faces = _curved_entities()
    displacement = np.zeros((3, mesh.n_edges))
    # A curve is more specific than the surfaces next to it, so it goes last
    entities = [(2, t, mesh.ftag_to_edge.get(t, [])) for t in faces] + [(1, t, mesh.etag_to_edge.get(t, [])) for t in curves]
    for dim, tag, edges in entities:
        ids = np.asarray(edges, dtype=np.int64)
        if ids.size == 0:
            continue
        middle = mesh.edge_centers[:, ids]
        try:
            closest, _ = gmsh.model.get_closest_point(dim, tag, (middle / scale).T.ravel())
        except Exception as e:
            logger.warning(f"Could not project the mesh on geometry {(dim, tag)}, it stays straight: {e}")
            continue
        displacement[:, ids] = np.asarray(closest).reshape(-1, 3).T * scale - middle
    ids = np.flatnonzero(_usable(displacement, mesh.edge_lengths))
    return ids, displacement[:, ids]


############################################################
#                     CURVED TRIANGLES                     #
############################################################


def quadratic_triangles(
    nodes: np.ndarray, tris: np.ndarray, displacements: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """The nodes and triangles of a face for surface integrals: with 6 node triangles if any edge is displaced.

    Args:
        nodes (np.ndarray): The nodes (3, N)
        tris (np.ndarray): The triangles (3, n)
        displacements (np.ndarray | None): CurvedGeometry.tri_displacements of the triangles

    Returns:
        tuple[np.ndarray, np.ndarray]: The nodes and the triangles, unchanged without displacements
    """
    if displacements is None:
        return nodes, tris
    i, j = _TRI_EDGES
    middle = (nodes[:, tris[i]] + nodes[:, tris[j]]) / 2 + displacements.transpose(2, 1, 0)  # (3, 3, n)
    n = tris.shape[1]
    ids = nodes.shape[1] + np.arange(3 * n).reshape(3, n)
    return np.hstack([nodes, middle.reshape(3, -1)]), np.vstack([tris, ids])


def tri6_map(nodes: np.ndarray, tris: np.ndarray, lam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of 6 node triangles and their tangents with respect to the 2nd and 3rd barycentric coordinate.

    Args:
        nodes (np.ndarray): The nodes (d, N), d = 2 or 3
        tris (np.ndarray): The triangles (6, n)
        lam (np.ndarray): The barycentric coordinates (3, ..., n) or (3, ..., 1)

    Returns:
        tuple[np.ndarray, np.ndarray]: The points (d, ..., n) and the tangents (d, 2, ..., n)
    """
    i, j = _TRI_EDGES
    p = nodes[:, tris]  # (d, 6, n)
    d = p[:, 3:] - (p[:, i] + p[:, j]) / 2
    grad = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    shape = (nodes.shape[0],) + np.broadcast_shapes(lam.shape[1:], (tris.shape[1],))
    x, t = np.zeros(shape), np.zeros((nodes.shape[0], 2) + shape[1:])
    for r in range(nodes.shape[0]):
        for k in range(3):
            x[r] += lam[k] * p[r, k] + 4 * lam[i[k]] * lam[j[k]] * d[r, k]
            for s in range(2):
                t[r, s] += grad[k, s] * p[r, k] + 4 * (lam[i[k]] * grad[j[k], s] + lam[j[k]] * grad[i[k], s]) * d[r, k]
    return x, t


def tri6_quadrature(
    nodes: np.ndarray, tris: np.ndarray, dpts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The quadrature points of 6 node triangles in space.

    Args:
        nodes (np.ndarray): The nodes (3, N)
        tris (np.ndarray): The triangles (6, n)
        dpts (np.ndarray): The weights and barycentric coordinates (4, nq) of the quadrature rule

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The points (3, nq, n), the weights including the area (nq, n) and
        the tangents (3, 2, nq, n)
    """
    x, t = tri6_map(nodes, tris, dpts[1:, :, None])
    area = np.linalg.norm(np.cross(t[:, 0], t[:, 1], axis=0), axis=0) / 2
    return x, dpts[0][:, None] * area, t


def tri6_locate(nodes: np.ndarray, tris: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Finds the points of a plane that lie in curved triangles, and maps them to the straight triangles.

    Args:
        nodes (np.ndarray): The nodes (2, N) in the plane
        tris (np.ndarray): The triangles (6, n)
        xy (np.ndarray): The points (2, m)

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The indices (k,) of the points found, the triangle of
        each, their position (2, k) in the straight triangle and D = dx/dy (k, 2, 2)
    """
    i, j = _TRI_EDGES
    p = nodes[:, tris]
    curved = np.flatnonzero(np.any(p[:, 3:] != (p[:, i] + p[:, j]) / 2, axis=(0, 1)))
    # The quadratic edges stay inside the box around the nodes extended by the midpoint displacements
    margin = np.abs(p[:, 3:] - (p[:, i] + p[:, j]) / 2).max(axis=1)[:, curved]
    low, high = p[:, :, curved].min(axis=1) - margin, p[:, :, curved].max(axis=1) + margin
    points, elements = [], []
    for c, itri in enumerate(curved):
        inside = np.flatnonzero(np.all((xy >= low[:, c, None]) & (xy <= high[:, c, None]), axis=0))
        points.append(inside)
        elements.append(np.full(inside.size, itri))
    ids = np.concatenate(points) if points else np.zeros(0, dtype=np.int64)
    tri = np.concatenate(elements) if elements else np.zeros(0, dtype=np.int64)
    lam = np.full((3, ids.size), 1 / 3)
    for _ in range(12):
        x, t = tri6_map(nodes, tris[:, tri], lam)
        step = np.linalg.solve(t.transpose(2, 0, 1), (xy[:, ids] - x).T[:, :, None])[:, :, 0].T
        step = np.clip(step, -1.0, 1.0)
        lam = lam + np.vstack([-step.sum(axis=0), step])
        if ids.size == 0 or np.max(np.abs(step)) < 1e-12:
            break
    # Newton can end anywhere for a point outside of the triangle: the residual tells if this is the point
    x, _ = tri6_map(nodes, tris[:, tri], lam)
    residual = np.abs(x - xy[:, ids]).max(axis=0)
    found = np.flatnonzero((lam.min(axis=0) > -1e-7) & (residual < 1e-7 * (high - low).max(initial=0.0)))
    _, first = np.unique(ids[found], return_index=True)
    keep = found[first]
    # Just inside the straight triangle, so that it is found there
    lam = np.maximum(lam[:, keep], 1e-9)
    lam /= lam.sum(axis=0)
    _, t = tri6_map(nodes, tris[:, tri[keep]], lam)
    corners = nodes[:, tris[:3, tri[keep]]]
    straight = (corners[:, 1:] - corners[:, :1]).transpose(2, 0, 1)
    D = t.transpose(2, 0, 1) @ np.linalg.inv(straight)
    return ids[keep], tri[keep], np.einsum("kn,dkn->dn", lam, corners), D


############################################################
#                      CURVED ELEMENTS                     #
############################################################


class CurvedGeometry(Saveable):
    """The curved elements of a mesh: only the tetrahedra with at least one displaced edge are stored."""

    def __init__(self, mesh: Mesh3D, edges: np.ndarray, displacements: np.ndarray, unused: np.ndarray | None = None):
        """Selects the tetrahedra next to the curved edges and flattens those that would be too distorted.

        Args:
            mesh (Mesh3D): The mesh
            edges (np.ndarray): The sorted indices (n,) of the curved edges
            displacements (np.ndarray): Their displacements (3, n)
            unused (np.ndarray | None, optional): The tetrahedra that are not part of the system, those inside
                conductors and voids. They do not limit the curvature. Defaults to None.
        """
        self.mesh: Mesh3D = mesh
        lookup = np.zeros((mesh.n_edges, 3))
        lookup[edges] = displacements.T
        curved = np.zeros(mesh.n_edges, dtype=bool)
        curved[edges] = True
        # Sorted, so that an element is found with a binary search
        self.tets: np.ndarray = np.flatnonzero(np.any(curved[mesh.tet_to_edge], axis=0))
        # The elements inside conductors that cannot follow the surface, they stay straight
        self.folded: np.ndarray = np.zeros(0, dtype=np.int64)
        self._limit_distortion(lookup, np.zeros(0, dtype=np.int64) if unused is None else unused)
        # The displacements (n_curved_tets, 6, 3) in the order of Mesh3D.tet_to_edge, and those of the edges
        self.displacements: np.ndarray = lookup[mesh.tet_to_edge[:, self.tets].T]
        self.edges: np.ndarray = np.flatnonzero(np.any(lookup != 0, axis=1))
        self.edge_displacements: np.ndarray = lookup[self.edges].T
        # Identifies the geometry, for caches
        self.key: int = hash((self.edges.tobytes(), self.edge_displacements.tobytes()))

    def _gradients(self, tets: np.ndarray) -> np.ndarray:
        """The gradients (4, 3, n) of the barycentric coordinates of the straight tetrahedra."""
        p = self.mesh.nodes[:, self.mesh.tets[:, tets]]  # (3, 4, n)
        T = np.moveaxis(p[:, 1:] - p[:, :1], 2, 0)  # columns are the edge vectors from vertex 0
        inverse = np.moveaxis(np.linalg.inv(T), 0, 2)
        return np.concatenate([-np.sum(inverse, axis=0, keepdims=True), inverse])

    @staticmethod
    def _jacobian(gradients: np.ndarray, d: np.ndarray, lam: np.ndarray) -> np.ndarray:
        """D = ∂x/∂y (n, 3, 3) at one point per element.

        Args:
            gradients (np.ndarray): The barycentric gradients (4, 3, n)
            d (np.ndarray): The edge displacements (n, 6, 3)
            lam (np.ndarray): The barycentric coordinates (4, n)
        """
        i, j = _TET_EDGES
        grad_phi = 4 * (lam[i][:, None] * gradients[j] + lam[j][:, None] * gradients[i])  # (6, 3, n)
        return np.eye(3) + np.einsum("nei,ejn->nij", d, grad_phi)

    def _limit_distortion(self, lookup: np.ndarray, unused: np.ndarray) -> None:
        """Scales the displacements down (in place) around elements that would be inverted or too distorted.

        The elements in ``unused`` only fill the inside of a conductor. In a wall that is thinner than the sagitta of
        its edges they fold over, while the elements on both sides of it are fine. So they do not flatten the surface:
        they stay straight themselves, and nothing is computed in them.
        """
        if self.tets.size == 0:
            return
        mesh = self.mesh
        gradients = self._gradients(self.tets)
        points = np.vstack([np.eye(4), (np.eye(4)[_TET_EDGES[0]] + np.eye(4)[_TET_EDGES[1]]) / 2, np.full((1, 4), 0.25)])

        def distorted(ids: np.ndarray) -> np.ndarray:
            if ids.size == 0:
                return ids
            d = lookup[mesh.tet_to_edge[:, self.tets[ids]].T]
            g = gradients[:, :, ids]
            det = np.min([np.linalg.det(self._jacobian(g, d, np.tile(p[:, None], ids.size))) for p in points], axis=0)
            return ids[det < _MIN_JACOBIAN]

        limited: set[int] = set()
        used = ~np.isin(self.tets, unused)
        active = np.flatnonzero(used)
        for step in range(7):
            bad = np.unique(mesh.tet_to_edge[:, self.tets[distorted(active)]])
            if bad.size == 0:
                break
            limited.update(bad[np.any(lookup[bad] != 0, axis=1)].tolist())
            lookup[bad] *= 0.5 if step < 6 else 0.0
            # Only the elements around a changed edge have to be checked again
            changed = np.zeros(mesh.n_edges, dtype=bool)
            changed[bad] = True
            active = np.flatnonzero(used & np.any(changed[mesh.tet_to_edge[:, self.tets]], axis=0))
        if limited:
            logger.debug(f"The curvature of {len(limited)} mesh edges was reduced to keep the elements valid.")
        folded = distorted(np.flatnonzero(~used))
        self.folded = self.tets[folded]
        self.tets = np.delete(self.tets, folded)

    def tri_displacements(self, tri_ids: np.ndarray) -> np.ndarray | None:
        """The displacements (n, 3, 3) of the edges (rows) of triangles, or None if all of them are flat."""
        edges = self.mesh.tri_to_edge[:, tri_ids]
        pos = np.minimum(np.searchsorted(self.edges, edges), max(self.edges.size - 1, 0))
        if self.edges.size == 0 or not np.any(found := self.edges[pos] == edges):
            return None
        return np.ascontiguousarray((self.edge_displacements[:, pos] * found).transpose(2, 1, 0))

    def displaced_centers(self, edge_ids: np.ndarray) -> np.ndarray:
        """The displacements (3, n) of the midpoints of the given edges, zero for the straight ones."""
        if self.edges.size == 0:
            return np.zeros((3, len(edge_ids)))
        pos = np.minimum(np.searchsorted(self.edges, edge_ids), self.edges.size - 1)
        return self.edge_displacements[:, pos] * (self.edges[pos] == edge_ids)

    def locate(self, xyz: np.ndarray, tets: np.ndarray) -> np.ndarray:
        """Corrects the tetrahedron of points near curved geometry, given the one that contains it in the straight mesh.

        Args:
            xyz (np.ndarray): The points (3, n)
            tets (np.ndarray): The tetrahedron of each point in the straight mesh, -1 if there is none

        Returns:
            np.ndarray: The tetrahedra in the curved mesh, -1 if there is none
        """
        mesh = self.mesh
        tets = np.array(tets)
        if self.tets.size == 0:
            return tets
        folded = np.zeros(mesh.n_tets + 1, dtype=bool)  # one more for the index -1
        folded[self.folded] = True
        found = np.zeros(tets.shape[0], dtype=bool)

        def walk(points: np.ndarray, start: np.ndarray) -> None:
            """Goes from the curved elements start through the mesh to those that contain the points."""
            pos = np.minimum(np.searchsorted(self.tets, start), self.tets.size - 1)
            curved = self.tets[pos] == start
            active, current = points[curved], start[curved]
            for _ in range(10):
                if active.size == 0:
                    break
                y, mapped, _ = self.to_straight(xyz[:, active], current)
                lam = np.einsum("kjn,jn->kn", self._gradients(current), y - mesh.nodes[:, mesh.tets[0, current]])
                lam[0] += 1.0
                worst = np.argmin(lam, axis=0)
                inside = lam[worst, np.arange(active.size)] > -1e-6
                # The mapping can end anywhere for a point outside of the element: check that it is this point
                d = self.displacements[np.searchsorted(self.tets, current[mapped])]
                i, j = _TET_EDGES
                back = y[:, mapped] + np.einsum("en,nei->in", 4 * lam[i][:, mapped] * lam[j][:, mapped], d)
                error = np.linalg.norm(back - xyz[:, active[mapped]], axis=0)
                inside[mapped] &= error <= 1e-4 * np.linalg.norm(d, axis=2).max(axis=1)
                tets[active[inside]] = current[inside]
                found[active[inside]] = True
                # The others continue in the tetrahedron on the other side of the face they are beyond
                face = mesh.tri_to_tet[:, mesh.tet_to_tri[_OPPOSITE_FACE[worst], current]]
                neighbour = np.maximum(np.where(face[0] == current, face[1], face[0]), -1)
                # Behind the surface of a thin wall: the point is in the conductor
                behind = ~inside & folded[neighbour]
                tets[active[behind]] = neighbour[behind]
                go_on = ~inside & (neighbour >= 0) & ~behind
                active, current = active[go_on], neighbour[go_on]

        walk(np.arange(tets.shape[0]), tets.copy())
        # Points between the chord and the arc, outside of the straight mesh or in a wall whose elements stay straight:
        # begin at the closest curved edges
        outside = np.flatnonzero(~found & ((tets < 0) | folded[tets]))
        if outside.size > 0:
            edge_tet = np.full(mesh.n_edges, -1, dtype=np.int64)
            edge_tet[mesh.tet_to_edge[:, self.tets]] = self.tets
            tree = cKDTree((mesh.edge_centers[:, self.edges] + self.edge_displacements).T)
            distance, closest = tree.query(xyz[:, outside].T, k=np.arange(1, min(4, self.edges.size) + 1))
            for column in range(closest.shape[1]):
                edges = self.edges[closest[:, column]]
                near = (distance[:, column] < mesh.edge_lengths[edges]) & ~found[outside]
                walk(outside[near], edge_tet[edges[near]])
        return tets

    def to_straight(self, xyz: np.ndarray, tets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Maps points inside curved elements to the straight elements, where the basis functions are defined.

        Args:
            xyz (np.ndarray): The points (3, n)
            tets (np.ndarray): The tetrahedron (n,) of each point

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: All points (3, n) with those in curved elements mapped, the
            indices (m,) of the mapped points, and D (m, 3, 3) at these points.
        """
        xyz = np.array(xyz, dtype=np.float64)
        pos = np.minimum(np.searchsorted(self.tets, tets), max(self.tets.size - 1, 0))
        ids = np.flatnonzero(self.tets[pos] == tets) if self.tets.size else np.zeros(0, dtype=np.int64)
        if ids.size == 0:
            return xyz, ids, np.zeros((0, 3, 3))
        d = self.displacements[pos[ids]]
        elements, inverse = np.unique(pos[ids], return_inverse=True)
        g = self._gradients(self.tets[elements])[:, :, inverse]
        origin = self.mesh.nodes[:, self.mesh.tets[0, self.tets[pos[ids]]]]
        target = xyz[:, ids]
        y = target.copy()
        i, j = _TET_EDGES

        def barycentric(y: np.ndarray) -> np.ndarray:
            lam = np.einsum("kjn,jn->kn", g, y - origin)
            lam[0] += 1.0
            return lam

        size = np.linalg.norm(d, axis=2).max(axis=1)
        for _ in range(8):
            lam = barycentric(y)
            D = self._jacobian(g, d, lam)
            residual = y + np.einsum("en,nei->in", 4 * lam[i] * lam[j], d) - target
            if np.all(np.linalg.norm(residual, axis=0) <= 1e-10 * size):
                break
            y = y - np.linalg.solve(D, residual.T[:, :, None])[:, :, 0].T
        xyz[:, ids] = y
        return xyz, ids, self._jacobian(g, d, barycentric(y))
