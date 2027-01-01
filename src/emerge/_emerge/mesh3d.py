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

# Last Cleanup: 2026-03-04
from __future__ import annotations
from ._global import _GlobalHandler
import gmsh  # type: ignore
import numpy as np
from typing import Union, List, Tuple, Callable, Any
from collections import defaultdict
from loguru import logger
from .bc import Periodic
from emsutil import Saveable
from emr import mesh3d as _emr_mesh
from .curvature import CurvedGeometry, quadratic_triangles

_MISSING_ID: int = -1234


class MeshException(Exception):
    pass


def shortest_distance(point_cloud):
    """
    Compute the shortest distance between any two points in a 3D point cloud.

    Parameters:
    - point_cloud: np.ndarray of shape (3, N)

    Returns:
    - min_dist: float, the shortest distance
    """
    # Transpose to shape (N, 3)
    points = point_cloud.T  # Shape (N, 3)

    # Compute pairwise squared distances (broadcasting)
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]  # Shape (N, N, 3)
    dist_sq = np.einsum("ijk,ijk->ij", diff, diff)  # Shape (N, N)

    # Avoid zero on diagonal (distance to self), set to np.inf
    np.fill_diagonal(dist_sq, np.inf)

    # Return minimum distance
    return np.sqrt(np.min(dist_sq))


def tri_ordering(i1: int, i2: int, i3: int) -> int:
    """Takes two integer indices of triangle verticces and determines if they are in increasing order or decreasing order.
    It ignores cyclic shifts of the indices. so (4,10,21) == (10,21,4) == (21,4,10)

    for triangle (4,10,20) (for example)
    (4,10,20): In co-ordering of phase = 0: i1 < i2, i2 < i3, i3 > i1: 4-10-20-4 diffs = +6 +10 -16
    (10,20,4): In co-order shift 1: i1 < i2, i2 > i3, i3 < i1: 10-20-4-10 diffs = 10 -16 - (6)
    (20,4,10): In co-order shift 2: i1 > i2, i2 < i3, i3 < i1:

    For triangle (20,10,4)
    (20,10,3): i1 > i2, i2 > i3
    (10,3,20): i1 > i2, i2 < i3
    (3,20,10): i1 < i2, i2 > i3
    """
    return np.sign(np.sign(i2 - 1) + np.sign(i3 - i2) + np.sign(i1 - i3))


def _tet_volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Volumes of the tetrahedra tets (4, N) with vertex coordinates nodes (3, M)."""
    x1, x2, x3, x4 = (nodes[:, tets[i, :]] for i in range(4))
    a, b, c = x1 - x4, x2 - x4, x3 - x4
    vol = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    return np.abs(vol) / 6.0


def _tri_areas(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Areas of the triangles tris (3, N) with vertex coordinates nodes (3, M)."""
    x1, x2, x3 = (nodes[:, tris[i, :]] for i in range(3))
    e1, e2 = x2 - x1, x3 - x1
    av = np.array((
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ))
    return np.sqrt(av[0] ** 2 + av[1] ** 2 + av[2] ** 2) / 2


def _dict_lookup(mapping: dict[int, int]) -> Callable[[np.ndarray], np.ndarray]:
    """Returns a vectorized function that maps an integer array through the dictionary mapping."""
    keys = np.fromiter(mapping.keys(), dtype=np.int64, count=len(mapping))
    vals = np.fromiter(mapping.values(), dtype=np.int64, count=len(mapping))
    order = np.argsort(keys)
    keys, vals = keys[order], vals[order]

    def lookup(arr) -> np.ndarray:
        return vals[np.searchsorted(keys, np.asarray(arr, dtype=np.int64))]

    return lookup


class Mesh:
    _MISSING_ID: int = _MISSING_ID
    pass


class Mesh3D(Mesh, Saveable):
    """A Mesh managing all 3D mesh related properties.

    Relevant mesh data such as mappings between nodes(vertices), edges, triangles and tetrahedra
    are managed by the Mesh3D class. Specific information regarding to how actual field values
    are mapped to mesh elements is managed by the FEMBasis class.

    The goal of this class is to take all information from GMSH and put it into EMerge so that in principle,
    GMSH can be forgotton about after generating the mesh.

    The reason is that reloading GMSH .msh files seems to be unreliable causing assignments of tags to be corrupted.

    The Mesh3D class is thus called after GMSH is done meshing.

    Mesh post-processing in Python is slow and because GMSH is needed, this is hard to delegate to external libraries.
    As a consequence, EMerge opts to rely a lot on caching mappings between mesh entities which will increase RAM usage but save
    time when requireing specific Mesh properties.

    """

    _MISSING_ID: int = _MISSING_ID

    def __init__(self):

        # GMSH tags of mesh entities are only needed while building the mesh (_pre_update) and are not stored.
        # Lookups by vertex indices (get_edge, get_tri, get_tet) search the index arrays instead of keeping
        # dictionaries, which cost several hundred bytes per entity.

        # All spatial objects
        self.nodes: np.ndarray = np.array([])
        self.n_i2t: np.ndarray = np.array([], dtype=np.int64)   # hertzon: GMSH node tag per node index

        # tets colletions
        self.tets: np.ndarray = np.array([])
        self.centers: np.ndarray = np.array([])

        # triangles
        self.tris: np.ndarray = np.array([])
        self.areas: np.ndarray = np.array([])
        self.tri_centers: np.ndarray = np.array([])

        # edges
        self.edges: np.ndarray = np.array([])
        self.edge_centers: np.ndarray = np.array([])
        self.edge_lengths: np.ndarray = np.array([])

        # The mesh edges on curved geometry (sorted indices) and the displacement (3, n) of their midpoints from the
        # chord to the CAD geometry. All other quantities are those of the straight sided mesh. See curvature.py
        self.curved_edges: np.ndarray = np.zeros(0, dtype=np.int64)
        self.curved_displacements: np.ndarray = np.zeros((3, 0))

        # Mappings

        # These mapping where possible associate mesh entities such as triangles, tetrahedra and vertices
        # with those attached/or contained by them. tet_to_edge tells you which edges are contained in a tet
        # where edge_to_tet (not used) would tell you which tets contain any given edge.
        self.tet_to_edge: np.ndarray = np.array([])
        self.tet_to_tri: np.ndarray = np.array([])
        self.tri_to_tet: np.ndarray = np.array([])
        self.tri_to_edge: np.ndarray = np.array([])

        # Physics mappings
        # TODO: These should be removable.
        self.tet_to_field: np.ndarray = np.array([])
        self.edge_to_field: np.ndarray = np.array([])
        self.tri_to_field: np.ndarray = np.array([])

        ## States
        # If the mesh is defined after GMSH meshing
        self.defined: bool = False
        # If the mesh is only that of a quick mesh (in which case actual meshing should be done)
        self._quick_mesh: bool = False

        ## Memory
        # These
        self.geonodes: list[
            int
        ] = []  # All nodes that are characteristic of the geometry (excluding mesh nodes)

        # These quantities link more abstract geometric entities such as boxes/faces etc to their
        # respective triangles, nodes etc. They link GMSH tags to mesh indices
        self.ftag_to_tri: dict[int, list[int]] = dict()
        self.ftag_to_edge: dict[int, list[int]] = dict()
        self.vtag_to_tet: dict[int, list[int]] = dict()
        self.etag_to_edge: dict[int, list[int]] = dict()

        ## Dervied

        # These quanties link dimension tag pairs (dim,tag) to geometric quantities such as coordiantes and indices
        self.dimtag_to_center: dict[tuple[int, int], tuple[float, float, float]] = (
            dict()
        )
        self.dimtag_to_edges: dict[tuple[int, int], np.ndarray] = dict()
        self.dimtag_to_nodes: dict[tuple[int, int], np.ndarray] = dict()
        self.dimtag_to_bb: dict[tuple[int, int], np.ndarray] = dict()
        self.ftag_to_normal: dict[int, np.ndarray] = dict()
        self.ftag_to_point: dict[int, np.ndarray] = dict()

        # This list specifically contains those faces that form the exterior of the simulation domain.
        self.exterior_face_tags: list[int] = []

    @property
    def n_edges(self) -> int:
        """Return the number of edges"""
        return self.edges.shape[1]

    @property
    def n_tets(self) -> int:
        """Return the number of tets"""
        return self.tets.shape[1]

    @property
    def n_tris(self) -> int:
        """Return the number of triangles"""
        return self.tris.shape[1]

    @property
    def n_nodes(self) -> int:
        """Return the number of nodes"""
        return self.nodes.shape[1]

    @property
    def ftag_to_node(self) -> dict[int, list[int]]:
        """[Written by Claude] The node indices of every face tag, derived from ftag_to_tri (not stored)."""
        return {
            tag: np.unique(self.tris[:, np.asarray(tris, dtype=np.int64)]).tolist()
            for tag, tris in self.ftag_to_tri.items()
        }

    @ftag_to_node.setter
    def ftag_to_node(self, value) -> None:
        """Ignored: files saved before ftag_to_node was derived still restore it."""

    @staticmethod
    def _find(table: np.ndarray, *ids) -> int:
        """[Written by Claude] Column of table holding the vertex set ids, or _MISSING_ID."""
        query = np.array([[int(i)] for i in ids], dtype=np.int64)
        return int(_emr_mesh.find_columns(np.ascontiguousarray(table, dtype=np.int64), query)[0])

    def get_edge(self, i1: int, i2: int, skip: bool = False) -> int:
        """Return the edge index given the two node indices"""
        if i1 == i2:
            raise MeshException("Edge cannot be formed by the same node.")
        result = self._find(self.edges, i1, i2)
        if result == _MISSING_ID and not skip:
            raise MeshException(f"There is no edge with indices {i1}, {i2}")
        return result

    def get_tri(self, i1, i2, i3) -> int:
        """Return the triangle index given the three node indices"""
        i11, i21, i31 = tuple(sorted((int(i1), int(i2), int(i3))))
        output = self._find(self.tris, i1, i2, i3)
        if output == _MISSING_ID:
            _GlobalHandler.active().debugcollector.add_report(
                f"Mesh3D: The program is crashed due to a non existing triangle {i11}, {i21}, {i31}. This occurs often if surfaces stick out of the 3D domain.\n"
                + "Only 3D volumes can be meshed. Parts or entire simulations that are two dimensional will cause this problem."
            )
            raise MeshException(
                f"There is no triangle with indices {i11}, {i21}, {i31}"
            )
        return output

    def get_tet(self, i1, i2, i3, i4) -> int:
        """Return the tetrahedron index given the four node indices"""
        output = self._find(self.tets, i1, i2, i3, i4)
        if output == _MISSING_ID:
            raise MeshException(
                f"There is no tetrahedron with indices {i1}, {i2}, {i3}, {i4}"
            )
        return output

    def get_tetrahedra(self, vol_tags: Union[int, list[int]]) -> np.ndarray:
        if isinstance(vol_tags, int):
            vol_tags = [vol_tags]

        indices = []
        for voltag in vol_tags:
            indices.extend(self.vtag_to_tet[voltag])
        return np.array(indices)

    def get_triangles(self, face_tags: Union[int, list[int]]) -> np.ndarray:
        """Returns a numpyarray of all the triangles that belong to the given face tags"""
        if isinstance(face_tags, int):
            face_tags = [face_tags]
        indices = []
        for facetag in face_tags:
            indices.extend(self.ftag_to_tri[facetag])
        if any([(i is None) for i in indices]):
            logger.error(
                "Clearing None indices: ",
                [i for i, ind in enumerate(indices) if ind is None],
            )
            logger.error(
                "This is usually a sign of boundaries sticking out of domains. Please check your Geometry."
            )
            indices = [i for i in indices if i is not None]

        return np.array(indices)

    def _domain_edge(self, dimtag: tuple[int, int]) -> np.ndarray:
        """Returns a np.ndarray of all edge indices corresponding to a set of dimension tags.

        Args:
            dimtags (list[tuple[int,int]]): A list of dimtags.

        Returns:
            np.ndarray: The list of mesh edge element indices.
        """
        dimtags_edge = []
        d, t = dimtag
        if d == 0:
            return np.ndarray([], dtype=np.int64)
        if d == 1:
            dimtags_edge.append((1, t))
        if d == 2:
            dimtags_edge.extend(gmsh.model.getBoundary([(d, t)], False, False))
        if d == 3:
            dts = gmsh.model.getBoundary([(d, t)], False, False)
            dimtags_edge.extend(gmsh.model.getBoundary(dts, False, False))

        edge_ids = []
        for tag in dimtags_edge:
            edge_ids.extend(self.etag_to_edge[tag[1]])
        edge_ids = np.array(edge_ids)
        return edge_ids

    def domain_edges(self, dimtags: list[tuple[int, int]]) -> np.ndarray:
        """Returns a np.ndarray of all edge indices corresponding to a set of dimension tags.

        Args:
            dimtags (list[tuple[int,int]]): A list of dimtags.

        Returns:
            np.ndarray: The list of mesh edge element indices.
        """

        edge_ids = []
        for dt in dimtags:
            edge_ids.extend(self.dimtag_to_edges[dt])
        edge_ids = np.array(edge_ids)
        return edge_ids

    def get_face_tets(self, *taglist: list[int]) -> np.ndarray:
        """Return a list of a tetrahedrons that share a node with any of the nodes in the provided face."""
        tritags = []
        for tags in taglist:
            for tag in tags:
                tritags.extend(self.ftag_to_tri[tag])
        tettags = np.unique(self.tri_to_tet[:, tritags].flatten())
        tettags = tettags[tettags != _MISSING_ID]
        return np.sort(tettags)

    def _get_tet_to_tag(self) -> np.ndarray:
        """Returns an array that counts which domain tag is assigned to each tetrahedron

        Returns:
            np.ndarray: _description_
        """
        tags = np.zeros((self.n_tets,), dtype=np.int64)
        for tag, tets in self.vtag_to_tet.items():
            tags[tets] = tag
        return tags
    
    def _get_dimtags(
        self, nodes: list[int] | None = None, edges: list[int] | None = None
    ) -> list[tuple[int, int]]:
        """Returns the geometry dimtags associated with a set of nodes and edges"""
        if nodes is None:
            nodes = []
        if edges is None:
            edges = []
        nodes = set(nodes)
        edges = set(edges)
        dimtags = []

        # Test faces
        for tag, f_nodes in self.ftag_to_node.items():
            if set(f_nodes).isdisjoint(nodes):
                continue
            dimtags.append((2, tag))

        for tag, f_edges in self.ftag_to_edge.items():
            if set(f_edges).isdisjoint(edges):
                continue
            dimtags.append((2, tag))

        # test volumes
        for tag, f_tets in self.vtag_to_tet.items():
            v_nodes = set(self.tets[:, f_tets].flatten())
            if not v_nodes.isdisjoint(nodes):
                dimtags.append((3, tag))
            v_edges = set(self.tet_to_edge[:, f_tets].flatten())
            if not v_edges.isdisjoint(edges):
                dimtags.append((3, tag))
        return sorted(dimtags)

    def get_nodes(self, face_tags: Union[int, list[int]]) -> np.ndarray:
        """Returns a numpyarray of all the nodes that belong to the given face tags"""
        if isinstance(face_tags, int):
            face_tags = [face_tags]

        nodes = []
        for facetag in face_tags:
            nodes.extend(self.ftag_to_node[facetag])

        return np.array(sorted(list(set(nodes))))

    def get_edges(self, face_tags: Union[int, list[int]]) -> np.ndarray:
        """Returns a numpyarray of all the edges that belong to the given face tags"""
        if isinstance(face_tags, int):
            face_tags = [face_tags]

        edges = []
        for facetag in face_tags:
            edges.extend(self.ftag_to_edge[facetag])

        return np.array(sorted(list(set(edges))))

    def diagnose(self) -> None:
        """Executes a diagnosis for the mesh to make sure that it is properly defined."""

        # Every node and tet index has a GMSH tag by construction (they are enumerated from GMSH in _pre_update).

        # Check if the mesh is densely connected
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        row = self.edges[0, :]
        col = self.edges[1, :]
        data = np.ones(len(row))
        adj_matrix = csr_matrix((data, (row, col)), shape=(self.n_nodes, self.n_nodes))
        n_components, labels = connected_components(
            csgraph=adj_matrix, directed=False, return_labels=True
        )
        if n_components != 1:
            component_sizes = np.bincount(labels)
            raise MeshException(
                f"Mesh is not densely connected: found {n_components} disconnected components "
                f"with sizes {component_sizes.tolist()}. "
                f"This may indicate gaps or disconnected regions in the geometry."
            )

        # Check tet-to-edge and tet-to-tri
        pointed_edges = np.zeros((self.n_edges,), dtype=np.bool_)
        pointed_tris = np.zeros((self.n_tris,), dtype=np.bool_)
        pointed_tris[self.tet_to_tri] = True
        pointed_edges[self.tet_to_edge] = True
        
        if not np.all(pointed_edges):
            orphan_edges = np.where(~pointed_edges)[0]
            raise MeshException(
                f"{len(orphan_edges)} edges in the mesh are not referenced by any tetrahedron. "
                f"First few orphan edge indices: {orphan_edges[:10].tolist()}. "
                f"This may indicate surface-only elements from the geometry import."
            )
        if not np.all(pointed_tris):
            orphan_tris = np.where(~pointed_tris)[0]
            raise MeshException(
                f"{len(orphan_tris)} triangles in the mesh are not referenced by any tetrahedron. "
                f"First few orphan triangle indices: {orphan_tris[:10].tolist()}. "
                f"This may indicate surface-only elements from the geometry import."
            )

        # Compute volumes and areas
        zero_volume = np.flatnonzero(_tet_volumes(self.nodes, self.tets) == 0.0)
        if zero_volume.size > 0:
            i = int(zero_volume[0])
            logger.error(
                f"Zero volume tetrahedron at index {i}. This points to degenerate geometries."
            )
            raise MeshException(
                f"Zero volume tetrahedron at index {i}. This points to degenerate geometries."
            )
        zero_area = np.flatnonzero(_tri_areas(self.nodes, self.tris) == 0.0)
        if zero_area.size > 0:
            i = int(zero_area[0])
            logger.error(
                f"Zero area triangle at index {i}. This points to degenerate geometries."
            )
            raise MeshException(
                f"Zero area triangle at index {i}. This points to degenerate geometries."
            )

    def fix_zero_volumes(
        self, tol: float = 1e-25, perturbation: float = 1e-12, respect_boundaries=True
    ):
        """Attempt to fix zero-volume tetrahedra by minimally perturbing a non-boundary node.

        For each degenerate tet, finds a node that is not on any boundary (i.e. not in
        ftag_to_node) and offsets it along the tet's normal direction by a small amount.

        Args:
            tol (float): Volume threshold below which a tet is considered degenerate.
            perturbation (float): The displacement magnitude applied to the chosen node.

        Raises:
            MeshException: If a degenerate tet has all four nodes on boundaries.
        """
        # Collect all boundary-constrained nodes into a set for fast lookup
        boundary_nodes = set()
        for node_list in self.ftag_to_node.values():
            boundary_nodes.update(node_list)

        n_fixed = 0

        # Only tets that are degenerate up front can be degenerate; each is re-checked with the current nodes.
        for itet in np.flatnonzero(_tet_volumes(self.nodes, self.tets) < tol):
            itet = int(itet)
            i1, i2, i3, i4 = self.tets[:, itet]
            V = _tet_volumes(self.nodes, self.tets[:, itet:itet + 1])[0]

            if V >= tol:
                continue

            # Find a node we're allowed to move (not on any boundary)
            tet_nodes = [i1, i2, i3, i4]
            if respect_boundaries:
                movable = [n for n in tet_nodes if n not in boundary_nodes]
            else:
                movable = tet_nodes
            if len(movable) == 0:
                raise MeshException(
                    f"Zero-volume tetrahedron at index {itet} with nodes {tet_nodes}, "
                    f"but all four nodes lie on boundary surfaces. "
                    f"Cannot fix by perturbation — the geometry itself is degenerate."
                )

            # Compute the normal of the plane formed by the other three nodes
            target = movable[0]
            others = [n for n in tet_nodes if n != target]
            p0, p1, p2 = (
                self.nodes[:, others[0]],
                self.nodes[:, others[1]],
                self.nodes[:, others[2]],
            )

            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)

            if norm < 1e-30:
                # The three other nodes are also degenerate (collinear) — perturb in an arbitrary direction
                # Pick the axis along which the tet has the least extent
                all_coords = np.column_stack([self.nodes[:, n] for n in tet_nodes])
                extents = np.ptp(all_coords, axis=1)
                axis = np.argmin(extents)
                direction = np.zeros(3)
                direction[axis] = 1.0
            else:
                direction = normal / norm

            self.nodes[:, target] += direction * perturbation
            n_fixed += 1

            # Verify it actually worked
            V_new = _tet_volumes(self.nodes, self.tets[:, itet:itet + 1])[0]
            if V_new < tol:
                logger.warning(
                    f"Tetrahedron {itet} still degenerate after perturbation (V={V_new}). "
                    f"Increasing perturbation."
                )
                self.nodes[:, target] += direction * perturbation * 100
                n_fixed  # already counted

        if n_fixed > 0:
            logger.warning(
                f"Fixed {n_fixed} zero-volume tetrahedra by perturbing non-boundary nodes "
                f"with magnitude {perturbation}."
            )

    def _pre_update(
        self,
        periodic_bcs: list[Periodic] | None = None,
        scale: float = 1.0,
        midpoints: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """Builds the mesh data properties

        Args:
            periodic_bcs (list[Periodic] | None, optional): A list of periodic boundary conditions. Defaults to None.
            scale (float, optional): The size of the mesh divided by the size of the CAD model. Defaults to 1.0.
            midpoints (tuple[np.ndarray, np.ndarray] | None, optional): The curved edges in CAD size, as given by
                curvature.gmsh_midpoints. Defaults to None (straight elements).

        Returns:
            None: None
        """

        # This function will take all GMSH information and build the mesh data properties.
        # Specific algorithmic choices are made for performance reasons. Before making any changes
        # tho this function, make sure to benchmark if the new code does not significantly slow down performance.

        # NEW VERSION
        logger.info("Generating internal mesh data.")
        if periodic_bcs is None:
            periodic_bcs = []

        # -----------------------------------------------------------------------------
        # Pull all mesh information out of GMSH
        # -----------------------------------------------------------------------------

        nodes, lin_coords, _ = gmsh.model.mesh.get_nodes()
        point_dimtags = gmsh.model.get_entities(0)
        edge_dimtags = gmsh.model.get_entities(1)
        face_dimtags = gmsh.model.get_entities(2)
        vol_dimtags = gmsh.model.get_entities(3)

        entity_set = {
            0: point_dimtags,
            1: edge_dimtags,
            2: face_dimtags,
            3: vol_dimtags,
        }
        _, edge_tags, edge_node_tags = gmsh.model.mesh.get_elements(1)
        _, _, tri_node_tags = gmsh.model.mesh.get_elements(2)
        _, tet_tags, tet_node_tags = gmsh.model.mesh.get_elements(3)
        _edge_entity_map = {
            t: gmsh.model.mesh.get_elements(1, t)[1]
            for d, t in gmsh.model.get_entities(1)
        }
        _edge_entity_map_2 = {
            t: gmsh.model.mesh.get_elements(1, t)[2]
            for d, t in gmsh.model.get_entities(1)
        }
        _face_entity_map = {
            t: gmsh.model.mesh.get_elements(2, t)[2]
            for d, t in gmsh.model.get_entities(2)
        }
        _vol_entity_map = {
            t: gmsh.model.mesh.get_elements(3, t)[2]
            for d, t in gmsh.model.get_entities(3)
        }

        for dim, dts in entity_set.items():
            self.dimtag_to_center.update(
                {dt: gmsh.model.occ.get_center_of_mass(*dt) for dt in dts}
            )
            
            self.dimtag_to_bb.update(
                {dt: np.array(gmsh.model.occ.get_bounding_box(*dt))*scale for dt in dts}
            )
        if scale != 1.0:
            self.dimtag_to_center = {dt: (x*scale, y*scale, z*scale) for dt, (x,y,z) in self.dimtag_to_center.items()}


        # -----------------------------------------------------------------------------
        # Start of Processing
        # -----------------------------------------------------------------------------

        # -----------------------------------------------------------------------------
        # Vertices
        # -----------------------------------------------------------------------------
        self.nodes = lin_coords.reshape(-1, 3).T
        # GMSH tag -> index mappings are local: nothing needs them once the mesh is built.
        n_t2i = {t: i for i, t in enumerate(np.asarray(nodes, dtype=np.int64).tolist())}
        # [Written by Claude] hertzon: the GMSH node tag of every node index, as an array (8 bytes per node). The
        # Hertzon mesh refinement maps EMerge nodes to its own mesh through these tags.
        self.n_i2t = np.asarray(nodes, dtype=np.int64).copy()

        logger.trace(f"Total of {self.nodes.shape[1]} nodes imported.")

        # -----------------------------------------------------------------------------
        # Tetrahedra
        # -----------------------------------------------------------------------------

        # The algorithm assumes that only one domain tag is returned in this function.
        # Hence the use of tri_node_tags[0] in the next line. If domains are missing.
        # Make sure to combine all the entries in the tri-node-tags list

        tet_node_ids = _dict_lookup(n_t2i)(tet_node_tags[0])

        self.tets = tet_node_ids.reshape(-1, 4).T
        self.centers = (
            self.nodes[:, self.tets[0, :]]
            + self.nodes[:, self.tets[1, :]]
            + self.nodes[:, self.tets[2, :]]
            + self.nodes[:, self.tets[3, :]]
        ) / 4
        logger.trace(f"Total of {self.tets.shape[1]} tetrahedra imported.")

        # -----------------------------------------------------------------------------
        # Resorting nodes to keep Periodic boundaries consistent
        # -----------------------------------------------------------------------------

        # Resort node indices to be sorted on all periodic conditions
        # This sorting makes sure that each edge and triangle on a source face is
        # sorted in the same order as the corresponding target face triangle or edge.
        # In other words, if a source face triangle or edge index i1, i2, i3 is mapped to j1, j2, j3 respectively
        # Then this ensures that if i1>i2>i3 then j1>j2>j3

        for bc in periodic_bcs:
            logger.trace(f"reassigning ordered node numbers for periodic boundary {bc}")
            nodemap, ids1, ids2 = self._pre_derive_node_map(bc, n_t2i)
            nodemap = {int(a): int(b) for a, b in nodemap.items()}
            self.nodes[:, ids2] = self.nodes[:, ids1]
            node_lut = np.arange(self.nodes.shape[1], dtype=np.int64)
            node_lut[np.fromiter(nodemap.keys(), dtype=np.int64, count=len(nodemap))] = np.fromiter(
                nodemap.values(), dtype=np.int64, count=len(nodemap)
            )
            self.tets = node_lut[self.tets]
            n_t2i = {t: nodemap.get(i, i) for t, i in n_t2i.items()}
            for t, i in n_t2i.items():         # hertzon: as the inverse mapping before 3.0.8
                self.n_i2t[i] = t

        # -----------------------------------------------------------------------------
        # Extracting Edges and Triangles
        # -----------------------------------------------------------------------------

        # EMerge uses the ordered numbering logic. Edges and triangles
        # can be hashed assuming that indices of their constituent vertices
        # are always ordered, thus a triangle (10,5,1) is hashed as (1,5,10).
        # Both are returned sorted lexicographically.
        self.edges, self.tris = _emr_mesh.extract_edges_tris(self.tets)

        logger.trace(
            f"Total of {self.edges.shape[1]} unique edges and {self.tris.shape[1]} unique triangles."
        )

        # -----------------------------------------------------------------------------
        # Creating inverse mappings from edge/tri/tet id-tuples to integers
        # -----------------------------------------------------------------------------

        # Map edge index tuples to edge indices
        # This mapping tells which characteristic index pair (4,3) maps to which edge
        logger.trace("Constructing tet/tri/edge and node mappings.")
        nN = self.nodes.shape[1]
        nE = self.edges.shape[1]
        nR = self.tris.shape[1]
        nT = self.tets.shape[1]

        _sorted_edges = self.edges
        _sorted_tris = np.sort(self.tris, axis=0)
        _sorted_tets = np.sort(self.tets, axis=0)

        # -----------------------------------------------------------------------------
        # Constructucting Tet -> Edge/Tri mapping
        # -----------------------------------------------------------------------------
        # Local edge order: (1,2), (1,3), (1,4), (2,3), (4,2), (3,4)
        # Local triangle order: (1,2,3), (1,3,4), (1,4,2), (2,3,4)
        self.tet_to_edge, self.tet_to_tri = _emr_mesh.tet_to_edge_tri(self.tets, self.edges, self.tris)

        # -----------------------------------------------------------------------------
        # Constructing Tri -> Tet mapping
        # -----------------------------------------------------------------------------

        n_tets = self.tets.shape[1]
        n_tris = self.tris.shape[1]
        flat_tris = self.tet_to_tri.ravel(order="F")
        flat_tets = np.repeat(np.arange(n_tets, dtype=int), 4)
        sort_idx = np.argsort(flat_tris, stable=True)
        sorted_tris = flat_tris[sort_idx]
        sorted_tets = flat_tets[sort_idx]
        self.tri_to_tet = np.full((2, n_tris), _MISSING_ID, dtype=int)
        _, first_idx, counts = np.unique(
            sorted_tris, return_index=True, return_counts=True
        )
        self.tri_to_tet[0, sorted_tris[first_idx]] = sorted_tets[first_idx]
        mask2 = counts == 2
        self.tri_to_tet[1, sorted_tris[first_idx[mask2]]] = sorted_tets[
            first_idx[mask2] + 1
        ]

        # -----------------------------------------------------------------------------
        # Triangle GMSH Tag to Index Mapping
        # -----------------------------------------------------------------------------

        # The algorithm assumes that only one domain tag is returned in this function.
        # Hence the use of tri_node_tags[0] in the next line. If domains are missing.
        # Make sure to combine all the entries in the tri-node-tags list
        # assuming only one element type here (tri3)

        # tri tags are all labels for all triangular elements in the Mesh

        n_t2i_lookup = _dict_lookup(n_t2i)
        tri_nodes = n_t2i_lookup(tri_node_tags[0]).reshape(-1, 3)

        tri_ids = _emr_mesh.find_columns(_sorted_tris, tri_nodes.T)
        try:
            missing = np.flatnonzero(tri_ids == _MISSING_ID)
            if missing.size > 0:
                raise KeyError(tuple(np.sort(tri_nodes[missing[0], :]).tolist()))
        except KeyError as e:
            logger.error(e)
            _GlobalHandler.active().debugcollector.add_report(
                "A missing key error usually indicates that there are flat geometries sticking out of the simulation domain.\nEMerge can only deal with volumetric data. Please check the geometry using .view(use_gmsh=True) before meshing to make sure no surfaces are sticking out of the domain."
            )
            raise e

        # -----------------------------------------------------------------------------
        # Triangle -> Edge and Edge -> Tri
        # -----------------------------------------------------------------------------

        _edge_keys = (
            np.minimum(self.edges[0], self.edges[1]).astype(np.int64) * nN
            + np.maximum(self.edges[0], self.edges[1])
        )
        _key_order = np.argsort(_edge_keys, kind="stable")
        _sorted_keys = _edge_keys[_key_order]
        _sorted_edge_ids = _key_order  # edge id at each position in the sorted key array

        def _lookup_edge(a, b):
            """Vectorized replacement for _edge_lookup_mat[a, b]."""
            key = np.minimum(a, b).astype(np.int64) * nN + np.maximum(a, b)
            pos = np.searchsorted(_sorted_keys, key)
            pos = np.clip(pos, 0, len(_sorted_keys) - 1)
            found = _sorted_keys[pos] == key
            return np.where(found, _sorted_edge_ids[pos], _MISSING_ID)

        self.tri_to_edge = np.zeros((3, self.tris.shape[1]), dtype=int)
        self.tri_to_edge[0] = _lookup_edge(_sorted_tris[0], _sorted_tris[1])
        self.tri_to_edge[1] = _lookup_edge(_sorted_tris[1], _sorted_tris[2])
        self.tri_to_edge[2] = _lookup_edge(_sorted_tris[0], _sorted_tris[2])

        # -----------------------------------------------------------------------------
        # Mesh Quantities
        # -----------------------------------------------------------------------------

        logger.trace("Computing derived quantaties (centres, areas and lengths).")
        # TRIANGLE CENTERS
        self.tri_centers = (
            self.nodes[:, self.tris[0, :]]
            + self.nodes[:, self.tris[1, :]]
            + self.nodes[:, self.tris[2, :]]
        ) / 3

        # EDGE CENTERS
        self.edge_centers = (
            self.nodes[:, self.edges[0, :]] + self.nodes[:, self.edges[1, :]]
        ) / 2

        # EDGE LENGTHS
        self.edge_lengths = np.sqrt(
            np.sum(
                (self.nodes[:, self.edges[0, :]] - self.nodes[:, self.edges[1, :]])
                ** 2,
                axis=0,
            )
        )

        # TRIANGLE AREAS
        Nxyz1 = self.nodes[:, self.tris[0, :]]
        Nxyz2 = self.nodes[:, self.tris[1, :]]
        Nxyz3 = self.nodes[:, self.tris[2, :]]

        e1 = Nxyz2 - Nxyz1
        e2 = Nxyz3 - Nxyz1
        av1 = e1[1, :] * e2[2, :] - e1[2, :] * e2[1, :]
        av2 = e1[2, :] * e2[0, :] - e1[0, :] * e2[2, :]
        av3 = e1[0, :] * e2[1, :] - e1[1, :] * e2[0, :]
        self.areas = np.sqrt(av1**2 + av2**2 + av3**2) / 2

        # -----------------------------------------------------------------------------
        # Edge GMSH Tag to Index Mapping
        # -----------------------------------------------------------------------------

        edge_tags = np.array(edge_tags).flatten()
        ent = np.array(edge_node_tags).reshape(-1, 2).T
        nET = ent.shape[1]
        ent_ids = n_t2i_lookup(ent.reshape(-1)).reshape(2, nET)
        if np.any(ent_ids[0] == ent_ids[1]):
            raise MeshException("Edge cannot be formed by the same node.")
        edge_t2i = dict(
            zip(
                edge_tags.astype(np.int64).tolist(),
                _emr_mesh.find_columns(self.edges, ent_ids).tolist(),
            )
        )
        edge_t2i = {key: value for key, value in edge_t2i.items() if value != _MISSING_ID}

        # -----------------------------------------------------------------------------
        # Curved edges
        # -----------------------------------------------------------------------------

        if midpoints is not None and midpoints[0].shape[1] > 0:
            node_ids = n_t2i_lookup(midpoints[0].ravel()).reshape(2, -1)
            curved_ids = _emr_mesh.find_columns(self.edges, node_ids)
            known = np.flatnonzero(curved_ids != _MISSING_ID)
            known = known[np.argsort(curved_ids[known])]
            self.curved_edges = curved_ids[known]
            self.curved_displacements = midpoints[1][:, known] * scale
            logger.debug(f"The mesh has {self.curved_edges.shape[0]} curved edges.")

        # -----------------------------------------------------------------------------
        # OpenCASCADE Domain to Mesh mappings
        # -----------------------------------------------------------------------------

        # -----------------------------------------------------------------------------
        # Geometry Edges to Mesh edges
        # -----------------------------------------------------------------------------

        for _d, t in edge_dimtags:
            _edge_tags = _edge_entity_map[t]
            if not _edge_tags:
                self.etag_to_edge[t] = []
                continue
            self.etag_to_edge[t] = [
                int(edge_t2i[tag])
                for tag in _edge_tags[0]
                if tag in edge_t2i
            ]
            self.geonodes.extend([int(i) for i in _edge_entity_map_2[t][0]])

        # Geo nodes are all unique node ides that are characteirstic of the input geometry.
        self.geonodes = sorted(list(set(self.geonodes)))

        # -----------------------------------------------------------------------------
        # Geometry Faces to Triangles/Nodes and Edges
        # -----------------------------------------------------------------------------
        logger.trace("Constructing geometry to mesh mappings.")

        face_node_ids = {t: n_t2i_lookup(_face_entity_map[t][0]) for _d, t in face_dimtags}
        face_tri_ids = _emr_mesh.find_columns(
            _sorted_tris,
            np.concatenate([np.zeros(0, dtype=np.int64), *face_node_ids.values()]).reshape(-1, 3).T,
        )
        face_offset = 0
        for _d, t in face_dimtags:
            node_ids = face_node_ids[t]
            tri_ids = face_tri_ids[face_offset:face_offset + node_ids.shape[0] // 3]
            face_offset += node_ids.shape[0] // 3
            missing = np.flatnonzero(tri_ids == _MISSING_ID)
            if missing.size > 0:
                # Raises the MeshException with the standard diagnostic report
                self.get_tri(*node_ids.reshape(-1, 3)[missing[0], :])
            self.ftag_to_tri[t] = tri_ids.tolist()
            self.ftag_to_edge[t] = sorted(
                list(np.unique(self.tri_to_edge[:, self.ftag_to_tri[t]].flatten()))
            )
            self.ftag_to_normal[t] = gmsh.model.get_normal(t, np.array([0, 0]))

        # -----------------------------------------------------------------------------
        # Geometry Volume to Tetrahedra mapping
        # -----------------------------------------------------------------------------

        vol_node_ids = {t: n_t2i_lookup(_vol_entity_map[t][0]).reshape(-1, 4) for _d, t in vol_dimtags}
        vol_tet_ids = _emr_mesh.find_columns(
            _sorted_tets,
            np.concatenate([np.zeros((0, 4), dtype=np.int64), *vol_node_ids.values()]).T,
        )
        vol_offset = 0
        for _d, t in vol_dimtags:
            tet_ids = vol_tet_ids[vol_offset:vol_offset + vol_node_ids[t].shape[0]]
            vol_offset += vol_node_ids[t].shape[0]
            missing = np.flatnonzero(tet_ids == _MISSING_ID)
            if missing.size > 0:
                raise KeyError(tuple(np.sort(vol_node_ids[t][missing[0], :]).tolist()))
            self.vtag_to_tet[t] = tet_ids.tolist()
        self.defined = True

        # -----------------------------------------------------------------------------
        # Final GMSH CACHE
        # -----------------------------------------------------------------------------

        # Very short, takes a millisecond

        for dim in (0, 1, 2, 3):
            dts = entity_set[dim]
            for dt in dts:
                self.dimtag_to_edges[dt] = self._domain_edge(dt)
                self.dimtag_to_nodes[dt] = np.array(
                    [
                        n_t2i[gmsh.model.mesh.get_nodes(*dt)[0][0]]
                        for dt in gmsh.model.get_boundary([dt], True, False, True)
                    ]
                )
                if dim == 2:
                    (x0,y0,z0) = self.dimtag_to_center[dt]
                    xyz, _ = gmsh.model.get_closest_point(*dt, (x0/scale, y0/scale, z0/scale))
                    self.ftag_to_point[dt[1]] = np.array(xyz)*scale

        logger.info("Finalized mesh data generation!")

    ## Higher order functions

    def _pre_derive_node_map(
        self, bc: Periodic, n_t2i: dict[int, int]
    ) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
        """Computes an old to new node index mapping that preserves global sorting

        Since basis function field direction is based on the order of indices in tetrahedron
        for periodic boundaries it is important that all triangles and edges in each source
        face are in the same order as the target face. This method computes the mapping for the
        secondary face nodes

        Args:
            bc (Periodic): The Periodic boundary condition
            n_t2i (dict[int, int]): GMSH node tag to node index

        Returns:
            tuple[dict[int, int], np.ndarray, np.ndarray]: The node index mapping and the node index arrays
        """

        from .mth.pairing import pair_coordinates

        node_ids_1 = []
        node_ids_2 = []

        face_dimtags = gmsh.model.get_entities(2)

        for d, t in face_dimtags:
            domain_tag, f_tags, node_tags = gmsh.model.mesh.get_elements(2, t)
            node_tags = [n_t2i[int(t)] for t in node_tags[0]]
            if t in bc.face1.tags:
                node_ids_1.extend(node_tags)
            if t in bc.face2.tags:
                node_ids_2.extend(node_tags)

        node_ids_1 = sorted(list(set(node_ids_1)))
        node_ids_2 = sorted(list(set(node_ids_2)))

        all_node_ids = np.unique(np.array(node_ids_1 + node_ids_2))
        dsmin = shortest_distance(self.nodes[:, all_node_ids])

        node_ids_1_arry = np.array(node_ids_1)
        node_ids_2_arry = np.array(node_ids_2)
        dv = np.array(bc.dv)

        nodemap = pair_coordinates(
            self.nodes, node_ids_1_arry, node_ids_2_arry, dv, dsmin / 4
        )
        node_ids_2_unsorted = [nodemap[i] for i in sorted(node_ids_1)]
        node_ids_2_sorted = sorted(node_ids_2_unsorted)
        conv_map = {i1: i2 for i1, i2 in zip(node_ids_2_unsorted, node_ids_2_sorted)}

        return conv_map, np.array(node_ids_2_unsorted), np.array(node_ids_2_sorted)

    def plot_gmsh(self) -> None:
        gmsh.fltk.run()

    def find_edge_groups(self, edge_ids: np.ndarray) -> list[tuple[int, ...]]:
        """
        Find the groups of edges in the mesh.

        Split an edge list into sets (islands) whose vertices are mutually connected.

        Parameters
        ----------
        edges : np.ndarray, shape (2, N)
            edges[0, i] and edges[1, i] are the two vertex indices of edge *i*.
            The array may contain any (hashable) integer vertex labels, in any order.

        Returns
        -------
        List[Tuple[int, ...]]
            A list whose *k*‑th element is a `tuple` with the (zero‑based) **edge IDs**
            that belong to the *k*‑th connected component.  Ordering is:
            • components appear in the order in which their first edge is met,
            • edge IDs inside each tuple are sorted increasingly.

        Notes
        -----
        * Only the connectivity of the supplied edges is considered.
        In particular, vertices that never occur in `edges` do **not** create extra
        components.
        """
        edges = self.edges[:, edge_ids]
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError("`edges` must have shape (2, N)")

        # n_edges: int = edges.shape[1]

        # --- build “vertex ⇒ incident edge IDs” map ------------------------------
        vert2edges = defaultdict(list)
        for eid in edge_ids:
            v1, v2 = self.edges[0, eid], self.edges[1, eid]
            vert2edges[v1].append(eid)
            vert2edges[v2].append(eid)

        groups = []

        ungrouped = set(edge_ids)

        group = [edge_ids[0]]
        ungrouped.remove(edge_ids[0])

        while True:
            new_edges = set()
            for edge in group:
                v1, v2 = self.edges[0, edge], self.edges[1, edge]
                new_edges.update(set(vert2edges[v1]))
                new_edges.update(set(vert2edges[v2]))

            new_edges = new_edges.intersection(ungrouped)
            if len(new_edges) == 0:
                groups.append(tuple(sorted(group)))
                if len(ungrouped) == 0:
                    break
                group = [ungrouped.pop()]
            else:
                group += list(new_edges)
                ungrouped.difference_update(new_edges)

        groups = sorted(groups, key=lambda x: sum(self.edge_lengths[np.array(x)]))
        return groups

    def outward_normals(
        self,
        tri_ids: list[int],
        alignment_origin: tuple[float, float, float] | None = None,
        consistent: bool = False,
    ) -> np.ndarray:
        """Computes strictly outward facing normals for given triangle indices.

        Outwards is defined as pointing away from the simulation domain.
        This assumes that the tri_ids are on the boundary of the simualtion domain.
        It checks the centroid of the connected tetrahedron and then points the normal
        away from that centroid.

        Args:
            tri_ids (list[int]): _description_
            alignment_origin (tuple[float, float, float], optional): A normal alignment origin in case inside vs. outside is not apparant.
            consistent (bool, optional): Orient the normals consistently over the connected surface instead of per
                triangle, see `_orient_surface`. Needed for surfaces inside the mesh such as a PML interface,
                where a triangle has a tetrahedron on both sides. Defaults to False.

        Returns:
            np.ndarray: _description_
        """
        v1s = self.nodes[:, self.tris[0, tri_ids]]
        v2s = self.nodes[:, self.tris[1, tri_ids]]
        v3s = self.nodes[:, self.tris[2, tri_ids]]
        e1 = v2s - v1s
        e2 = v3s - v1s
        nx = e1[1, :] * e2[2, :] - e1[2, :] * e2[1, :]
        ny = e1[2, :] * e2[0, :] - e1[0, :] * e2[2, :]
        nz = e1[0, :] * e2[1, :] - e1[1, :] * e2[0, :]
        nn = (nx**2 + ny**2 + nz**2) ** 0.5
        nx = nx / nn
        ny = ny / nn
        nz = nz / nn
        normals = np.array([nx, ny, nz])
        tet_ids = np.max(self.tri_to_tet[:, tri_ids], axis=0)
        tet_centers = self.centers[:, tet_ids]
        tri_centers = self.tri_centers[:, tri_ids]
        align = tri_centers - tet_centers
        signflip = np.sign(np.sum(align * normals, axis=0))
        normals = signflip * normals

        if consistent:
            normals = self._orient_surface(np.asarray(tri_ids), normals)

        if alignment_origin is not None:
            rad_vec = tri_centers.copy()
            rad_vec[0, :] -= alignment_origin[0]
            rad_vec[1, :] -= alignment_origin[1]
            rad_vec[2, :] -= alignment_origin[2]
            signflip = np.sign(np.sum(normals * rad_vec, axis=0))
            normals = normals * signflip
        return normals

    # [Written by Claude]
    def _orient_surface(self, tri_ids: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Flips normals so they are consistent over each connected part of the surface and point outward.

        The per triangle rule of `outward_normals` points away from the adjacent tetrahedron, which is only defined
        on the domain boundary. A triangle inside the mesh (e.g. an air/PML interface) has a tetrahedron on both
        sides and gets an arbitrary side. Here neighbouring triangles (sharing an edge with no third triangle) are
        made to agree, then each connected part gets one sign: that of the majority of its domain boundary
        triangles if it has any, otherwise the sign that gives a positive enclosed volume (outward on a closed surface).

        Args:
            tri_ids (np.ndarray): The triangle indices (N,)
            normals (np.ndarray): The unit normals (3, N) of those triangles

        Returns:
            np.ndarray: The oriented normals (3, N)
        """
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components, breadth_first_order

        N = tri_ids.size
        if N < 2:
            return normals
        tris = self.tris[:, tri_ids]
        p0, p1, p2 = (self.nodes[:, tris[i]] for i in range(3))
        cross = np.cross((p1 - p0).T, (p2 - p0).T).T
        # +1 where the normal follows the node order of the triangle
        follows = np.sign(np.sum(cross * normals, axis=0))
        follows[follows == 0] = 1

        # Directed edges a->b of every triangle, keyed by the sorted node pair
        a = tris.ravel()
        b = tris[[1, 2, 0], :].ravel()
        owner = np.tile(np.arange(N), 3)
        direction = np.where(a < b, 1, -1)
        key = np.minimum(a, b).astype(np.int64) * (self.nodes.shape[1] + 1) + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        key, owner, direction = key[order], owner[order], direction[order]
        _, start, count = np.unique(key, return_index=True, return_counts=True)
        pair = start[count == 2]  # manifold edges only
        t1, t2 = owner[pair], owner[pair + 1]
        # Consistent when the two triangles walk the shared edge in opposite directions: then the relative
        # orientation of the vertex-order normals is -d1*d2
        rel = -direction[pair] * direction[pair + 1]

        graph = coo_matrix((rel + 2, (t1, t2)), shape=(N, N)).tocsr()
        graph = (graph + coo_matrix((rel + 2, (t2, t1)), shape=(N, N)).tocsr()).tocsr()
        ncomp, labels = connected_components(graph, directed=False)

        # orient[i] = +1 keeps the vertex-order normal of triangle i, -1 flips it
        orient = np.zeros(N, dtype=int)
        for comp in range(ncomp):
            root = np.flatnonzero(labels == comp)[0]
            visit, pred = breadth_first_order(graph, root, directed=False, return_predecessors=True)
            orient[root] = follows[root]
            for i in visit[1:]:
                orient[i] = orient[pred[i]] * (int(graph[pred[i], i]) - 2)

        unit = cross / np.linalg.norm(cross, axis=0)
        oriented = unit * orient

        on_boundary = (self.tri_to_tet[1, tri_ids] == _MISSING_ID) | (self.tri_to_tet[0, tri_ids] == _MISSING_ID)
        areas = 0.5 * np.linalg.norm(cross, axis=0)
        centers = self.tri_centers[:, tri_ids]
        for comp in range(ncomp):
            sel = labels == comp
            ref = sel & on_boundary
            if ref.any():
                agree = np.sum(np.sum(oriented[:, ref] * normals[:, ref], axis=0) * areas[ref])
                sign = 1 if agree >= 0 else -1
            else:
                c0 = centers[:, sel].mean(axis=1, keepdims=True)
                volume = np.sum(np.sum((centers[:, sel] - c0) * oriented[:, sel], axis=0) * areas[sel])
                sign = 1 if volume >= 0 else -1
            oriented[:, sel] *= sign
        return oriented

    def boundary_surface(
        self,
        face_tags: Union[int, list[int]],
        inward_normal: bool = True,
        origin: tuple[float, float, float] | None = None,
        consistent: bool = False,
    ) -> SurfaceMesh:
        """Returns a SurfaceMesh class that is a 2D mesh isolated from the 3D mesh

        The mesh will be based on the given set of face tags.

        In order to properly allign the normal vectors, an alignment origin can be provided.
        If not provided, the center point of all boundaries will be used.

        Args:
            face_tags (Union[int, list[int]]): The list of face tags to use
            origin (tuple[float, float, float], optional): The normal vecor alignment origin. Defaults to None.
            consistent (bool, optional): Orient the normals consistently over the surface, see `outward_normals`.
                Defaults to False.

        Returns:
            SurfaceMesh: The resultant surface mesh
        """
        tri_ids = self.get_triangles(face_tags)

        normals = self.outward_normals(tri_ids, alignment_origin=origin, consistent=consistent)
        if inward_normal:
            normals = -normals

        smesh = SurfaceMesh(self, tri_ids, normals)

        return smesh

    def get_normal(self, itri: int) -> np.ndarray:
        """Returns a triangle normal which with an
        arbitrarily assigned normal direction.
        (Deterministic but not consistent with faces)

        Args:
            itri (int): The triangle index

        Returns:
            np.ndarray: _description_
        """
        i1, i2, i3 = self.tris[:, itri]
        p0, p1, p2 = (
            self.nodes[:, i1],
            self.nodes[:, i2],
            self.nodes[:, i3],
        )

        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        return normal / norm

    def inward_normal(self, face_tags: list[int], exclude_tets: np.ndarray | None = None) -> np.ndarray:
        """Compute the inward pointing normal vector of a (planar) face and return it.

        Args:
            face_tags (list[int]): The face tags.
            exclude_tets (np.ndarray | None, optional): Boolean mask (n_tets,) of tetrahedra that do not count as
                the inside, e.g. void domains. The normal then points into the other adjacent tetrahedron. Defaults to None.
        """
        tri_ids = self.get_triangles(face_tags)

        tri_ids = np.array(sorted(list(set(tri_ids))))

        tri1 = tri_ids[0]
        tri_center = self.tri_centers[:, tri1]
        itet = self.tri_to_tet[0, tri1]
        if exclude_tets is not None and exclude_tets[itet] and self.tri_to_tet[1, tri1] != _MISSING_ID:
            itet = self.tri_to_tet[1, tri1]
        tet_center = self.centers[:, itet]

        inside = tet_center - tri_center
        port_normal = self.get_normal(tri1)

        # Align normal
        if sum(inside * port_normal) < 0:
            port_normal = -port_normal

        return port_normal


class SurfaceMesh(Mesh, Saveable):
    """The surface mesh class is used to assemble the Modal port matrix.


    Args:
        Mesh (_type_): _description_
    """

    def __init__(
        self,
        original: Mesh3D,
        tri_ids: np.ndarray,
        normals: tuple[float, float, float],
    ):

        ## Compute derived mesh properties
        tris = original.tris[:, tri_ids]
        unique_nodes = np.sort(np.unique(tris.flatten()))
        new_ids = np.arange(unique_nodes.shape[0])
        old_to_new_node_id_map = {a: b for a, b in zip(unique_nodes, new_ids)}
        new_tris = np.array(
            [
                [old_to_new_node_id_map[tris[i, j]] for i in range(3)]
                for j in range(tris.shape[1])
            ]
        ).T

        ### Store information
        self._tri_ids = tri_ids
        self.normals = normals

        self.original_tris: np.ndarray = original.tris

        self.old_new_node_map: dict = old_to_new_node_id_map
        self.original: Mesh3D = original
        self.nodes: np.ndarray = original.nodes[:, unique_nodes]
        self.tris: np.ndarray = new_tris

        ## initialize derived
        self.edge_centers: np.ndarray = np.array([])
        self.edge_tris: np.ndarray = np.array([])
        self.n_nodes = self.nodes.shape[1]
        self.n_tris = self.tris.shape[1]
        self.n_edges: float = -1
        self.areas: np.ndarray = np.array([])
        self.centroids: np.ndarray = np.array([])
        self.tri_to_edge: np.ndarray = np.array([])
        self.edge_to_tri: dict | defaultdict = dict()
        # Area vectors (3, 3, n_tris) of curved triangles at the midpoints of their edges, see curve()
        self.edge_normals: np.ndarray | None = None
        self.displacements: np.ndarray | None = None
        # Generate derived
        self.update()

    def copy(self) -> SurfaceMesh:
        new = SurfaceMesh(self.original, self._tri_ids.copy(), self.normals.copy())
        if self.edge_normals is not None:
            new.edge_centers = self.edge_centers.copy()
            new.edge_normals = self.edge_normals.copy()
            new.displacements = self.displacements
        return new

    # [Written by Claude]
    def geometry(self) -> tuple[np.ndarray, np.ndarray]:
        """The nodes and triangles for integrals over the surface, with 6 node triangles if it is curved."""
        return quadratic_triangles(self.nodes, self.tris, self.displacements)

    # [Written by Claude]
    def curve(self, geometry: CurvedGeometry) -> None:
        """Moves the edge centers, the integration points of the surface, to the curved geometry and computes the
        area vectors there. The nodes, triangles and facet normals remain those of the straight mesh.

        Args:
            geometry (CurvedGeometry): The curved elements
        """
        d = geometry.tri_displacements(self._tri_ids)
        if d is None:
            return
        self.displacements = d
        original_edges = np.zeros(self.n_edges, dtype=np.int64)
        original_edges[self.tri_to_edge] = self.original.tri_to_edge[:, self._tri_ids]
        self.edge_centers = self.edge_centers + geometry.displaced_centers(original_edges)

        p = self.original.nodes[:, self.original.tris[:, self._tri_ids]]  # (3, 3, n)
        i, j = np.array([0, 1, 0]), np.array([1, 2, 2])  # the vertices of the local edges
        gradient = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        self.edge_normals = np.zeros((3, 3, self.n_tris))
        for k in range(3):
            lam = np.zeros(3)
            lam[[i[k], j[k]]] = 0.5
            grad_phi = 4 * (lam[i][:, None] * gradient[j] + lam[j][:, None] * gradient[i])
            tangents = np.einsum("vs,xvn->sxn", gradient, p) + np.einsum("es,nex->sxn", grad_phi, d)
            self.edge_normals[:, k, :] = np.cross(tangents[0], tangents[1], axis=0) / 6
        self.edge_normals *= np.sign(np.sum(self.edge_normals * self.normals[:, None, :], axis=0))[None]

    def flip(self, ax: str) -> SurfaceMesh:
        if ax.lower() == "x":
            self.flipX()
        if ax.lower() == "y":
            self.flipY()
        if ax.lower() == "z":
            self.flipZ()
        return self
        # self.tris[(0,1),:] = self.tris[(1,0),:]

    def flipX(self) -> SurfaceMesh:
        self.nodes[0, :] = -self.nodes[0, :]
        self.normals[0, :] = -self.normals[0, :]
        self.edge_centers[0, :] = -self.edge_centers[0, :]
        self.centroids[0, :] = -self.centroids[0, :]
        if self.edge_normals is not None:
            self.edge_normals[0] = -self.edge_normals[0]
        return self

    def flipY(self) -> SurfaceMesh:
        self.nodes[1, :] = -self.nodes[1, :]
        self.normals[1, :] = -self.normals[1, :]
        self.edge_centers[1, :] = -self.edge_centers[1, :]
        self.centroids[1, :] = -self.centroids[1, :]
        if self.edge_normals is not None:
            self.edge_normals[1] = -self.edge_normals[1]
        return self

    def flipZ(self) -> SurfaceMesh:
        self.nodes[2, :] = -self.nodes[2, :]
        self.normals[2, :] = -self.normals[2, :]
        self.edge_centers[2, :] = -self.edge_centers[2, :]
        self.centroids[2, :] = -self.centroids[2, :]
        if self.edge_normals is not None:
            self.edge_normals[2] = -self.edge_normals[2]
        return self

    def from_source_tri(self, triid: int) -> int | None:
        """Returns a triangle index from the old mesh to the new mesh."""
        i1in = self.original.tris[0, triid]
        i2in = self.original.tris[1, triid]
        i3in = self.original.tris[2, triid]
        i1 = self.old_new_node_map.get(i1in, None)
        i2 = self.old_new_node_map.get(i2in, None)
        i3 = self.old_new_node_map.get(i3in, None)
        if i1 is None or i2 is None or i3 is None:
            return None
        return self.get_tri(i1, i2, i3)

    def from_source_edge(self, edgeid: int) -> int | None:
        """Returns an edge index form the old mesh to the new mesh."""
        i1 = self.old_new_node_map.get(self.original.edges[0, edgeid], None)
        i2 = self.old_new_node_map.get(self.original.edges[1, edgeid], None)
        if i1 is None or i2 is None:
            return None
        return self.get_edge(i1, i2)

    def get_edge(self, i1: int, i2: int) -> int:
        """Return the edge index given the two node indices"""
        if i1 == i2:
            raise ValueError("Edge cannot be formed by the same node.")
        search = (min(int(i1), int(i2)), max(int(i1), int(i2)))
        result = self.inv_edges.get(search, None)
        if result is None:
            raise ValueError(f"There is no edge with indices {i1}, {i2}")
        return result

    def get_edge_sign(self, i1: int, i2: int) -> int:
        """Return the edge index given the two node indices"""
        if i1 == i2:
            raise ValueError("Edge cannot be formed by the same node.")
        if i1 > i2:
            return -1
        return 1

    def get_tri(self, i1, i2, i3) -> int:
        """Return the triangle index given the three node indices"""
        result = self.inv_tris.get(tuple(sorted((int(i1), int(i2), int(i3)))), None)
        if result is None:
            raise ValueError(f"There is no triangle with indices {i1}, {i2}, {i3}")
        return result

    def update(self) -> None:
        ## First Edges

        edges = set()
        for i in range(self.n_tris):
            i1, i2, i3 = self.tris[:, i]
            edges.add((i1, i2))
            edges.add((i2, i3))
            edges.add((i1, i3))

        edgelist = list(edges)

        self.edges = np.array(edgelist).T
        self.n_edges = self.edges.shape[1]
        self.edge_centers = (
            self.nodes[:, self.edges[0, :]] + self.nodes[:, self.edges[1, :]]
        ) / 2

        ## Mapping from edge pairs to edge index

        def _hash(ints):
            return tuple(sorted([int(x) for x in ints]))

        self.inv_edges = {
            (int(self.edges[0, i]), int(self.edges[1, i])): i
            for i in range(self.edges.shape[1])
        }
        self.inv_tris = {
            _hash((self.tris[0, i], self.tris[1, i], self.tris[2, i])): i
            for i in range(self.tris.shape[1])
        }
        ##
        # TRIANGLE AREAS
        n1 = self.nodes[:, self.tris[0, :]]
        n2 = self.nodes[:, self.tris[1, :]]
        n3 = self.nodes[:, self.tris[2, :]]

        e1 = n2 - n1
        e2 = n3 - n1
        av1 = e1[1, :] * e2[2, :] - e1[2, :] * e2[1, :]
        av2 = e1[2, :] * e2[0, :] - e1[0, :] * e2[2, :]
        av3 = e1[0, :] * e2[1, :] - e1[1, :] * e2[0, :]
        self.areas = np.sqrt(av1**2 + av2**2 + av3**2) / 2

        self.centroids = 1 / 3 * (n1 + n2 + n3)
        self.tri_to_edge = np.ndarray((3, self.tris.shape[1]), dtype=int)
        self.edge_to_tri = defaultdict(list)

        for itri in range(self.tris.shape[1]):
            i1, i2, i3 = self.tris[:, itri]
            ie1 = self.get_edge(i1, i2)
            ie2 = self.get_edge(i2, i3)
            ie3 = self.get_edge(i1, i3)
            self.tri_to_edge[:, itri] = [ie1, ie2, ie3]

    @property
    def exyz(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.edge_centers[0, :], self.edge_centers[1, :], self.edge_centers[2, :]
