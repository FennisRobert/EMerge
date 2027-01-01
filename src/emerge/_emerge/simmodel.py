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

# Last Cleanup: 2025-01-01
from __future__ import annotations

import sys
from ._global import _GlobalHandler
from .geometry import GeoObject
from .geo.modeler import Modeler
from .physics.microwave.microwave_3d import Microwave3D
from .physics.heatconduction.heatconduction_3d import HeatConduction3D
from .physics.magnetostatic.magnetostatic_3d import Magnetostatic3D  # [Written by Claude]
from .mesh3d import Mesh3D
from .curvature import gmsh_midpoints, project_midpoints
from .mesher import Mesher, MeshError
from .dataset import SimulationDataset
from .plot.pyvista import PVDisplay
from .periodic import PeriodicCell
from .cacherun import get_build_section, get_run_section
from .settings import DEFAULT_SETTINGS, Settings
from .solvers import Solver, EigSolver, unavailable_message, reject_emsolver
from .simstate import SimState
from .selection import Selector, Selection, FaceSelection, DomainSelection
from .optim import Optimizer
from typing import Literal, Generator, Any, Callable, TypeVar
from loguru import logger
import numpy as np
import gmsh  # type: ignore
import os
import inspect
import time
from pathlib import Path
import joblib
from pickle import PicklingError
from atexit import register, _clear
import signal
from .. import __version__
from .file import save_object, load_object

############################################################
#                   EXCEPTION DEFINITIONS                  #
############################################################

_GMSH_ERROR_TEXT = """
--------------------------
Known problems/solutions:
(1) - PLC Error:  A segment and a facet intersect at point
    This can be caused when approximating thin curved volumes. Possible solutions:
    1. Increase the curved boundary resolution:
        model.mesher.set_curved_boundary_meshing(20)
         (!) Pick a higher number than 10 like 20, 30, 40 etc.
         
    2. Decrease the mesh size of the object:
        object.max_meshsize = ...
--------------------------
"""


# [Written by Claude] The solver class passed to set_solver / get_solver is the type returned
_S = TypeVar("_S", bound=Solver | EigSolver)

class SimulationError(Exception):
    pass


class VersionError(Exception):
    pass


############################################################
#                 BASE 3D SIMULATION MODEL                 #
############################################################
def _get_caller_dir() -> Path:
    """
    Walk the call stack and return the directory of the first frame
    that is NOT inside the emerge package itself.
    """
    val = os.environ.get("EMERGE_BASE_PATH")
    if val is not None:
        return Path(val)
    emerge_src = Path(__file__).resolve().parent  # emerge's own src dir

    for frame_info in inspect.stack():
        caller = Path(frame_info.filename).resolve()
        # Skip frames inside emerge itself and stdlib/site-packages
        if (
            not str(caller).startswith(str(emerge_src))
            and caller.suffix == ".py"
            and caller.exists()
        ):
            return caller.parent

    # Fallback to cwd if nothing found
    return Path.cwd()


class Simulation:
    def __init__(
        self,
        modelname: str,
        loglevel: Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
        load_file: bool = False,
        save_file: bool = False,
        write_log: bool = False,
        path_suffix: str = ".EMResults",
        store_system: Literal["msgpack", "joblib"] = "msgpack",
        reset_settings: bool = False,
    ):
        """Generate a Simulation class object.

        As a minimum a file name should be provided. Additionally you may provide it with any
        class that inherits from BaseDisplay. This will then be used for geometry displaying.

        Args:
            modelname (str): The name of the simulation model. This will be used for filenames and path names when saving data.
            loglevel (Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"], optional): The loglevel to use for loguru. Defaults to 'INFO'.
            load_file (bool, optional): If the simulation model should be loaded from a file. Defaults to False.
            save_file (bool, optional): if the simulation file should be stored to a file. Defaults to False.
            write_log (bool, optional): If a file should be created that contains the entire log of the simulation. Defaults to False.
            path_suffix (str, optional): The suffix that will be added to the results directory. Defaults to ".EMResults".
            store_system: ("msgpack","joblib", optional): The serialization module to use. Uses Joblib by default for legacy reasons. Msgpack is safe.
            reset_settings (bool, optional): Reset the settings to their defaults. The settings are shared by every
                Simulation in the process, so changes made for an earlier Simulation otherwise carry over. Defaults to False.
        """

        base_path = _get_caller_dir()

        self.base_path: Path = base_path
        self.modelname: str = modelname
        self.modelpath: Path = base_path / (modelname.lower() + path_suffix)
        self.mesher: Mesher = Mesher()
        self.modeler: Modeler = Modeler()

        self.state: SimState = SimState(self.modelname, self.modelpath)
        self.select: Selector = Selector()
        self.settings: Settings = DEFAULT_SETTINGS
        if reset_settings:
            self.settings.reset_defaults()
        self.opt: Optimizer = Optimizer()
        self.opt.callback = self._optim_callback
        self.settings._save_method = store_system

        ## Display
        self.display: PVDisplay = PVDisplay(self.state)

        ## STATES
        self.__active: bool = False
        self._cell: PeriodicCell | None = None
        self.save_file: bool = save_file
        self.load_file: bool = load_file
        self._cache_run: bool = False
        self._file_lines: str = ""
        self._saved: bool = False

        ## Physics
        self.mw: Microwave3D = Microwave3D(self.state, self.mesher, self.settings)
        self.hc: HeatConduction3D = HeatConduction3D(
            self.state, self.mesher, self.settings
        )
        # Both physics share one solve routine, so set_solver() applies to both
        self.hc.solveroutine = self.mw.solveroutine
        # [Written by Claude] Magnetostatics (vector potential), shares the solve routine as well
        self.ms: Magnetostatic3D = Magnetostatic3D(self.state, self.mesher, self.settings)
        self.ms.solveroutine = self.mw.solveroutine
        self._geo_scale_factor: float = 1.0

        self._mw_active: bool = True
        self._hc_active: bool = False
        self._ms_active: bool = False  # [Written by Claude]

        self._initialize_simulation()

        self.set_loglevel(loglevel)

        if write_log:
            self.set_write_log()

        _GlobalHandler.active().logcontroller._flush_log_buffer()
        _GlobalHandler.active().logcontroller._sys_info()

        self.__post_init__()

    ############################################################
    #                       PRIVATE FUNCTIONS                  #
    ############################################################

    def _reset_mesh(self, reset_gmsh: bool = True) -> None:
        if reset_gmsh:
            gmsh.model.mesh.clear()
        self.mw.reset(_reset_bc=False)
        self.ms.reset()  # [Written by Claude]
        self.state.reset_mesh()

    def _reset_geometry(self) -> None:
        gmsh.clear()
        gmsh.model.mesh.clear()
        self.state.reset_geostate()
        self.mw.reset(_reset_bc=False)
        self.ms.reset()  # [Written by Claude]
        self.state.reset_mesh()

    def _reset_physics(self) -> None:
        self.mw.reset()

    def _reset_data(self) -> None:
        self.state.data.reset()

    @property
    def data(self) -> SimulationDataset:
        """The simulation dataset of the active state."""
        return self.state.data

    @property
    def mesh(self) -> Mesh3D:
        """The mesh of the active state."""
        return self.state.mesh

    def __del__(self):
        self.clean()

    def __post_init__(self):
        pass

    def __setitem__(self, name: str, value: Any) -> None:
        """Store data in the current data container"""
        self.data.sim[name] = value

    def __getitem__(self, name: str) -> Any:
        """Get the data from the current data container"""
        return self.data.sim[name]

    def __enter__(self) -> Simulation:
        """This method is depricated with the new atexit system. It still exists for backwards compatibility.

        Returns:
            Simulation: the Simulation object
        """
        return self

    def __exit__(self, type, value, tb):
        """This method no longer does something. It only serves as backwards compatibility."""
        self._exit_gmsh()
        self.clean()
        return False

    def _install_signal_handlers(self):
        # on SIGINT (Ctrl-C) or SIGTERM, call our exit routine
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self._handle_signal)

    def _handle_signal(self, signum, frame):
        """
        Signal handler: do our cleanup, then re-raise
        the default handler so that exit code / traceback
        is as expected.
        """
        try:
            # run your atexit-style cleanup
            self._exit_gmsh()
        except Exception:
            # log but don’t block shutdown
            logger.exception("Error during signal cleanup")
        finally:
            # restore default handler and re‐send the signal
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)

    def _autosave(self):
        """Called by atexit as an emergency matter."""
        if not self.settings.auto_save:
            return

        if not self.settings.save_after_sim:
            if not self.mw._completed:
                return

        self._exit_gmsh()

    def _initialize_simulation(self):
        """Initializes the Simulation data and GMSH API with proper shutdown routines."""
        self.state.init()

        # If GMSH is not yet initialized (Two simulation in a file)
        if gmsh.isInitialized() == 0:
            logger.debug("Initializing GMSH")

            gmsh.initialize(readConfigFiles=False)
            # Set an exit handler for Ctrl+C cases
            self._install_signal_handlers()

            # Restier the Exit GMSH function on proper program abortion
            _clear()
            register(self._autosave)
            register(self._print_summary)
        else:
            gmsh.finalize()
            gmsh.initialize(readConfigFiles=False)

        # Create a new GMSH model or load it
        if not self.load_file:
            gmsh.model.add(self.modelname)
        else:
            self.load()

        # Set the Simulation state to active
        self.__active = True
        return self

    def _print_summary(self):
        if _GlobalHandler.active().debugcollector.any_warnings:
            logger.warning("EMerge simulation warnings:")
        for i, report in _GlobalHandler.active().debugcollector.all_reports():
            logger.warning(f"{i}: {report}")

    def _exit_gmsh(self):
        # If the simulation object state is still active (GMSH is running)
        if not self.__active:
            return

        logger.debug("Exiting program")

        self._print_summary()

        # Save the file first
        if self.save_file:
            self.save(_force_save=False)

        # Finalize GMSH
        if gmsh.isInitialized():
            gmsh.clear()
            gmsh.finalize()

        logger.debug("GMSH Shut down successful")
        # set the state to active
        self.__active = False

    def _optim_callback(self):
        self.mw.cache_matrices = False
        if self.opt.clear_mesh and self.opt.N > 0:
            logger.info("Cleaning up mesh.")
            self.reset(mesh=True, geometry=True, physics=True)
        self.state.set_parameters(self.opt.params)
        if not self.opt.clear_mesh:
            self.state.store_geometry_data()

    def _commit_quick_geometries(self) -> None:
        """Used to temporarily submit geometries"""
        logger.trace("Committing temporary geometry.")
        self.state.store_geometry_data()
        logger.trace(f"Parsed geometries = {self.state.current_geo_state}")
        self._submit_objects(self.state.current_geo_state)
        self._add_facetags_to_display()

    def _add_facetags_to_display(self) -> None:
        """ Adds facetags to the current display."""
        from collections import defaultdict
        tag_container = defaultdict(list)
        for obj in self.state.all3d:
            for face in obj.all_faces():
                for tag in face.tags:
                    tag_container[tag].append(f'{obj.name}<{face.name}>')

        self.display._facetags = {key: ', '.join(names) for key,names in tag_container.items()}

    def _apply_size_scaling(self) -> None:
        """Applies size scaling factor


        Returns:
            _type_: _description_

        Yields:
            _type_: _description_
        """
        if self._geo_scale_factor == 1.0:
            return
        logger.info(f'Applying global size scaling with factor: {self._geo_scale_factor}')
        # Apply scale factor
        
        s = 1/self._geo_scale_factor
        scale_down_matrix = [
            s,   0.0, 0.0, 0.0,
            0.0, s,   0.0, 0.0,
            0.0, 0.0, s,   0.0,
            0.0, 0.0, 0.0, 1.0
        ]
        # Apply to all nodes in the mesh
        gmsh.model.mesh.affineTransform(scale_down_matrix)

        for geo in self.all_geos():
            geo._apply_size_scaling(self._geo_scale_factor)

    def _remove_voids(self):
        """Subtracting voids from all objects.
        """
        from .geo.operations import subtract
        objects = self.state.all3d
        voids = [obj for obj in objects if obj._is_void]

        new_objects = []
        for base_obj in objects:
            if base_obj._is_void:
                continue

            for void in voids:
                logger.debug(f' - Subtracting {void} from {base_obj}')
                new_obj = subtract(base_obj, void, remove_tool=False)
                base_obj._become(new_obj)
        for void in voids:
            void.remove()

    def _submit_objects(
            self, objects: GeoObject | list[GeoObject] | list[list[GeoObject]]
        ) -> None:
            """Takes al ist of GeoObjects and computes the fragment.
    
            Args:
                objects (GeoObject | list[GeoObject] | list[list[GeoObject]]): The set of GeoObjects
            """
            def unpack_lists(_list: Any, collector: list | None = None) -> list[Any]:
                """Unpack a recursive list of lists"""
                if collector is None:
                    collector = []
                for item in _list:
                    if isinstance(item, list):
                        unpack_lists(item, collector)
                    else:
                        collector.append(item)

                return collector
            
            if not isinstance(objects, list):
                objects = [
                    objects,
                ]
    
            objects = unpack_lists(objects)
            embeddings: list = []
            gmsh.model.occ.synchronize()
    
            final_dimtags = unpack_lists([domain.dimtags for domain in objects])  # type: ignore
    
            dom_mapping = dict()
    
            for dom in objects:  # type: ignore
                embeddings.extend(dom._embeddings)  # type: ignore
                for dt in dom.dimtags:  # type: ignore
                    dom_mapping[dt] = dom
    
            embedding_dimtags = unpack_lists([emb.dimtags for emb in embeddings])
    
            tag_mapping: dict[int, dict] = {0: dict(), 1: dict(), 2: dict(), 3: dict()}
    
            if len(objects) > 0:  # type: ignore
                dimtags, output_mapping = gmsh.model.occ.fragment(
                    final_dimtags, embedding_dimtags
                )
                gmsh.model.occ.remove_all_duplicates()
                for domain, mapping in zip(
                    final_dimtags + embedding_dimtags, output_mapping
                ):
                    tag_mapping[domain[0]][domain[1]] = [o[1] for o in mapping]
                for dom in objects:  # type: ignore
                    dom.update_tags(tag_mapping)  # type: ignore
            else:
                dimtags = final_dimtags
    
            self.mesher.objects = objects  # type: ignore
    
            gmsh.model.occ.synchronize()

    ############################################################
    #                       PUBLIC FUNCTIONS                  #
    ############################################################

    def set_scale_factor(self, scale_factor: float) -> None:
        """Define the scaling factor at which modelling occurs relative to the actual size.
        The physical mesh will be descaled with 1/factor after meshing.

        For example, if you want to model some object 1000x larger than it really is, the scale factor becomes 1000

        This can be used when modelling tiny structures like bond wires which may trip up GMSH and OpenCASCADE

        Args:
            scale_factor (float): The modelling size divided by the physical size
        """
        self._geo_scale_factor = scale_factor
        self.mesher._scale = scale_factor
        msg = """Applying a global scaling is an experimental feature that may break EMerge features.
        If you run into issues, please contact me through robertfennis@emerge-software.com so that I can resolve any issues."""
        logger.warning(msg)
        
    def ping(self, message: str, channel: str) -> bytes:
        """Send a message to a ntfy app channel. Messages are public. Pick a channel name that only you would guess.

        Args:
            message (str): The message to send
            channel (str): The ntfy channel name

        Returns:
            bytes: The response of the ntfy server
        """
        import urllib.request
        import urllib.parse

        if channel.lower().strip() == "emerge":
            _GlobalHandler.active().debugcollector.add_report(
                "You are using the EMerge ping channel. All pings are public! Everybody can read them who is subscribed to the same channel. This is being broadcast. Please use private channels."
            )
        url = f"https://ntfy.sh/{channel}"
        data = f"{self.modelname}: {message}".encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req) as response:
            return response.read()

    def clean(self) -> None:
        """Cleans up the simulation object references by deleting all major components."""

        ## SIGN OFF SIMUALTION STATE
        if "state" in self.__dict__:
            if self.state is not None:
                self.state.sign_off()
            self.state = None

        ## Remove the State object
        if "display" in self.__dict__:
            if self.display:
                self.display.clean()
        self.mesher = None
        self.modeler = None
        self.mw = None
        self.display = None

    def reset(
        self,
        mesh: bool = False,
        geometry: bool = False,
        physics: bool = False,
        data: bool = False,
        all: bool = False,
    ):
        """Resets the simulation model states

        Args:
            mesh (bool, optional): Reset the Mesh. Defaults to False.
            geometry (bool, optional): Reset the CAD geometry. Defaults to False.
            physics (bool, optional): Reset the physics settings. Defaults to False.
            data (bool, optional): Reset the simulation data. Defaults to False.
            all (bool, optional): Reset everything. Defaults to False.

        """
        if all:
            self._reset_geometry()
            self._reset_physics()
            self._reset_data()
            return
        if mesh:
            self._reset_mesh()
        if physics:
            self._reset_physics()
        if geometry:
            self._reset_geometry()
        if data:
            self._reset_data()

    def cache_build(self) -> bool:
        """Checks if all the lines inside this if statement block are the same as those
        stored from a previous run. If so, then it returns false. Else it returns True.

        Can be used to capture an entire model simulation.

        Example:

        >>> if model.cache_build():
        >>>     box = em.geo.Box(...)
        >>>     # Other lines
        >>>     model.mw.run_sweep()
        >>> data = model.data.mw

        Returns:
            bool: If the code is not the same
        """

        self.save_file = True
        self._cache_run = True
        filestr = get_build_section()
        self._file_lines = filestr
        cachepath = self.modelpath / "pylines.txt"

        # If there is not pylines file, simulate (can't have been run).
        if not cachepath.exists():
            logger.info("No cached data detected, running file")
            return True

        with open(cachepath, "r") as file:
            lines = file.read()

        if lines == filestr:
            logger.info("Cached data detected! Loading data!")
            self.load()
            return False
        logger.info("Different cached data detected, rebuilding file.")
        return True

    def cache_run(self) -> bool:
        """Checks if all the lines before this call are the same as the lines
        stored from a previous run. If so, then it returns false. Else it returns True.

        Can be used to capture a run_sweep() call.

        Example:

        >>> if model.cache_run():
        >>>     model.mw.run_sweep()
        >>> data = model.data.mw

        Returns:
            bool: If the code is not the same
        """

        self._cache_run = True
        filestr = get_run_section()
        self._file_lines = filestr
        cachepath = self.modelpath / "pylines.txt"

        # If there is not pylines file, simulate (can't have been run).
        if not cachepath.exists():
            self.save_file = True
            logger.info("No cached data detected, running simulation!")
            return True

        with open(cachepath, "r") as file:
            lines = file.read()

        if lines == filestr:
            logger.info("Cached data detected! Loading data!")
            self.load()
            return False
        logger.info("Different cached data detected, rerunning simulation.")
        return True

    def check_version(self, target_version: str, *, log: bool = False) -> None:
        """Ensure the script targets an EMerge major.minor compatible with the current runtime.
        Only major.minor is enforced. Patch differences are ignored.

        Args:
            target_version (str): The EMerge version this script was written for (e.g. "1.4.0" or "1.4").
            log (bool, optional): If True, also emit a single WARNING with the same message as the exception.
                Defaults to False.

        Raises:
            VersionError: If the script's target major.minor differs from the running EMerge major.minor.
        """
        try:
            from packaging.version import Version as _V

            def _mm(v: str):
                pv = _V(v)
                return (pv.major, pv.minor)

            script_mm = _mm(target_version)
            runtime_mm = _mm(__version__)
            newer = script_mm > runtime_mm
            older = script_mm < runtime_mm
        except Exception:

            def _parse_mm(v: str):
                parts = v.split(".")
                try:
                    major = int(parts[0])
                    minor = int(parts[1]) if len(parts) > 1 else 0
                    return (major, minor)
                except Exception:
                    # Fallback: compare as strings to avoid crashing the check itself
                    major = parts[0] if parts else "0"
                    minor = parts[1] if len(parts) > 1 else "0"
                    return (str(major), str(minor))

            script_mm = _parse_mm(target_version)
            runtime_mm = _parse_mm(__version__)
            newer = script_mm > runtime_mm
            older = script_mm < runtime_mm

        if not newer and not older:
            return  # major.minor match

        if newer:
            msg = (
                f"Script targets EMerge {target_version} (major.minor {script_mm[0]}.{script_mm[1]}), "
                f"but runtime is {__version__} (major.minor {runtime_mm[0]}.{runtime_mm[1]}). "
                "The script may rely on features added after your installed major.minor. "
                "Recommended: upgrade EMerge (`pip install --upgrade emerge`). "
                "If you know the script is compatible, you may remove this check."
            )
        else:  # older
            msg = (
                f"Script targets EMerge {target_version} (major.minor {script_mm[0]}.{script_mm[1]}), "
                f"but runtime is {__version__} (major.minor {runtime_mm[0]}.{runtime_mm[1]}). "
                "APIs may have changed since the targeted major.minor. "
                "Recommended: update the script for the current EMerge, or run a matching older release. "
                "If you know the script is compatible, you may remove this check."
            )

        if log:
            try:
                logger.warning(msg)
            except Exception:
                pass

        raise VersionError(msg)

    def set_physics(self, microwave: bool, heatconduction: bool, magnetostatic: bool = False):
        """Define which physics modules are active

        Args:
            microwave (bool): If the microwave physics should be active
            heatconduction (bool): If the heatconduction physics should be active
            magnetostatic (bool, optional): If the magnetostatic physics (Simulation.ms) should be active.
                Defaults to False.
        """
        self._mw_active = microwave
        self._hc_active = heatconduction
        self._ms_active = magnetostatic  # [Written by Claude]

    def activate(self, _indx: int | None = None, **variables) -> Simulation:
        """Searches for the permutaions of parameter sweep variables and sets the current geometry to the provided set.

        Returns:
            Simulation: This simulation object
        """
        self.state.activate(_indx, **variables)
        return self

    def save(self, _force_save: bool = True, screenshot: bool = False) -> None:
        """Saves the current model in the provided project directory.

        Args:
            screenshot (bool, optional): Also save a screenshot of the model as model.png. Defaults to False.
        """
        # Ensure directory exists

        if not self.state.has_been_modified:
            logger.warning(
                "Simulation state has not been modified. Saving is aborted to prevent overwrite."
            )
            return
        else:
            logger.trace(
                "Modified simulation data detected, proceeding with storing data!"
            )

        if self._saved and not _force_save:
            logger.debug("File already saved. Terminating save procedure.")
            return

        if not self.modelpath.exists():
            self.modelpath.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {self.modelpath}")

        # Pack and save data
        dataset = self.state.get_dataset()
        data_path = self.modelpath / "simdata.emerge"
        screenshot_path = self.base_path / "model.png"

        if self.settings._save_method == "msgpack":
            save_object(str(data_path), dataset)
        else:
            try:
                joblib.dump(dataset, str(data_path))
            except PicklingError as e:
                _GlobalHandler.active().debugcollector.add_report(
                    'EMerge cannot save python functions. Set the save system to msgpack instead using em.Simulation(..., store_system="msgpack")'
                )
                raise e

        if screenshot:
            self.view(screenshot=screenshot_path, off_screen=True)

        if self._cache_run:
            cachepath = self.modelpath / "pylines.txt"
            with open(str(cachepath), "w") as f_out:
                f_out.write(self._file_lines)

        logger.info(f"Saved simulation data to: {data_path}")
        self._saved = True

    def load(self) -> None:
        """Loads the model from the project directory."""
        mesh_path = self.modelpath / "mesh.msh"
        data_path = self.modelpath / "simdata.emerge"

        if not data_path.exists():
            raise FileNotFoundError(f"Cannot find file {data_path}.")

        logger.info(f"Loaded mesh from: {mesh_path}")
        if self.settings._save_method == "msgpack":
            datapack = load_object(str(data_path))
        else:
            datapack = joblib.load(str(data_path))

        self.state.load_dataset(datapack)
        self.state.activate(0)

        logger.info(f"Loaded simulation data from: {data_path}")

    def set_loglevel(
        self, loglevel: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    ) -> None:
        """Set the loglevel for loguru.

        Args:
            loglevel (Literal["DEBUG", "INFO", "WARNING", "ERROR"]): The loglevel
        """
        logger.trace(f"Setting loglevel to {loglevel}")
        _GlobalHandler.active().logcontroller.set_std_loglevel(loglevel)
        if loglevel not in ("TRACE"):
            gmsh.option.setNumber("General.Terminal", 0)

    def set_write_log(self) -> None:
        """Adds a file output for the logger."""
        logger.trace(f"Writing log to path = {self.modelpath}")
        _GlobalHandler.active().logcontroller.set_write_file(self.modelpath)

    def view(
        self,
        selections: list[Selection] | None = None,
        use_gmsh: bool = False,
        plot_mesh: bool = False,
        volume_mesh: bool = True,
        opacity: float | None = None,
        labels: bool = False,
        bc: bool = False,
        bw: bool = False,
        face_labels: bool = False,
        screenshot: str | None = None,
        assigned_materials: bool = False,
        off_screen: bool = False,
    ) -> None:
        """View the current geometry in either the BaseDisplay object (PVDisplay only) or
        the GMSH viewer.

        Args:
            selections (list[Selection] | None, optional): Optional selections to highlight. Defaults to None.
            use_gmsh (bool, optional): If GMSH's GUI should be used. Defaults to False.
            plot_mesh (bool, optional): If the mesh should be plot instead of the object. Defaults to False.
            volume_mesh (bool, optional): If the internal mesh should be plot instead of only the surface boundary mesh. Defaults to True
            opacity (float | None, optional): The object/mesh opacity. Defaults to None.
            labels: (bool, optional): If geometry name labels should be shown. Defaults to False.
            bc: (bool, optional): If you wish to show boundary condition selections in the view. Defaults to False
            bw: (bool, optional): If you want to view in black-white mode. Defaults to False
            face_labels: (bool, optional): Prints the labels of geometry faces. Defaults to False
            screenshot: (bool, optional): Saves a screenshot and stores the file. Defaults to False
            assigned_materials: (bool, optional): Shows the materials in geometries as assigned per unique domain. Defaults to False
            off_screen: (bool, optional): Only shows off screen (useful for combinations with Screenshot). Defaults to False
        """
        if not isinstance(selections, (list, set, tuple)) and selections is not None:
            selections = [selections,]

        # Use GMSH if there are only 3D geometries
        if len(self.state.all3d) == 0:
            use_gmsh = True
        
        
        def default_if_none(value, default):
            if value is None:
                return default
            return value

        if use_gmsh or self.display is None:
            gmsh.model.occ.synchronize()
            gmsh.fltk.run()
            return

        if not self.mesh.defined:
            self.quick_mesh()

        if bw:
            self.display.drawing_bw()

        if assigned_materials:
            geolist = self.state.simulation_geostate()
        else:
            geolist = self.state.current_geo_state

        for geo in geolist:
            self.display.add_object(
                geo,
                mesh=plot_mesh,
                opacity=default_if_none(opacity, geo.opacity),
                volume_mesh=volume_mesh,
                label=labels,
                selectable_as=geo.name,
            )

            if face_labels and geo.dim == 3:
                for face_name in geo._face_pointers.keys():
                    if geo.face(face_name).invalid:
                        continue
                    self.display.add_object(
                        geo.face(face_name),
                        color="yellow",
                        opacity=0.1,
                        label=face_name,
                        selectable_as=face_name,
                        minimize_opacity=True,
                    )

        if selections:
            [
                self.display.add_object(
                    sel, color="EMERGE-SELECT", opacity="EMERGE-SELECT", label=sel.name
                )
                for sel in selections
            ]
        if bc:
            if self._hc_active:
                for bc in self.hc.bc.boundary_conditions:
                    if bc.selection.invalid:
                        continue
                    self.display.add_object(
                        bc.selection,
                        color=bc._color,
                        opacity="EMERGE-BC",
                        label=True,
                        label_text=bc._name,
                        texture=bc._texture,
                        pbr=False,
                    )

            if self._mw_active:
                for bc in self.mw.bc.boundary_conditions:
                    if bc.selection.invalid:
                        continue
                    self.display.add_object(
                        bc.selection,
                        color=bc._color,
                        opacity=0.4,
                        label=True,
                        label_text=bc._name,
                        texture=bc._texture,
                        pbr=False,
                    )

        self.display.show(screenshot=screenshot, off_screen=off_screen)

        return None

    def set_periodic_cell(self, cell: PeriodicCell):
        """Set the given periodic cell object as the simulations peridicity.

        Args:
            cell (PeriodicCell): The PeriodicCell class
        """
        logger.trace(f"Setting {cell} as periodic cell object")
        self.mw.bc._cell = cell
        self._cell = cell
        self.mesher.periodic_cell = cell

    def set_resolution(self, resolution: float) -> Simulation:
        """Sets the discretization resolution in the various physics interfaces.


        Args:
            resolution (float): The resolution as a float. Lower resolution is a finer mesh

        Returns:
            Simulation: The same simulation object
        """
        self.mw.set_resolution(resolution)

    def commit_geometry(self) -> None:
        """Finalizes and locks the current geometry state of the simulation.

        The geometries may be provided (legacy behavior) but are automatically managed in the background.

        """
        logger.trace("Committing final geometry.")

        self.state.store_geometry_data()

        logger.trace(f"Parsed geometries = {self.state.current_geo_state}")
        self.state.manager.self_destruct()
        self._submit_objects(self.state.current_geo_state)

        # Cache GMSH properties
        for geo in self.all_geos():
            geo._cache_gmsh()

        self.state._geometry_committed = True
        self._add_facetags_to_display()

        if self._mw_active:
            self.mw._autogenerate_bcs()

    def all_geos(self) -> list[GeoObject]:
        """Returns all geometries in a list

        Returns:
            list[GeoObject]: A list of all GeoObjects
        """
        return self.state.current_geo_state

    def all_boundaries(self) -> FaceSelection:
        """Returns a selection of all geometry boundaries

        Returns:
            FaceSelection: A selection of all boundaries
        """
        geos = self.all_geos()
        sel = geos[0].boundary()
        for geo in geos[1:]:
            sel = sel + geo.boundary()
        return sel

    def find_geo(self, name: str) -> GeoObject:
        """Searches first for an exact match and then the first partial match for the provided geometry name

        Args:
            name (str): The (partial) geometry name

        Returns:
            GeoObject: The matching geometry
        """
        return self.state.manager.find_geo(name)

    def quick_mesh(self) -> None:
        """Generate a temporary mesh of the uncommitted geometry, used to view the model before generate_mesh() is called."""
        logger.info("Starting quick mesh generation phase.")

        self._commit_quick_geometries()

        logger.trace(" (1) Installing periodic boundaries in mesher.")
        # Set the cell periodicity in GMSH
        if self._cell is not None:
            self.mesher.set_periodic_cell(self._cell)

        # Check if frequencies are defined: TODO: Replace with a more generic check
        if self.mw.frequencies is None:
            raise ValueError(
                "No frequencies defined for the simulation. Please set frequencies before generating the mesh."
            )

        gmsh.model.occ.synchronize()

        # Set the mesh size
        # self.mesher.set_algorithm(Algorithm3D.INITIAL_MESH_ONLY)
        self.mesher._fix_curved_boundary_meshing()
        self.mesher._configure_coarse_size()  # This makes no sense to do this here

        logger.trace(" (2) Calling GMSH mesher")
        try:
            gmsh.logger.start()
            gmsh.model.mesh.generate(3)
            logs = gmsh.logger.get()
            gmsh.logger.stop()
            for log in logs:
                logger.trace("[GMSH] " + log)
        except Exception:
            logger.error("GMSH Mesh error detected.")
            # ALLOWED PRINT
            print(_GMSH_ERROR_TEXT)
            raise

        gmsh.model.occ.synchronize()

        logger.info("GMSH Meshing complete!")
        self.mesh._pre_update(self.mesher._get_periodic_bcs(), 1/self._geo_scale_factor)
        self.mesh.exterior_face_tags = self.mesher.domain_boundary_face_tags
        self.mesh._quick_mesh = True
        logger.trace(" (3) Mesh routine complete")

    def _cleanup_entities(self):
        gmsh.model.occ.synchronize()

        # 1. Get all 3D volumes
        volumes = gmsh.model.getEntities(dim=3)

        # 2. Extract every surface, curve, and point that forms the boundary of these 3D volumes
        valid_boundary_entities = set()
        if volumes:
            valid_boundary_entities = set(
                gmsh.model.getBoundary(volumes, combined=False, oriented=False, recursive=True)
            )

        # 3. Gather all 0D, 1D, and 2D entities currently in the model
        entities_0to2 = (
            gmsh.model.getEntities(dim=0) + 
            gmsh.model.getEntities(dim=1) + 
            gmsh.model.getEntities(dim=2)
        )

        # 4. Filter for entities that aren't in the 3D boundary tree
        orphans = [ent for ent in entities_0to2 if ent not in valid_boundary_entities]

        # 5. Purge the orphans from OCC
        if orphans:
            logger.debug(f' Removing orphans: {orphans}')
            gmsh.model.occ.remove(orphans, recursive=True)
            gmsh.model.occ.synchronize()

        return orphans

    def _check_mesh_consistency(self) -> None:
        """Raises a MeshError if gmsh returned tetrahedra that reference nodes it does not have.

        gmsh's boundary recovery (Delaunay and HXT 3D algorithms) can insert helper nodes on badly shaped
        surface meshes and then lose them, leaving dangling node references. Without this check that
        surfaces later as an unexplained KeyError while reading the mesh.
        """
        node_tags = gmsh.model.mesh.get_nodes()[0]
        _, _, tet_node_tags = gmsh.model.mesh.get_elements(3)
        if not len(tet_node_tags):
            return
        missing = np.setdiff1d(np.unique(tet_node_tags[0]), node_tags)
        if len(missing) == 0:
            return

        # Which volumes (and which objects) contain the broken tetrahedra
        bad_volumes = []
        for _, vtag in gmsh.model.getEntities(3):
            _, _, vnodes = gmsh.model.mesh.get_elements(3, vtag)
            if len(vnodes) and np.isin(vnodes[0], missing).any():
                bad_volumes.append(vtag)
        names = sorted({obj.name for obj in self.mesher.objects
                        for d, t in obj.dimtags if d == 3 and t in bad_volumes})

        logger.error(f"GMSH produced an inconsistent mesh: {len(missing)} node(s) referenced by tetrahedra in "
                     f"volumes {bad_volumes} do not exist.")
        _GlobalHandler.active().debugcollector.add_report(
            f"GMSH produced an inconsistent mesh: tetrahedra in volume(s) {bad_volumes} ({', '.join(names)}) "
            f"reference {len(missing)} node(s) that do not exist. This happens when the 3D mesher has to repair "
            "very badly shaped surface triangles, typically long slivers on thin layers or thin conductors when "
            "the mesh size is much larger than the layer thickness. Possible solutions:\n"
            "    1. Use the Frontal 3D algorithm, which does not use this repair step:\n"
            "        model.mesher.set_algorithm(em.Algorithm3D.FRONTAL)\n"
            "    2. Reduce the mesh size on the thin objects so their surface triangles are better shaped:\n"
            "        object.max_meshsize = ..."
        )
        raise MeshError("GMSH produced an inconsistent mesh (tetrahedra reference missing nodes).")

    def generate_mesh(self, regenerate: bool = False, remove_orphans: bool = False) -> None:
        """Generate the mesh.
        This can only be done after commit_geometry(...) is called and if frequencies are defined.

        Args:
            regenerate (bool, optional): If the mesh should be regenerated, discarding old information
            remove_orphans (bool, optional): If orphan geometries should be removed.

        Raises:
            ValueError: ValueError if no frequencies are defined.
        """
        
        # Check if there is at least one 3D geometry
        if len(self.state.all3d) == 0:
            raise SimulationError("EMerge can only generate meshes of 3D geometries. You need at least one 3D geometry to start the mesh procedure.")
        logger.info("Starting mesh generation phase.")

        if self.mesh.defined and self.mesh._quick_mesh:
            logger.debug("Resetting quick mesh before full mesh generation.")
            self._reset_mesh()

        if not regenerate:
            if not self.state._geometry_committed:
                self.commit_geometry()

            # Set the cell periodicity in GMSH
            if self._cell is not None:
                logger.trace(" (1) Installing periodic boundaries in mesher.")
                self.mesher.set_periodic_cell(self._cell)

            # Check if frequencies are defined: TODO: Replace with a more generic check
            if self.mw.frequencies is None:
                raise ValueError(
                    "No frequencies defined for the simulation. Please set frequencies before generating the mesh."
                )

        gmsh.model.occ.synchronize()

        # Set the mesh size
        if self._mw_active:
            self.mesher._configure_bc_size(self.mw.bc.boundary_conditions)
            self.mesher._configure_mesh_size(
                self.mw.get_discretizer(), self.mw.resolution
            )  # This makes no sense to do this here

            # Validity check
            x1, y1, z1, x2, y2, z2 = gmsh.model.getBoundingBox(-1, -1)
            bb_volume = (x2 - x1) * (y2 - y1) * (z2 - z1)
            wl = self._geo_scale_factor * 299792458 / self.mw.frequencies[-1]
            Nelem = int(5 * bb_volume / (wl**3))

            if Nelem > 100_000 and DEFAULT_SETTINGS.size_check:
                _GlobalHandler.active().debugcollector.add_report(
                    f"An estimated {Nelem} tetrahedra are required for the bounding box of the geometry. This may imply a simulation domain that is very large."
                    + "To disable this message. Set the .size_check parameter in model.settings to False."
                )

                raise SimulationError("Simulation requires too many elements.")

        if self._hc_active or self._ms_active:  # [Written by Claude] or magnetostatic
            from .geo.operations import bounding_box

            xmin, xmax, ymin, ymax, zmin, zmax = bounding_box()
            diagmax = (
                (xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2
            ) ** 0.5
            self.mesher._configure_mesh_size(lambda x: diagmax / 10, 1.0)

        # Remove orphaned surfaces
        if remove_orphans:
            self._cleanup_entities()
        logger.info("Calling GMSH mesher")
        
        try:
            gmsh.logger.start()
            gmsh.model.mesh.generate(3)
            logs = gmsh.logger.get()
            gmsh.logger.stop()
            for log in logs:
                logger.trace("[GMSH] " + log)
        except Exception:
            logger.error("GMSH Mesh error detected.")
            # ALLOWED PRINT
            print(_GMSH_ERROR_TEXT)
            raise

        self._check_mesh_consistency()
        midpoints = gmsh_midpoints() if self.settings.higher_order_elements else None
        self._apply_size_scaling()
        
        
        self.mesh._pre_update(self.mesher._get_periodic_bcs(), 1/self._geo_scale_factor, midpoints)
        if self.settings.safe_mode:
            self.mesh.diagnose()

        logger.info(f"GMSH Meshing complete! (◮{self.mesh.n_tets}, ▲{self.mesh.n_tris})")
        
        self.mesh.exterior_face_tags = self.mesher.domain_boundary_face_tags
        gmsh.model.occ.synchronize()
        self.state.store_geometry_data()
        logger.trace(" (3) Mesh routine complete")

    def parameter_sweep(
        self, clear_mesh: bool = True, **parameters: np.ndarray
    ) -> Generator[tuple[float, ...], None, None]:
        """Executes a parameteric sweep iteration.

        The first argument clear_mesh determines if the mesh should be cleared and rebuild in between sweeps. This is usually needed
        except when you change only port-properties or material properties. The parameters of the sweep can be provided as a set of
        keyword arguments. As an example if you defined the axes: width=np.linspace(...) and height=np.linspace(...). You can
        add them as arguments using .parameter_sweep(True, width=width, height=height).

        The rest of the simulation commands should be inside the iteration scope

        Args:
            clear_mesh (bool, optional): Wether to clear the mesh in between sweeps. Defaults to True.

        Yields:
            Generator[tuple[float,...], None, None]: The parameters provided

        Example:
         >>> for W, H in model.parameter_sweep(True, width=widths, height=heights):
         >>>    // build simulation
         >>>    data = model.run_sweep()
         >>> // Extract the data
         >>> widths, heights, frequencies, S21 = data.ax('width','height','freq').S(2,1)
        """
        paramlist = sorted(list(parameters.keys()))
        dims = np.meshgrid(*[parameters[key] for key in paramlist], indexing="ij")
        dims_flat = [dim.flatten() for dim in dims]

        self.mw.cache_matrices = False
        logger.trace("Starting parameter sweep.")

        for i_iter in range(dims_flat[0].shape[0]):
            if clear_mesh and i_iter > 0:
                logger.info("Cleaning up mesh.")
                self.reset(geometry=True, physics=True, mesh=True)

            # Set the outer variable parameters
            params = {key: dim[i_iter] for key, dim in zip(paramlist, dims_flat)}
            self.state.set_parameters(params)

            logger.info(f"Iterating: {params}")

            # Yield the parameters as tuples
            if len(dims_flat) == 1:
                yield dims_flat[0][i_iter]
            else:
                yield (dim[i_iter] for dim in dims_flat)  # type: ignore

            # Store the geometry data (geometries and mesh) to the current parameter setting
            if not clear_mesh:
                self.state.store_geometry_data()

        if not clear_mesh:
            self.state.store_geometry_data()

        self.mw.cache_matrices = True

    def export(self, filename: str):
        """Exports the model or mesh depending on the extension.

        Exporting is realized by GMSH.
        Supported file formats are:

        3D Model: .opt, .geo_unrolled, .brep, .xao ,.step and .iges
        Mesh: .msh, .inp, .key, ._0000.rad, .celum, .cgns, .diff, .unv, .ir3, .mes, .mesh
              .mail, .m, .bdf, .off, .p3d, .stl, .wrl, .vtk, .dat, .ply2, .su2, .neu, .x3d

        Args:
            filename (str): The filename
        """
        logger.trace(f"Writing geometry to {filename}")
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.write(filename)

    def set_solver(self, solver: type[_S] | _S) -> _S:
        """Use a specific solver, for example model.set_solver(em.solvers.Pardiso).

        em.solvers lists every solver; em.solvers.available() lists the ones installed on this system.
        Solvers will be checked on validity for the given problem.

        Args:
            solver (type[Solver] | Solver): The solver class (or a solver object)

        Raises:
            RuntimeError: If the solver is not available on this system

        Returns:
            Solver: The solver object, to configure it further (e.g. .set_nthreads(8))
        """
        reject_emsolver(solver)
        logger.trace(f"Setting solver to {solver}")
        self.mw.solveroutine.set_solver(solver)
        if solver.needs_precon_data:
            # An iterative solver such as Corvid needs the mesh data that is only assembled with the iterative method
            self.mw.set_method('iterative')
        return self.get_solver(solver) if isinstance(solver, type) else solver

    # [Written by Claude]
    def set_device(self, device: Literal["CPU", "GPU", "HYBRID"]) -> None:
        """Set the hardware the direct solvers use, for example model.set_device("GPU").

         - "CPU" (default): CPU solvers only. SPARTA, when installed, runs its CPU path, which is the fastest
           direct solver on Apple silicon.
         - "GPU": SPARTA on the Apple GPU, otherwise cuDSS on an NVIDIA GPU (pip install emerge[cudss]). Without
           either, the CPU solvers are used and a warning is given.
         - "HYBRID": SPARTA's combined GPU + CPU factorization (Apple silicon only). Without it, "GPU" is used.

        Systems with fewer than 10,000 unknowns, eigenmode problems and run_sweep_distributed(worker_type="thread")
        keep using CPU solvers. A solver set with set_solver() is used as is, except that SPARTA's mode follows the
        device.

        Args:
            device (Literal["CPU", "GPU", "HYBRID"]): The device

        Raises:
            ValueError: If the device is not one of the options
        """
        logger.trace(f"Setting the solver device to {device}")
        self.mw.solveroutine.set_device(device)

    def get_solver(self, solver: type[_S]) -> _S:
        """Return the solver object of a solver class, for example model.get_solver(em.solvers.Pardiso).

        Args:
            solver (type[Solver]): The solver class

        Raises:
            RuntimeError: If the solver is not available on this system

        Returns:
            Solver: The solver object used by this simulation
        """
        reject_emsolver(solver)
        if not solver.available:
            raise RuntimeError(unavailable_message(solver))
        return self.mw.solveroutine.solvers[solver]  # type: ignore
    
    @staticmethod
    def from_simulations(name: str, *sims: Simulation, **kwargs) -> Simulation:
        """Create a new simulation that combines the states (and data) of other simulations.

        Args:
            name (str): The name of the new simulation
            *sims (Simulation): The simulations to combine
            **kwargs: Passed on to the Simulation constructor

        Returns:
            Simulation: The combined simulation
        """
        new = Simulation(name, **kwargs)
        for sim in sims:
            new.state.import_from(sim.state)
        new.state.data.remove_empty_datasets()
        new.state.set_modified()
        new.state.activate(0)
        return new

    ############################################################
    #                     DEPRICATED FUNCTIONS                #
    ############################################################

    ############################################################
    #                   ADAPTIVE MESH REFINEMENT              #
    ############################################################

    # [Written by Claude]
    def adaptive_mesh_refinement(
        self,
        max_steps: int = 6,
        min_refined_passes: int = 1,
        convergence: float = 0.02,
        magnitude_convergence: float = 2.0,
        phase_convergence: float = 180,
        max_tets: int = 1_000_000,
        order: float = 2.0,
        theta: float = 0.5,
        minimum_steps: int = 1,
        frequency: float | list[float] | None = None,
        show_mesh: bool = False,
        growth: float | str | list[float] | Callable[[int, dict], float] = 0.3,
        growth_limits: tuple[float, float] = (0.1, 1.0),
        max_depth: int = 6,
        lepp_ratio: float = 0.7,
        improve_sweeps: int = 3,
        improve_layers: int = 2,
        improve_initial: bool = False,
        improve_global: bool = False,
        strip_ratio: float = 0,
        strip_max_growth: float = 2.0,
        strip_gated: bool = True,
        project_boundaries: bool = True,
        cavity: bool = False,
        nthreads: int | None = None,
    ) -> SimulationDataset:
        """Adaptive mesh refinement by local refinement of the existing mesh (AURA).

        Every pass the model is solved, the a-posteriori error is estimated and the mesh is refined
        locally (longest-edge bisection of the highest-error tetrahedra, followed by flips and
        smoothing) until it has (1+growth) times as many tetrahedra. All Mesh3D mappings are rebuilt
        without GMSH. New nodes on curved faces/curves are projected onto a one-time snapshot of the
        OCC geometry. On periodic models every split of an edge on a periodic face is mirrored on the
        paired face, so the periodic faces keep matching meshes.

        Args:
            max_steps: The maximum number of solve passes.
            min_refined_passes: The number of subsequent passes that must meet the convergence criteria.
            convergence: The absolute convergence limit for any S-parameter |Sij^(k+1)-Sij^(k)|.
            magnitude_convergence: Convergence limit for only the magnitude |Sij^(k+1)|-|Sij^k|.
            phase_convergence: Absolute limit for the phase convergence in degrees.
            max_tets: The maximum number of tets before aborting.
            order: Assumed convergence order of the error indicator (minimum 1).
            theta: Error reduction target used by growth="auto".
            minimum_steps: The minimum number of refinement steps.
            frequency: The convergence frequency/frequencies. Defaults to the highest simulation frequency.
            show_mesh: Show the mesh in between solves.
            growth: Relative increase of tets per pass: float, per-pass list, "auto" or f(step, info).
            growth_limits: (min, max) clamp on the growth per pass.
            max_depth: Maximum number of bisections per pass of a selected tetrahedron.
            lepp_ratio: Locality of refinement propagation (1.0 = strict longest edge propagation).
            improve_sweeps: Flip + smoothing sweeps after each refinement (0 disables).
            improve_layers: Rings of neighbouring old tets around the refined region that are improved too.
            improve_initial: Run one quality-improvement pass over the whole initial mesh before the first solve.
            improve_global: Improve the whole mesh after every refinement instead of only the refined region.
            strip_ratio: Split curve edges along narrow strips (thin traces) until they are at most this many strip
                widths long, so the strip is not meshed with slivers. 0 disables it.
            strip_max_growth: Strip regularisation stops once it has grown the tet count by this fraction.
            strip_gated: Regularise strips in every pass, but only next to high-error tets (default). If False, all
                narrow strips are regularised once in step 0, before the first solve, regardless of the error.
            project_boundaries: Project new boundary nodes onto curved geometry.
            cavity: hzAURA. Where bisection cannot move a new boundary node onto the curved geometry, put it
                there anyway and re-mesh the tets around it (constrained Delaunay cavity), instead of leaving it
                closer to the chord.
            nthreads: The preferred number of CPU threads of the solver, for solvers that support it. None keeps
                the solver's own setting.

        Returns:
            SimulationDataset: The data set that was stashed before refinement.
        """

        from .aura import BrepSnapshot
        from .aura.brep import snapshot_gmsh
        from .aura.emerge_tools import estimate_growth, growth_for_pass, refine_mesh_step
        from .physics.microwave.adaptive_mesh import compute_convergence

        max_freq = np.max(self.mw.frequencies)
        sim_freqs = frequency if frequency is not None else [max_freq]
        if isinstance(sim_freqs, (float, int)):
            sim_freqs = [float(sim_freqs)]
        NF = len(sim_freqs)

        if project_boundaries:
            brep = snapshot_gmsh(scale=1 / self._geo_scale_factor)
        else:
            brep = BrepSnapshot.empty()
        logger.debug(f"Geometry snapshot: {brep.summary()}")
        periodic = [(bc.face1.tags, bc.face2.tags, np.asarray(bc.dv)) for bc in self.mesher._get_periodic_bcs()]

        initial_strips = strip_ratio > 0 and not strip_gated
        if improve_initial or initial_strips:
            # Step 0: global quality pass (+ geometric regularisation of all narrow strips if not gated).
            logger.info("Step 0: improving the initial mesh...")
            new_mesh, report = refine_mesh_step(
                self.mesh,
                np.zeros(self.mesh.n_tets),
                brep=brep,
                growth=0.0,
                improve_sweeps=max(improve_sweeps, 1),
                improve_global=improve_initial,
                strip_ratio=strip_ratio if initial_strips else 0.0,
                strip_max_growth=strip_max_growth,
                strip_gated=False,
                periodic=periodic,
            )
            self._install_refined_mesh(new_mesh)
            logger.info(
                f"Step 0: {report['n_tets_before']} -> {report['n_tets']} tetrahedra "
                f"({report['n_strip_splits']} narrow-strip splits, {report['n_surface_flips']} surface flips), "
                f"quality min {report['q_min_before']:.3f} -> {report['q_min']:.3f}, "
                f"mean {report['q_mean_before']:.3f} -> {report['q_mean']:.3f}"
            )

        S_matrices: list[list[np.ndarray]] = []
        logger.info(f"Initial mesh has {self.mesh.n_tets} tetrahedra")
        passed = 0
        last_convergence: float | None = None
        self.state.stash()
        logger.info(f"Starting adaptive mesh refinement (local refinement, growth={growth!r}).")

        for step in range(1, max_steps + 1):
            self.data.sim.new(iter_step=step)

            fields, face_data, Smats = [], [], []
            for sf in sim_freqs:
                data, faces = self.mw._run_adaptive_mesh(step, sf, nthreads=nthreads)
                face_data.append(faces)
                fields.append(data.field[-1])
                Smats.append(data.scalar[-1].Sp)
            S_matrices.append(Smats)

            # -------------------------------------------------------------------
            # Convergence check
            # -------------------------------------------------------------------
            if step > minimum_steps:
                S0s, S1s = S_matrices[-2], S_matrices[-1]
                max_complx = max_mag = max_phase = 0.0
                for i in range(NF):
                    conv_complex, conv_mag, conv_phase = compute_convergence(S0s[i], S1s[i])
                    max_complx = max(max_complx, conv_complex)
                    max_mag = max(max_mag, conv_mag)
                    max_phase = max(max_phase, conv_phase)
                logger.info(
                    f"Pass {step}: Convergence = {max_complx:.3f}, Mag = {max_mag:.3f}, Phase = {max_phase:.1f} deg"
                )
                last_convergence = max_complx
                if max_complx <= convergence and max_phase < phase_convergence and max_mag < magnitude_convergence:
                    logger.info(f"Pass {step}: Mesh refinement passed!")
                    passed += 1
                else:
                    passed = 0

            if passed >= min_refined_passes and step > minimum_steps:
                logger.info(f"Adaptive mesh refinement successful with {self.mesh.n_tets} tetrahedra.")
                break

            if step == max_steps:
                break

            # -------------------------------------------------------------------
            # Error estimate and local refinement
            # -------------------------------------------------------------------
            logger.info(f"Pass {step}: computing the a-posteriori error estimate "
                        f"({self.mesh.n_tets} tetrahedra, {NF} frequency point(s))...")
            t_est = time.perf_counter()
            errors = np.empty((self.mesh.n_tets, NF), dtype=np.float64)
            for i in range(NF):
                errors[:, i], _ = fields[i]._solution_quality(face_data[i])
            error_current = np.max(errors, axis=1)
            logger.info(f"Pass {step}: error estimate done in {time.perf_counter() - t_est:.2f} s")

            info = dict(
                n_tets=self.mesh.n_tets,
                error=error_current,
                convergence=last_convergence,
                auto=estimate_growth(error_current, theta, order),
            )
            g = growth_for_pass(growth, step, info, theta, order, growth_limits)

            logger.info(f"Pass {step}: refining the mesh (local refinement, target growth {g:.0%})...")
            t_ref = time.perf_counter()
            new_mesh, report = refine_mesh_step(
                self.mesh,
                error_current,
                brep=brep,
                growth=g,
                order=order,
                max_depth=max_depth,
                lepp_ratio=lepp_ratio,
                improve_sweeps=improve_sweeps,
                improve_layers=improve_layers,
                improve_global=improve_global,
                strip_ratio=strip_ratio if strip_gated else 0.0,
                strip_max_growth=strip_max_growth,
                strip_gated=True,
                periodic=periodic,
                cavity=cavity,
            )
            self._install_refined_mesh(new_mesh)
            logger.info(f"Pass {step}: mesh refinement done in {time.perf_counter() - t_ref:.2f} s")

            logger.info(
                f"    Pass {step}: New mesh has {report['n_tets']} tetrahedra "
                f"(Δ={(report['n_tets'] / report['n_tets_before'] - 1) * 100:.1f}%, target {g:.0%}), "
                f"quality min {report['q_min']:.3f} mean {report['q_mean']:.3f}"
            )
            logger.debug(
                f"    Refinement: {report['n_splits']} edge splits ({report['n_strip_splits']} narrow-strip), "
                f"{report['n_projected']} projected nodes, "
                f"flips 2-3/3-2/4-4/5+ {report['n_flip23']}/{report['n_flip32']}/{report['n_flip44']}/{report['n_flip_large']}, "
                f"{report['n_smoothed']} smoothing moves"
            )
            if show_mesh:
                self.view(plot_mesh=True, volume_mesh=True)

            if self.mesh.n_tets > max_tets:
                logger.warning(
                    f"Aborting refinement because the number of tets exceeds the maximum: {self.mesh.n_tets}>{max_tets}"
                )
                break

        self.mw.reset(_reset_bc=False)
        self.ms.reset()  # [Written by Claude]
        if passed < min_refined_passes:
            logger.warning("Adaptive mesh refinement did not converge!")
        if show_mesh:
            self.view(plot_mesh=True, volume_mesh=True)

        old = self.state.reload()
        self.state.store_geometry_data()
        return old

    # [Written by Claude]
    def _install_refined_mesh(self, mesh: Mesh3D) -> None:
        """Replace the simulation mesh by a locally refined one and reset mesh-dependent state."""
        if self.settings.higher_order_elements:
            mesh.curved_edges, mesh.curved_displacements = project_midpoints(mesh, 1 / self._geo_scale_factor)
        self.state.set_mesh(mesh)
        self.mw.reset(_reset_bc=False)
        self.ms.reset()  # [Written by Claude]
        if self.settings.safe_mode:
            self.mesh.diagnose()
        self.state.store_geometry_data()

    ############################################################
    #                       SELECTION HELPERS                  #
    ############################################################

    def conducting_volumes(self, conductivity_level: float = 1e5) -> DomainSelection:
        """Returns a selection of all conducting volumes

        Args:
            conductivity_level (float, optional): The conductivity beyond which a domain is considered conducting. Defaults to 1e5.

        Returns:
            DomainSelection: The conducting domains
        """
        tags = []
        for geo in self.state.all3d:
            if geo.material.cond >= conductivity_level:
                tags.extend(geo.tags)
        
        return DomainSelection(tags)

    def conducting_surfaces(self, conductivity_level: float = 1e5) -> FaceSelection:
        """Returns a face selection for all faces that are considered electrically conducting

        Args:
            conductivity_level (float, optional): The conductivity beyond which a domain is considered conducting. Defaults to 1e5.

        Returns:
            FaceSelection: The boundary faces of all conducting (or metal coated) domains
        """
        from .attributes import MetalCoating
        tags = []
        for geo in self.state.all3d:
            if ((geo.material.cond.value >= conductivity_level) or
               (geo.properties.get(MetalCoating) is not None)):
                
                tags.extend(geo.boundary().tags)
            
        for geo in self.state.all2d:
            if geo.properties.get(MetalCoating) is not None:
                tags.extend(geo.tags)
                continue
            if geo.material is not None:
                if geo.material.cond.value > conductivity_level:
                    tags.extend(geo.tags)
            
        return FaceSelection(tags)
                