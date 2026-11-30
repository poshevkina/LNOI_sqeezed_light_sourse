"""COMSOL operations for the straight coupler's four Numeric BMA ports."""
from copy import copy
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.interpolate import CubicSpline

from ...artifacts import atomic_path, file_hash, read_json
from ...comsol_session import open_model, solve_study
from ...mode_classification import read_cross_section
from ..result_cache import ComsolResultCache, StraightArtifacts
from .inputs import ModePair, read_pair, validate_materials, validate_silica_tensor
from .solver import PORTS, SILICA, _extract, _planes, read_output_plane

SOURCE = Path(__file__).with_name("lnoi_coupler_3d_numeric_source.mph")
FAMILIES = ("quasi-TE", "quasi-TM")
BMA = ("bma", "bma1", "bma2", "bma3")
GAP = .8
WIDTH_UM = .5
WAVELENGTH_UM = 1.55
CROSS_WIDTH_UM = 6. + GAP
WORKFLOW_VERSION = 1


def shifts_for_ports(pair):
    # Ports 1 and 3 use the antisymmetric mode. Ports 2 and 4 use the symmetric mode.
    if isinstance(pair, ModePair):
        return [pair.antisymmetric.neff, pair.symmetric.neff] * 2
    return [pair["antisymmetric"]["neff"], pair["symmetric"]["neff"]] * 2


def read_bma_neff(java, solution):
    """Read each stored eigenvalue using the BMA convention lambda = -i*beta."""
    sequence = java.sol(solution)
    actual = []
    for tag in ("su1", "su2", "su3", "su4"):
        stored_tag = str(sequence.feature(tag).getString("sol"))
        if stored_tag == "none":
            raise ValueError("Boundary mode solution was not stored")
        stored = java.sol(stored_tag)
        if stored.isEmpty():
            raise ValueError("Boundary mode solution is empty")
        value = np.asarray(stored.getPValsImag(), dtype=float)
        if value.size != 1 or not np.isfinite(value).all() or value[0] >= 0:
            raise ValueError("Expected one forward BMA eigenvalue lambda=-i*beta per port")
        actual.append(float(-value[0] * WAVELENGTH_UM * 1e-6 / (2 * np.pi)))
    return actual


class StraightCoupler3D:
    """The supplied fixed-geometry Numeric BMA coupler."""

    def __init__(self, model_path=SOURCE, *, family="quasi-TE", cores=4, workspace=None):
        self.workspace = workspace
        self.model_path = Path(model_path).resolve()
        self.family = family
        self.cores = cores
        self.gap_um = GAP
        self.width_um = WIDTH_UM
        self.wavelength_um = WAVELENGTH_UM

    def open(self, path=None, *, label=""):
        return open_model(self.model_path if path is None else path, cores=self.cores, label=label)

    def load_pair(self, report):
        """Open a 2D modal input compatible with this coupler."""
        pair = read_pair(report, family=self.family, gap_um=self.gap_um,
                         width_um=self.width_um, wavelength_um=self.wavelength_um)
        validate_materials(self.model_path, pair.template)
        if self.cross_section(pair.template) != self.cross_section():
            raise ValueError("2D and 3D core cross sections differ")
        return pair

    def cross_section(self, path=None):
        path = self.model_path if path is None else path
        return read_cross_section(path.parent, {"model": str(path)})

    def export_output_plane(self, section, *, dataset, solution_number, distance_um,
                            electric_expr, magnetic_expr, flux_expr="ewbe.Poavz",
                            outer_solution_number=None):
        """Sample manually selected total E/H expressions in an already solved MPH."""
        if (len(electric_expr) != 3 or len(magnetic_expr) != 3
                or not all(expr.strip() for expr in (*electric_expr, *magnetic_expr, flux_expr))):
            raise ValueError("Specify three total E expressions, three total H expressions and a power flux")
        expected = dict(gap_um=GAP, width_um=WIDTH_UM, wavelength_um=WAVELENGTH_UM,
                        cross_width_um=CROSS_WIDTH_UM, isolated=False)
        if any(section.settings.get(key) != value for key, value in expected.items()):
            raise ValueError("Use the 2D output basis of the straight coupler at g=0.8 um on the 6.8 um grid")
        validate_materials(self.model_path, section.template_path)
        validate_silica_tensor(self.model_path)
        if self.cross_section() != self.cross_section(section.template_path):
            raise ValueError("2D and 3D core cross sections differ")
        wave, index = np.loadtxt(SILICA, unpack=True)
        silica_index = float(CubicSpline(wave, index, extrapolate=False)(WAVELENGTH_UM))
        geometry_um = dict(width=CROSS_WIDTH_UM, height=5., g=GAP, w=WIDTH_UM)
        with self.open(label="Straight coupler: export solved output E/H") as (_, model):
            return read_output_plane(
                model.java, section.x_m, section.y_m, dataset=dataset, solution_number=solution_number,
                outer_solution_number=outer_solution_number, distance_um=distance_um, electric_expr=electric_expr,
                magnetic_expr=magnetic_expr, flux_expr=flux_expr, wavelength_um=WAVELENGTH_UM,
                geometry_um=geometry_um, silica_index=silica_index,
            )

    def recipe(self, pair):
        return dict(workflow="numeric-bma", version=WORKFLOW_VERSION, gap_um=self.gap_um,
                    family=self.family, source_sha256=file_hash(self.model_path),
                    silica_sha256=file_hash(SILICA), modes=pair.recipe() if isinstance(pair, ModePair) else pair)

    def load_result(self, folder):
        result = self.result_from(folder)
        return result.arrays(), read_json(Path(folder) / "complete.json")

    def result_from(self, folder):
        """Open a published Numeric BMA case using its recorded 2D mode provenance."""
        folder = Path(folder)
        manifest = read_json(folder / "complete.json")
        result = ComsolResultCache.load_straight(StraightArtifacts(folder, self.recipe(manifest["modes"])))
        if result is None:
            raise ValueError(f"Result or input checksum differs: {folder}")
        return result

    def artifacts(self, pair):
        if self.workspace is None:
            raise ValueError("Supply a Workspace for the straight coupler")
        self._check_setup(pair)
        return self.workspace.comsol_results.straight(self.recipe(pair))

    def _check_setup(self, pair):
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown polarization: {self.family}")
        if (self.gap_um, self.width_um, self.wavelength_um) != (GAP, WIDTH_UM, WAVELENGTH_UM):
            raise ValueError("Numeric BMA requires g=0.8, w=0.5 and wavelength=1.55 µm")
        if isinstance(pair, ModePair) and (
            (pair.family, pair.gap_um, pair.width_um, pair.wavelength_um)
            != (self.family, self.gap_um, self.width_um, self.wavelength_um)
        ):
            raise ValueError("The selected 2D modes use a different polarization or cross section")

    def configure(self, model, pair):
        self._check_setup(pair)

        java = model.java
        study = java.study("std4")
        physics = java.component("comp2").physics("ewbe")
        if list(study.feature().tags()) != list(BMA) + ["freq"]:
            raise ValueError("Expected four BMA steps followed by Frequency Domain")
        for tag, value in (("g", self.gap_um), ("w", self.width_um), ("lbd0", self.wavelength_um)):
            model.parameter(tag, f"{value:g}[um]")

        shifts = shifts_for_ports(pair)
        for number, (step, port, shift) in enumerate(zip(BMA, PORTS, shifts, strict=True), 1):
            feature = physics.feature(port)
            if str(feature.getString("PortType")) != "Numeric":
                raise ValueError(f"{port} must stay Numeric")
            if str(feature.getString("PortName")) != str(number):
                raise ValueError("Port numbering differs from supplied model")
            bma = study.feature(step)
            for key, value in (("PortName", str(number)), ("shiftactive", "on"),
                               ("shift", f"{shift:.16g}"), ("neigsactive", "on"), ("neigs", "1")):
                bma.set(key, value)
            symmetry = "antisymmetric" if number % 2 else "symmetric"
            bma.label(f"{self.family} / port {number} / {symmetry}")

        active = [str(tag) for tag in java.sol().tags()
                  if java.sol(tag).isAttached() and java.sol(tag).study() == "std4"]
        if len(active) != 1:
            raise ValueError(f"Expected one native solver sequence, found {active}")
        solution = active[0]
        sequence = java.sol(solution)
        eigensolvers = [tag for tag in sequence.feature().tags()
                        if sequence.feature(tag).getType() == "Eigenvalue"]
        if len(eigensolvers) != 4:
            raise ValueError("Expected four native eigenvalue solvers")
        for tag, shift in zip(eigensolvers, shifts, strict=True):
            feature = sequence.feature(tag)
            feature.set("shift", f"{shift:.16g}")
            feature.set("neigs", "1")
        return solution, shifts

    @staticmethod
    def _bind_material(model):
        silica = model.java.func("int4")
        silica.set("sourcetype", "user")
        silica.set("filename", str(SILICA))

    def prepare_mph(self, pair, legacy_pair=None):
        if legacy_pair is not None:
            return self._prepare_mph(pair, legacy_pair)
        snapshot = copy(self)
        location = snapshot.artifacts(pair)
        return self.workspace.comsol_results.prepare_straight(
            location, lambda path: snapshot._prepare_mph(path, pair),
        )

    def _prepare_mph(self, path, pair):
        with atomic_path(path) as temporary:
            with self.open(label=f"Prepare numeric ports: {self.family}") as (_, model):
                self.configure(model, pair)
                self._bind_material(model)
                model.save(temporary)
        return path

    def solve(self, pair, legacy_pair=None, *, prepared_path=None, keep_solution=False):
        if legacy_pair is not None:
            if keep_solution:
                raise ValueError("Pass the mode pair alone to keep the solved MPH in the workspace")
            if self.workspace is not None and not self.workspace.allow_compute:
                raise PermissionError("Workspace prohibits a new Frequency Domain solve")
            return self._solve(pair, legacy_pair, prepared_path=prepared_path)
        snapshot = copy(self)
        location = snapshot.artifacts(pair)

        def compute(path):
            return snapshot._solve(location.folder, pair, prepared_path=path,
                                   solved_path=location.solved if keep_solution else None)

        return self.workspace.comsol_results.solve_straight(
            location, prepare=lambda path: snapshot._prepare_mph(path, pair),
            compute=compute, allow_compute=self.workspace.allow_compute, keep_solution=keep_solution,
        )

    def _solve(self, folder, pair, *, prepared_path=None, solved_path=None):
        folder = Path(folder)
        label = f"Numeric BMA + Frequency: {self.family}"
        with self.open(prepared_path, label=label) as (client, model):
            solution, shifts = self.configure(model, pair)
            self._bind_material(model)
            component = model.java.component("comp2")
            geometry = component.geom("geom2")
            geometry.run()
            inlet, outlet = _planes(geometry, component.physics("ewbe"))
            direction = int(np.sign(outlet - inlet))
            start = monotonic()
            solve_study(client, model, str(model.java.study("std4").label()),
                        log=folder / "comsol.log", label=label)
            bounds = np.asarray(geometry.getBoundingBox()).reshape(3, 2)
            arrays = _extract(model.java, solution, bounds, inlet, direction)
            actual = read_bma_neff(model.java, solution)
            if any(abs(a - b) > 2e-3 for a, b in zip(actual, shifts, strict=True)):
                raise ValueError(f"BMA selected modes too far from 2D references: {actual}")
            if solved_path is not None:
                with atomic_path(solved_path) as temporary:
                    model.save(temporary)
            return dict(arrays, bma_neff=np.asarray(actual), bma_search_neff=np.asarray(shifts),
                        elements=np.array(int(component.mesh("mesh2").getNumElem())),
                        dof=np.array(int(model.java.sol(solution).getSize()[0])),
                        elapsed_s=np.array(monotonic() - start))
