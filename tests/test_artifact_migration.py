from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from linbo3.artifacts import file_hash, read_json, save_arrays, write_json
from linbo3.case_cache import SpectrumCache
from linbo3.migrate_artifacts import ArtifactMigration
from linbo3.spdc import Spectrum


class ArtifactMigrationTests(unittest.TestCase):
    def test_install_rejects_references_changed_after_staging(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            manifest = project / "results" / "comsol" / "field.json"
            fields = manifest.with_suffix(".npz")
            write_json(manifest, {"npz": fields.name})
            save_arrays(fields, {"field": np.array([1j])})
            migration = ArtifactMigration(project, project / "staged")
            migration.stage()

            save_arrays(fields, {"field": np.array([2j])})
            with self.assertRaisesRegex(ValueError, "Referenced file changed"):
                migration.install()
            self.assertNotIn(b'"_artifact"', manifest.read_bytes())

    def test_staging_preserves_source_and_installs_verified_arrays_only_once(self):
        with TemporaryDirectory() as directory:
            project = Path(directory)
            case = project / "results" / "cases" / "sample" / "case.npz"
            metadata = {"points": 5, "case_key": "original"}
            grid = np.linspace(1, 2, 5)
            weights = np.full(5, .2)
            spectrum = Spectrum(wavelength_nm=grid, jsa=np.ones((5, 5), dtype=complex),
                                signed_poling_period_um=1., schmidt_number=5., angular_frequency_rad_per_fs=grid,
                                singular_values=np.sqrt(weights), schmidt_weights=weights, delta_k0_per_m=0.)
            arrays = SpectrumCache.save_compact(case, metadata, spectrum)
            arrays["w_grid"] = arrays.pop("omega_rad_per_fs")
            arrays["storage_version"] = np.asarray(2)
            save_arrays(case, arrays)
            write_json(case.with_suffix(".json"), metadata)
            original_hash = file_hash(case)

            migration = ArtifactMigration(project, project / "staged")
            report = migration.stage()
            self.assertEqual(len(report["changed"]), 2)
            self.assertEqual(file_hash(case), original_hash)
            self.assertEqual(migration.install(), 2)
            self.assertEqual(migration.install(), 0)
            self.assertFalse(migration.stage()["changed"])
            self.assertEqual(read_json(case.with_suffix(".json")), metadata)
            with np.load(case, allow_pickle=False) as installed:
                self.assertNotIn("w_grid", installed.files)
                np.testing.assert_array_equal(installed["omega_rad_per_fs"], grid)
            self.assertEqual(file_hash(migration.staging / "previous" / case.relative_to(project)), original_hash)
