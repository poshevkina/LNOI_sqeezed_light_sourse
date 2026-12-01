"""The extended study prepares its model and checks weak coupling at 4 um."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock
from contextlib import redirect_stdout
from io import StringIO
from linbo3.cli import coupled_modes as study

class CoupledStudyPlanTests(unittest.TestCase):
    def test_missing_template_dry_run_does_not_start_comsol(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/"original.mph"
            source.write_bytes(b"source")
            target = Path(folder)/"clean.mph"
            with patch.object(study, "SOURCE_PATH", source), patch.object(study, "MODEL_PATH", target), patch.object(study, "build_template") as build, patch.object(study, "CoupledWaveguides2D") as model, patch("sys.argv", ["study", "--dry-run"]), redirect_stdout(StringIO()) as output:
                study.main()
            build.assert_not_called()
            model.assert_not_called()
            self.assertIn("4.0", output.getvalue())
            self.assertFalse(target.exists())

    def test_full_solve_checks_old_and_new_upper_gaps(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)/"original.mph"
            source.write_bytes(b"source")
            target = Path(folder)/"clean.mph"
            with patch.object(study, "SOURCE_PATH", source), patch.object(study, "MODEL_PATH", target), patch.object(study, "build_template") as build, patch.object(study, "CoupledWaveguides2D"), patch.object(study.coupled_modes, "run_modal_search", return_value={}) as runs, patch.object(study, "build_report", return_value=0), patch.object(study, "_references", return_value=[1,2]), patch("sys.argv", ["study", "--solve"]):
                study.main()
            build.assert_called_once_with(source, target)
            refined = [tuple(call.args[1]) for call in runs.call_args_list if call.kwargs.get("scale") == study.MESH_SCALE]
            self.assertEqual(refined, [(.8,), (3.,), (3.8,), (4.,)])
            full = [tuple(call.args[1]) for call in runs.call_args_list if len(call.args[1]) > 1]
            self.assertEqual(len(full[0]),18)
            self.assertEqual((full[0][0],full[0][-1]),(.6,4.))
