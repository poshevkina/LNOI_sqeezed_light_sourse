"""Native 3D workflow: four BMA shifts, cached 2D inputs, fixed gap."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch
import numpy as np
from linbo3.comsol_models.coupler_3d import model as n
from linbo3.cli import coupler_3d as study
from linbo3.workspace import Workspace

PAIR={'antisymmetric':{'neff':1.78},'symmetric':{'neff':1.79}}

class NativeBmaWorkflowTests(unittest.TestCase):
    def test_updates_both_study_and_manually_controlled_solver_shifts(self):
        model=Mock();java=model.java;study=java.study.return_value
        study.feature.return_value.tags.return_value=list(n.BMA)+['freq']
        ports={p:Mock() for p in n.PORTS}
        for i,p in enumerate(n.PORTS,1):
            ports[p].getString.side_effect=lambda key,i=i: 'Numeric' if key=='PortType' else str(i)
        java.component.return_value.physics.return_value.feature.side_effect=ports.__getitem__
        java.sol.return_value.tags.return_value=['sol978']
        sequence=Mock();sequence.isAttached.return_value=True;sequence.study.return_value='std4'
        java.sol.side_effect=lambda tag=None: sequence if tag else sol_list
        sol_list=Mock();sol_list.tags.return_value=['sol978']
        eig={f'e{i}':Mock() for i in range(1,5)}
        for obj in eig.values():obj.getType.return_value='Eigenvalue'
        sequence.feature.return_value.tags.return_value=list(eig)
        container=sequence.feature.return_value
        sequence.feature.side_effect=lambda tag=None: eig[tag] if tag else container
        result,shifts=n.StraightCoupler3D(family='quasi-TM').configure(model, PAIR)
        self.assertEqual(result,'sol978');self.assertEqual(shifts,[1.78,1.79,1.78,1.79])
        for i,value in enumerate(shifts,1):
            eig[f'e{i}'].set.assert_any_call('shift',f'{value:.16g}')
        self.assertEqual(study.feature.call_count,5)

    def test_cache_hit_never_solves_2d(self):
        with patch.object(n.StraightCoupler3D,'load_pair',return_value=PAIR) as load,patch.object(study,'CoupledWaveguides2D') as model:
            report,pairs=study.find_2d(Path('results'),[n.StraightCoupler3D(family=family) for family in n.FAMILIES])
        self.assertEqual(set(pairs),set(n.FAMILIES));model.assert_not_called()

    def test_missing_cache_is_read_only_without_solve(self):
        with patch.object(n.StraightCoupler3D,'load_pair',side_effect=FileNotFoundError),patch.object(study,'CoupledWaveguides2D') as model:
            with self.assertRaises(FileNotFoundError):study.find_2d(Path('results'),[n.StraightCoupler3D(family=family) for family in n.FAMILIES])
        model.assert_not_called()

    def test_solve_does_not_start_the_2d_stage(self):
        with patch.object(study, "find_2d", side_effect=FileNotFoundError("Run --solve-2d")), \
             patch.object(study, "solve_2d") as solve_2d:
            with self.assertRaises(FileNotFoundError):
                study.run(Path("results"), solve=True)
        solve_2d.assert_not_called()

    def test_other_gap_is_rejected(self):
        with self.assertRaises(SystemExit):study.main(['--gap','1.6','--dry-run'])

    def test_prepare_solve_and_read_are_distinct(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mph"
            source.write_bytes(b"source")
            workspace = Workspace(root)
            model = n.StraightCoupler3D(source, workspace=workspace)

            def prepare(path, pair):
                path.write_bytes(b"prepared model")
                self.assertEqual(pair, PAIR)

            with patch.object(model, "_prepare_mph", side_effect=prepare) as prepare_call, \
                 patch.object(model, "_solve", return_value={"bma_neff": np.array([1.78, 1.79] * 2)}) as solve:
                with self.assertRaises(FileNotFoundError):
                    model.solve(PAIR)
                prepare_call.assert_not_called()
                prepared = model.prepare_mph(PAIR)
                self.assertTrue(prepared.is_file())
                solve.assert_not_called()
                workspace.allow_compute = True
                expected = model.solve(PAIR)
                workspace.allow_compute = False
                cached = model.solve(PAIR)
                self.assertEqual(cached.path, expected.path)
                np.testing.assert_array_equal(cached.bma_neff, [1.78, 1.79] * 2)
                prepare_call.assert_called_once()
                solve.assert_called_once()

    def test_bma_values_come_from_four_stored_solutions(self):
        java=Mock();sequence=Mock();stores={f'b{i}':Mock() for i in range(1,5)}
        for i,obj in enumerate(stores.values(),1):
            obj.isEmpty.return_value=False;obj.getPValsImag.return_value=[-i*1e6]
        java.sol.side_effect=lambda tag: sequence if tag=='main' else stores[tag]
        sequence.feature.side_effect=lambda tag: Mock(getString=Mock(return_value='b'+tag[-1]))
        actual=n.read_bma_neff(java,'main')
        self.assertEqual(len(actual),4)
        self.assertAlmostEqual(actual[0],1e6*1.55e-6/(2*3.141592653589793))
        stores['b4'].getPValsImag.assert_called_once()

    def test_solved_mph_is_opt_in_and_reused(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mph"
            source.write_bytes(b"source")
            workspace = Workspace(root, allow_compute=True)
            model = n.StraightCoupler3D(source, workspace=workspace)

            def prepare(path, pair):
                path.write_bytes(b"prepared")

            def solve(folder, pair, *, prepared_path, solved_path):
                if solved_path is not None:
                    solved_path.write_bytes(b"solved")
                return {"bma_neff": np.array([1.78, 1.79] * 2)}

            location = model.artifacts(PAIR)
            with patch.object(model, "_prepare_mph", side_effect=prepare) as prepare_mph, \
                 patch.object(model, "_solve", side_effect=solve) as run:
                model.solve(PAIR)
                self.assertFalse(location.solved.exists())
                model.solve(PAIR, keep_solution=True)
                self.assertEqual(workspace.comsol_results.saved_straight_solution(location), location.solved)
                model.solve(PAIR, keep_solution=True)
                prepare_mph.assert_called_once()
                self.assertEqual(run.call_count, 2)
