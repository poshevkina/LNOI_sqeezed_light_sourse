"""Native 3D workflow: four BMA shifts, cached 2D inputs, fixed gap."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch
from linbo3.comsol_models.coupler_3d import numeric as n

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
        result,shifts=n.configure(model,PAIR,'quasi-TM')
        self.assertEqual(result,'sol978');self.assertEqual(shifts,[1.78,1.79,1.78,1.79])
        for i,value in enumerate(shifts,1):
            eig[f'e{i}'].set.assert_any_call('shift',f'{value:.16g}')
        self.assertEqual(study.feature.call_count,5)

    def test_cache_hit_never_solves_2d(self):
        with patch.object(n,'load_pair',return_value=PAIR) as load,patch.object(n,'CoupledWaveguides2D') as model:
            report,pairs=n.ensure_2d(Path('results'),n.FAMILIES,solve=True)
        self.assertEqual(set(pairs),set(n.FAMILIES));model.assert_not_called()

    def test_missing_cache_is_read_only_without_solve(self):
        with patch.object(n,'load_pair',side_effect=FileNotFoundError),patch.object(n,'CoupledWaveguides2D') as model:
            with self.assertRaises(FileNotFoundError):n.ensure_2d(Path('results'),n.FAMILIES)
        model.assert_not_called()

    def test_other_gap_is_rejected(self):
        with self.assertRaises(SystemExit):n.main(['--gap','1.6','--dry-run'])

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
