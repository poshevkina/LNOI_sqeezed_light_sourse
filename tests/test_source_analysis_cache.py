from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from linbo3.artifacts import write_json,file_hash
from linbo3.source_notebook import prepare_source_analysis
from test_scientific_workflow import write_saved_run
from test_study_scripts import write_spatial_fields
class SourceAnalysisCacheTests(unittest.TestCase):
 def test_reuse_new_degree_and_corruption(self):
  with TemporaryDirectory() as d:
   p=Path(d);source=write_saved_run(p/'source',widths=(.5,));write_spatial_fields(source)
   for f in source.glob('w_*/*_raw.npz'):
    band=f.name.split('_')[0];write_json(f.parent/f'{band}_field.json',dict(npz=f.name,field_sha256=file_hash(f)))
   opts=dict(classification=dict(imag_limit=1e-6,polarization_threshold=.9,peak_prominence=.08,peak_height=.1),tracking=dict(imag_limit=1e-6,min_overlap=.9,min_margin=.1))
   _,a,reused=prepare_source_analysis(source,p/'analysis',**opts);self.assertFalse(reused)
   with patch('linbo3.mode_classification.classify_run',side_effect=AssertionError('must reuse')):
    _,b,reused=prepare_source_analysis(source,p/'analysis',degree=3,**opts)
   self.assertTrue(reused);self.assertEqual(b.study.degrees,(3,));self.assertEqual(a.branches.shape,b.branches.shape)
   next(source.glob('w_*/*_raw.npz')).write_bytes(b'corrupted')
   with self.assertRaises(ValueError):prepare_source_analysis(source,p/'analysis',**opts)
