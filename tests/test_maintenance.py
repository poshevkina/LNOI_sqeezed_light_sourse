from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from linbo3.artifacts import write_json,read_json
from linbo3.maintenance import plan,quarantine,manage_quarantine,audit,checked
class MaintenanceTests(unittest.TestCase):
 def case(self,p,name='unused'):
  f=p/'results/cases'/name;f.mkdir(parents=True);(f/'case.npz').write_bytes(b'data');write_json(f/'case.json',dict(case_key=name));return f
 def test_references_and_pins(self):
  with TemporaryDirectory() as d:
   p=Path(d);a=self.case(p,'used');b=self.case(p,'pin');c=self.case(p);(b/'.keep').touch()
   r=p/'results/studies/test';r.mkdir(parents=True);(r/'summary.csv').write_text('npz\n../../cases/used/case.npz\n')
   self.assertEqual([x['path'] for x in plan(p)['candidates']],['results/cases/unused']);self.assertTrue(c.exists())
 def test_restore_and_explicit_purge(self):
  with TemporaryDirectory() as d:
   p=Path(d);f=self.case(p);target=quarantine(p,plan(p));self.assertFalse(f.exists());self.assertEqual(plan(p)['candidates'],[])
   manage_quarantine(p,target.name);self.assertTrue(f.exists());target=quarantine(p,plan(p));manage_quarantine(p,target.name,purge=True);self.assertFalse(target.exists())
 def test_new_reference_invalidates_plan(self):
  with TemporaryDirectory() as d:
   p=Path(d);f=self.case(p);proof=plan(p);write_json(p/'results/new.json',dict(npz='cases/unused/case.npz'))
   with self.assertRaises(ValueError):quarantine(p,proof)
   self.assertTrue(f.exists())
 def test_changed_case_invalidates_plan(self):
  with TemporaryDirectory() as d:
   p=Path(d);f=self.case(p);proof=plan(p);(f/'case.npz').write_bytes(b'new')
   with self.assertRaises(ValueError):quarantine(p,proof)
 def test_bad_report_blocks_cleanup(self):
  with TemporaryDirectory() as d:
   p=Path(d);self.case(p);(p/'results/broken.json').write_text('{')
   with self.assertRaises(ValueError):plan(p)
 def test_status_repair(self):
  with TemporaryDirectory() as d:
   p=Path(d);r=p/'results/comsol/old';r.mkdir(parents=True);(r/'.run.lock').touch();write_json(r/'status.json',dict(state='running',pairs={'1':{'IS':{'state':'complete'},'PUMP':{'state':'running'}}}))
   self.assertEqual(audit(p)[0]['state'],'running');self.assertEqual(audit(p,repair=True)[0]['state'],'interrupted');self.assertEqual(read_json(r/'status.json')['pairs']['1']['IS']['state'],'complete')
 def test_paths_cannot_escape(self):
  with TemporaryDirectory() as d:
   with self.assertRaises(ValueError):checked(Path(d)/'../outside',d)

 def test_failed_move_rolls_back_previous_cases(self):
  from unittest.mock import patch
  with TemporaryDirectory() as d:
   p=Path(d);a=self.case(p,'a');b=self.case(p,'b');proof=plan(p);rename=Path.rename
   def fail_second(path,target):
    if path==b:raise OSError('file is busy')
    return rename(path,target)
   with patch.object(Path,'rename',fail_second),self.assertRaises(OSError):quarantine(p,proof)
   self.assertTrue(a.exists());self.assertTrue(b.exists())
