from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock
from unittest.mock import patch
import unittest
from linbo3.artifacts import file_hash, write_manifest
from linbo3.comsol_models.cache import FieldCache
from linbo3.comsol_models.sbend import sections
from linbo3.comsol_models.single.solver import _import_project_materials

class PortableMaterials(unittest.TestCase):
    def test_sbend_prefers_exact_cache_and_accepts_verified_crlf_history(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            silica, template = root / "silica.txt", root / "template.mph"
            template.write_bytes(b"fixed template")
            cache = FieldCache(root / "fields")
            with patch.object(sections, "SILICA", silica):
                request = (template, .8, 6.8, False, 8, 2.15)
                silica.write_bytes(b"1 1.45\r\n2 1.46\r\n")
                historical = cache.section(*request)
                historical.folder.mkdir(parents=True)
                historical.path.write_bytes(b"saved fields")
                write_manifest(historical.manifest, dict(historical.settings, sha256=file_hash(historical.path)))
                silica.write_bytes(b"1 1.45\n2 1.46\n")
                self.assertEqual(cache.section(*request).path, historical.path)
                current = sections.Section(cache.root, *request[1:], model_path=template)
                current.folder.mkdir()
                current.path.write_bytes(b"new fields")
                write_manifest(current.manifest, dict(current.settings, sha256=file_hash(current.path)))
                self.assertEqual(cache.section(*request).path, current.path)
                silica.write_bytes(b"1 1.45\n2 1.47\n")
                self.assertIsNone(cache.checksum(cache.section(*request)))

    def test_relative_filenames_after_project_rename(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'renamed project';root.mkdir()
            for name in ['n_SiO2.txt','no_LiNbO3.txt','ne_LiNbO3.txt']:(root/name).write_text('1 2')
            model=MagicMock()
            functions={tag:MagicMock() for tag in ['int1','int2','int3']}
            model.java.component.return_value.func.side_effect=lambda tag:functions[tag]
            _import_project_materials(model,root/'model.mph')
            model.java.modelPath.assert_called_once_with(str(root.resolve()))
            for tag,name in zip(functions,['n_SiO2.txt','no_LiNbO3.txt','ne_LiNbO3.txt']):
                functions[tag].set.assert_called_once_with('filename',name)
                functions[tag].importData.assert_called_once_with()
    def test_missing_file_fails_before_model_changes(self):
        with TemporaryDirectory() as tmp:
            model=MagicMock()
            with self.assertRaises(FileNotFoundError):_import_project_materials(model,Path(tmp)/'model.mph')
            model.java.modelPath.assert_not_called()
