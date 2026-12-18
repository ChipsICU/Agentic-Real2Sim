"""Offline archive-integrity checks, without simulator or Agent claims."""
from pathlib import Path
import tempfile
import unittest
import zipfile

from object_builder.delivery import verify_archive, export
from object_builder.io_utils import manifest, write


class ArchiveTests(unittest.TestCase):
    def test_offline_export_commits_to_delivery_not_evidence_directory(self):
        """Synthetic accepted state checks filesystem transactions, not Isaac."""
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            candidate=run/'revisions/r0001';candidate.mkdir(parents=True)
            write(candidate/'geometry.json',{'meshes':[]})
            manifest(candidate)
            validation=run/'validations/v0001';validation.mkdir(parents=True)
            (validation/'object.usda').write_text('#usda 1.0\n')
            write(validation/'report.json',{'status':'PASS','mode':'independent_reopen'})
            (validation/'worker_source').mkdir()
            manifest(validation)
            (run/'inputs').mkdir();(run/'reviews').mkdir()
            write(run/'input.json',{})
            state={'accepted':'r0001','status':'ACCEPTED','producers':[],
                   'validations':[{'revision':'r0001','path':'validations/v0001'}]}
            with patch('object_builder.workflow.status',return_value=state):
                result=export(run)
                self.assertEqual(Path(result['path']),run/'delivery-r0001')
                self.assertTrue((run/'delivery-r0001/evidence/v0001/report.json').is_file())
                self.assertFalse((run/'delivery-r0001.incomplete').exists())
                self.assertEqual(export(run),result)

    def test_detects_changed_bytes_and_missing_members(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'bundle';root.mkdir()
            (root/'object.usda').write_text('synthetic integrity fixture')
            manifest(root)
            archive=root.with_suffix('.zip')
            def write_archive(changed=False, omit=False):
                with zipfile.ZipFile(archive,'w') as z:
                    z.write(root/'manifest.json','manifest.json')
                    if not omit:
                        z.writestr('object.usda','changed' if changed else (root/'object.usda').read_text())
            write_archive();verify_archive(root,archive)
            write_archive(changed=True)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verify_archive(root,archive)
            write_archive(omit=True)
            with self.assertRaisesRegex(ValueError,'inventory mismatch'):verify_archive(root,archive)

    def test_manifest_itself_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'bundle';root.mkdir();manifest(root)
            archive=root.with_suffix('.zip')
            with zipfile.ZipFile(archive,'w') as z:z.writestr('manifest.json','{}')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verify_archive(root,archive)

if __name__=='__main__':unittest.main()
