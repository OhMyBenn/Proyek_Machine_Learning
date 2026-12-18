from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import cv2
import numpy as np
from audit import audit
from experiments import folds


class DataTests(unittest.TestCase):
    def test_priority_and_jfif(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, split in enumerate(['train','val','test']):
                folder = root/split/'Old'
                folder.mkdir(parents=True)
                for j in [0, i+1]:
                    photo = np.random.default_rng(j).integers(0, 255, (48,48,3), dtype=np.uint8)
                    (folder/f'{j}.jfif').write_bytes(cv2.imencode('.jpg',photo)[1].tobytes())
            rows = audit(root, root/'audit')
            self.assertEqual(4, len(rows))
            self.assertEqual(4, len(set(r['sha256'] for r in rows)))
            self.assertEqual(['test'], [r['split'] for r in rows if r['path'].endswith('0.jfif')])
            self.assertEqual({'train','val','test'}, set(r['split'] for r in rows))

    def test_similar_and_conflicting(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root/'train'/'Ripe'
            b = root/'val'/'Ripe'
            a.mkdir(parents=True)
            b.mkdir(parents=True)
            img = np.random.default_rng(5).integers(0, 240, (64,64,3), dtype=np.uint8)
            cv2.imwrite(str(a/'a.png'), img)
            cv2.imwrite(str(b/'b.png'), img+1)
            kept = audit(root, root/'audit')
            self.assertEqual(['val'], [r['split'] for r in kept])
            folder = root/'val'/'Old'
            folder.mkdir()
            cv2.imwrite(str(folder/'c.png'),img)
            with self.assertRaisesRegex(ValueError, 'bertentangan'):
                audit(root, root/'audit')

    def test_folds(self):
        groups = np.repeat(np.arange(20),4)
        original = np.arange(len(groups))%2 == 0
        data = dict(groups=groups, original=original, y=groups%2)
        all_val = []
        for train, val in folds(data, 42):
            self.assertFalse(set(groups[train]) & set(groups[val]))
            self.assertTrue(original[val].all())
            self.assertTrue((~original[train]).any())
            all_val.extend(val)
        np.testing.assert_array_equal(sorted(all_val), np.flatnonzero(original))