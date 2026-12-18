"""Uji integrasi kecil tanpa Kaggle dan tanpa model tersimpan."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
import cv2
import joblib
import numpy as np
from prepare import arguments, prepare
from train import finish
from evaluate import evaluate
from tests.test_features import photo


class PipelineTests(unittest.TestCase):
    def test_calibration_and_distinct_holdouts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            colors = {'Old':(26,35,148), 'Ripe':(20,36,226), 'Unripe':(24,177,40)}
            for split, count in [('train', 10), ('val', 2), ('test', 3)]:
                for label, color in colors.items():
                    target = root/split/label
                    target.mkdir(parents=True)
                    for i in range(count):
                        image = np.roll(photo(color), (i-5)*2, axis=1)
                        jitter = rng.normal(0, 10, image.shape)
                        image = np.clip(image+jitter, 0, 255).astype('uint8')
                        cv2.imwrite(str(target/f'{i}.png'), image)
            out = root/'result'
            args = arguments().parse_args(['--data_dir',str(root),'--out_dir',str(out),
                                           '--denoise','gaussian','--probability','--n_jobs','1'])
            rows, features = prepare(args)
            finish(args,rows,features)
            bundle = joblib.load(out/'svm_tomato.joblib')
            m = json.loads((out/'metrics.json').read_text())
            self.assertEqual(m['split'],'test')
            self.assertEqual(m['evaluations']['val']['n_test_images'],6)
            self.assertEqual(m['n_test_images'],9)
            self.assertIn('brier',m)
            self.assertEqual(set(bundle['comparators']), {'linear','rbf'})
            comparison = m['kernels']
            self.assertEqual(comparison['n_images'], 30)
            for key in bundle['comparators']:
                self.assertEqual(len(comparison[key]['folds']), 5)
                self.assertEqual(np.sum(comparison[key]['confusion']), 30)
            self.assertTrue(hasattr(bundle['model'],'predict_proba'))
            cv2.imwrite(str(root/'black.png'), np.zeros((128,128,3),np.uint8))
            negative = evaluate(bundle,[dict(path='black.png', label='NonTomat')],root,out,'external')
            self.assertEqual(negative['non_tomato_rejected'],1)
            self.assertIsNone(negative['accuracy'])