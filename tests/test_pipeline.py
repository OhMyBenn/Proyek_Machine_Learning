"""Uji integrasi kecil tanpa Kaggle dan tanpa model tersimpan."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import base64
from io import BytesIO
import json
import cv2
import joblib
import numpy as np
from prepare import arguments, prepare
from train import finish
from evaluate import evaluate
from tests.test_features import photo
from accuracy_comparison import load_comparison, PNG
from photo_comparison import load_gallery, region_features, compare_photo
from inference import describe
from unittest.mock import patch


class PipelineTests(unittest.TestCase):
    def test_removing_blocks_keeps_the_original_features(self):
        x, stages = describe(photo(), 128, 'gaussian')
        original = stages[2].copy()
        values, regions = region_features(x, stages)
        np.testing.assert_array_equal(stages[2], original)
        np.testing.assert_array_equal(x, values[0])
        self.assertEqual(values.shape, (len(regions)+1, 59))
        self.assertGreater(len(regions), 1)
        self.assertTrue(np.isfinite(values).all())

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
            report, png = load_comparison(out/'svm_tomato.joblib')
            self.assertEqual(sum(report['fold_sizes']), 30)
            self.assertEqual(report['n_features'], 59)
            self.assertEqual(len(report['logistic']['folds']), 5)
            self.assertEqual(report['rbf']['folds'], [f['accuracy'] for f in comparison['rbf']['folds']])
            for model in ('logistic', 'rbf'):
                self.assertAlmostEqual(report[model]['mean'], np.mean(report[model]['folds']))
            self.assertAlmostEqual(report['delta_pp'], 100*(report['rbf']['mean']-report['logistic']['mean']))
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR))
            import app
            meta, gallery = load_gallery(out/'svm_tomato.joblib')
            self.assertEqual(meta['split'], 'test')
            self.assertEqual(meta['logistic'][0].n_samples_seen_, 30)
            self.assertTrue(gallery.startswith(b'\x89PNG'))
            with patch.multiple(app, BUNDLE=bundle, PHOTO_MODELS=meta, GALLERY=gallery):
                client = app.app.test_client()
                self.assertIn('id="photo-gallery"', client.get('/').get_data(as_text=True))
                self.assertEqual(client.get('/perbandingan_foto.png').data, gallery)
                example = meta['examples'][0]
                photo_path = root/example['path']
                x, stages = describe(cv2.imread(str(photo_path)), 128, 'gaussian')
                sample = compare_photo(x, stages, meta['logistic'], bundle['comparators']['rbf'])
                for overlay in sample['images'][-2:]:
                    self.assertFalse(overlay[stages[2]==0].any())
                response = client.post('/predict', data={'image':(BytesIO(photo_path.read_bytes()),'test.png')})
                self.assertEqual(response.status_code, 200)
                result = response.json['photo_comparison']
                self.assertEqual(result['logistic'], example['logistic'])
                self.assertEqual(result['rbf'], response.json['kernel_predictions']['rbf'])
                image = base64.b64decode(result['src'].split(',',1)[1])
                self.assertTrue(image.startswith(b'\x89PNG'))
            with patch.multiple(app, BUNDLE=bundle, PHOTO_MODELS=None, GALLERY=None):
                self.assertNotIn('id="photo-gallery"', client.get('/').get_data(as_text=True))
                self.assertEqual(client.get('/perbandingan_foto.png').status_code, 404)
            with patch.multiple(app, BUNDLE=bundle, COMPARISON=report, CHART=png):
                client = app.app.test_client()
                self.assertIn('id="accuracy-chart"', client.get('/').get_data(as_text=True))
                response = client.get('/perbandingan_akurasi.png')
                self.assertEqual(response.mimetype, 'image/png')
                self.assertEqual(response.data, png)
            with patch.multiple(app, BUNDLE=bundle, COMPARISON=None, CHART=None):
                self.assertNotIn('id="accuracy-chart"', client.get('/').get_data(as_text=True))
                self.assertEqual(client.get('/perbandingan_akurasi.png').status_code, 404)
            (out/PNG).write_bytes(b'invalid')
            self.assertEqual(load_comparison(out/'svm_tomato.joblib'), (None, None))
            self.assertTrue(hasattr(bundle['model'],'predict_proba'))
            cv2.imwrite(str(root/'black.png'), np.zeros((128,128,3),np.uint8))
            negative = evaluate(bundle,[dict(path='black.png', label='NonTomat')],root,out,'external')
            self.assertEqual(negative['non_tomato_rejected'],1)
            self.assertIsNone(negative['accuracy'])
