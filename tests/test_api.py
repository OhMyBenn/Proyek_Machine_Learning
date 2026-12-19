from io import BytesIO
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import app
from tests.test_features import photo


class Stub:
    classes_ = ['Old','Ripe','Unripe']

    def predict(self, x):
        return ['Ripe']

    def predict_proba(self, x):
        return np.array([[.12,.82,.06]])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()
        bundle = dict(model=Stub(), img_size=128, denoise='gaussian')
        replace = patch.multiple(app, BUNDLE=bundle, PHOTO_MODELS=None, GALLERY=None,
                                 COMPARISON=None, CHART=None)
        replace.start()
        self.addCleanup(replace.stop)

    def post(self, raw, name='foto.png'):
        response = self.client.post('/predict',data={'image':(BytesIO(raw),name)})
        self.addCleanup(response.request.input_stream.close)
        self.addCleanup(response.close)
        return response

    def test_no_model(self):
        with patch.object(app,'BUNDLE',None):
            self.assertEqual(self.client.get('/').status_code,200)
            self.assertEqual(self.post(b'').status_code,503)

    def test_invalid(self):
        for raw in [b'',b'teks',b'\x89PNG\r\n\x1a\n']:
            self.assertEqual(self.post(raw).status_code,400)
        self.assertEqual(self.post(b'abc','file.txt').status_code,400)
        self.assertEqual(self.post(b'x'*(app.MAX_BYTES+1)).status_code,413)
        self.assertEqual(self.client.post('/predict').status_code,400)

    def test_blank(self):
        for n in [0,255]:
            response = self.post(cv2.imencode('.png',np.full_like(photo(),n))[1].tobytes())
            self.assertEqual(response.status_code,422)
            self.assertNotIn('label',response.json)
            self.assertFalse(response.json['segmentation_ok'])

    def test_kernel_predictions(self):
        comparators = {'linear':Stub(), 'rbf':Stub()}
        with patch.dict(app.BUNDLE, comparators=comparators):
            response = self.post(cv2.imencode('.png', photo())[1].tobytes())
            self.assertEqual(response.json['kernel_predictions'], {'linear':'Ripe', 'rbf':'Ripe'})
            self.assertEqual(response.json['label'], 'Ripe')

    def test_success(self):
        r = self.post(cv2.imencode('.png',photo())[1].tobytes())
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json['prediction_score'],r.json['class_scores'][r.json['label']])
        self.assertNotIn('accuracy',r.json)
        self.assertEqual(len(r.json['glcm']),6)
        self.assertEqual(len(r.json['stages']),4)
