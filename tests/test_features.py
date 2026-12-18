import unittest
import cv2
import numpy as np
from features import feature_names, surface_features
from inference import describe, Rejected
from train import fit_reference


def photo(color=(25,45,210)):
    img = np.full((128,128,3),230,np.uint8)
    cv2.circle(img,(64,64),45,color,-1)
    cv2.circle(img,(52,54),12,(80,100,245),-1)
    return img


class FeatureTests(unittest.TestCase):
    def test_features(self):
        x, (_,den,mask,_) = describe(photo(), 128, 'gaussian')
        self.assertEqual(len(x),len(feature_names()))
        self.assertEqual(len(x),59)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(len(surface_features(den,mask)),6)
        for hist in [x[9:25],x[25:33],x[33:41]]:
            self.assertAlmostEqual(1,hist.sum())

    def test_mask(self):
        for img in [photo((255,10,20)), np.zeros_like(photo()), np.full_like(photo(),255)]:
            with self.assertRaises(Rejected):
                describe(img,128,'gaussian')

    def test_reference(self):
        ref = fit_reference(np.random.default_rng(17).normal(size=(40,59)))
        z = ref['scaler'].transform(np.full((1,59),100))
        self.assertGreater(ref['tree'].query(z)[0][0], ref['threshold'])