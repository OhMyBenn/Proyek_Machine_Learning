"""Prediksi tingkat kematangan dari satu atau beberapa citra tomat.
Contoh: python predict.py foto1.jpg foto2.jpg --model outputs/svm_tomato.joblib"""
import argparse

import cv2
import joblib
import numpy as np

from features import extract_features
from preprocessing import preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="outputs/svm_tomato.joblib")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    model = bundle["model"]
    for path in a.images:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path}: gagal dibaca")
            continue
        _, _, mask, masked = preprocess(img, bundle["img_size"], bundle["denoise"])
        x = extract_features(masked, mask).reshape(1, -1)
        print(f"{path}: {model.predict(x)[0]}")


if __name__ == "__main__":
    main()
