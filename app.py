"""Web frontend sederhana untuk identifikasi tingkat kematangan tomat.

Alur: upload gambar -> resize -> denoising -> segmentasi/masking -> HSV + GLCM -> SVM RBF.
Jalankan:  python app.py   lalu buka http://127.0.0.1:5000
Model dibaca dari outputs/svm_tomato.joblib (hasil `python train.py`).
"""
import argparse
import base64
import json
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from features import extract_features
from preprocessing import preprocess

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE / "outputs" / "svm_tomato.joblib"))
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_MB = 8

# Keterangan tampilan per kelas (ubah di sini jika ingin istilah lain)
CLASS_INFO = {
    "Unripe": "Belum matang",
    "Ripe": "Matang",
    "Old": "Terlalu matang / tua",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024


def load_model():
    if not MODEL_PATH.exists():
        return None, {}
    bundle = joblib.load(MODEL_PATH)
    metrics_file = MODEL_PATH.with_name("metrics.json")
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
    return bundle, metrics


BUNDLE, METRICS = load_model()


def to_data_uri(img, ext=".jpg"):
    ok, buf = cv2.imencode(ext, img)
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def class_scores(model, x):
    """Return (classes, skor 0-1 yang dijumlah = 1, jenis skor).

    - Model dilatih dengan --probability  -> predict_proba (probabilitas terkalibrasi).
    - Model tanpa probabilitas            -> softmax dari decision_function
      (perkiraan relatif antar kelas, bukan probabilitas sebenarnya).
    """
    classes = [str(c) for c in model.classes_]
    if hasattr(model, "predict_proba"):
        return classes, np.asarray(model.predict_proba(x)[0], dtype=float), "probabilitas"
    d = np.atleast_1d(np.asarray(model.decision_function(x)[0], dtype=float))
    if len(d) == 1:  # kasus 2 kelas
        d = np.array([-d[0], d[0]])
    e = np.exp(d - d.max())
    return classes, e / e.sum(), "skor"


@app.get("/")
def index():
    return render_template(
        "index.html",
        model_ready=BUNDLE is not None,
        classes=[str(c) for c in BUNDLE["classes"]] if BUNDLE else [],
        class_info=CLASS_INFO,
        model_accuracy=METRICS.get("accuracy"),
        max_mb=MAX_MB,
    )


@app.post("/predict")
def predict():
    if BUNDLE is None:
        return jsonify(error="Model belum ada. Jalankan `python train.py` terlebih dahulu."), 503

    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(error="Pilih gambar terlebih dahulu."), 400
    if Path(file.filename).suffix.lower() not in ALLOWED_EXT:
        return jsonify(error="Format tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP."), 400

    # gambar dibaca dari memori, tidak disimpan ke disk
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="File tidak dapat dibaca sebagai gambar."), 400

    t0 = time.perf_counter()
    resized, denoised, mask, masked = preprocess(img, BUNDLE["img_size"], BUNDLE["denoise"])
    x = extract_features(masked, mask).reshape(1, -1)
    model = BUNDLE["model"]
    label = str(model.predict(x)[0])
    classes, scores, kind = class_scores(model, x)
    elapsed = time.perf_counter() - t0

    confidence = float(scores[classes.index(label)]) * 100
    area = float((mask > 0).mean()) * 100
    order = np.argsort(-scores)

    return jsonify(
        label=label,
        label_info=CLASS_INFO.get(label, ""),
        accuracy=round(confidence, 2),            # akurasi (keyakinan) identifikasi ini, dalam %
        score_kind=kind,
        model_accuracy=None if METRICS.get("accuracy") is None else round(METRICS["accuracy"] * 100, 2),
        class_scores=[{"label": classes[i], "info": CLASS_INFO.get(classes[i], ""),
                       "percent": round(float(scores[i]) * 100, 2)} for i in order],
        mask_area=round(area, 1),
        seconds=round(elapsed, 2),
        stages=[
            {"title": "Resize", "src": to_data_uri(resized)},
            {"title": "Denoising", "src": to_data_uri(denoised)},
            {"title": "Mask", "src": to_data_uri(mask, ".png")},
            {"title": "Segmentasi", "src": to_data_uri(masked)},
        ],
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f"Ukuran file terlalu besar (maksimal {MAX_MB} MB)."), 413


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    if BUNDLE is None:
        print(f"[!] Model tidak ditemukan di {MODEL_PATH}. Jalankan `python train.py` dulu.")
    app.run(host=a.host, port=a.port, debug=False)