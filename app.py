"""Server lokal. Semua berkas diproses per permintaan."""
import argparse
import base64
from io import BytesIO
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from dataset import IMG_EXT
from inference import identify, Rejected

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get('MODEL_PATH', BASE/'outputs'/'svm_tomato.joblib'))
MAX_MB = 8
MAX_BYTES = MAX_MB * 1024**2
CLASS_INFO = {'Unripe':'Belum matang', 'Ripe':'Matang', 'Old':'Terlalu matang'}
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_BYTES + 65536
BUNDLE = joblib.load(MODEL_PATH) if MODEL_PATH.is_file() else None


def data_uri(img):
    ok, encoded = cv2.imencode('.png', img)
    if not ok:
        raise ValueError('Pratinjau tidak tersedia')
    return 'data:image/png;base64,' + base64.b64encode(encoded).decode()


@app.get('/')
def index():
    return render_template('index.html', ready=BUNDLE is not None, max_mb=MAX_MB,
                           metrics=BUNDLE.get('metrics', {}) if BUNDLE else {})


def decode(raw):
    if not raw:
        raise ValueError('Berkas kosong.')
    try:
        with Image.open(BytesIO(raw)) as header:
            if header.format not in ('JPEG','PNG','BMP','WEBP') or header.width * header.height > 25000000:
                raise ValueError('Gunakan JPEG, PNG, BMP atau WebP hingga 25 megapiksel.')
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except (UnidentifiedImageError, OSError, SyntaxError, cv2.error, Image.DecompressionBombError) as exc:
        raise ValueError('Gambar tidak bisa dibaca.') from exc
    if img is None or min(img.shape[:2]) < 32:
        raise ValueError('Gambar rusak atau dimensinya kurang dari 32 piksel.')
    return img


@app.post('/predict')
def predict():
    if BUNDLE is None:
        return jsonify(error='Latih model lalu mulai ulang aplikasi.'), 503
    file = request.files.get('image')
    if not file or Path(file.filename).suffix.lower() not in IMG_EXT:
        return jsonify(error='Pilih berkas gambar yang didukung.'), 400
    raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        file.close()
        return too_large(None)
    start = time.perf_counter()
    try:
        result, x, stages = identify(BUNDLE, decode(raw))
    except Rejected as exc:
        return jsonify(error=str(exc), segmentation_ok=exc.segmentation_ok, mask_area=round(exc.area*100, 2)), 422
    except (ValueError, cv2.error) as exc:
        return jsonify(error=str(exc) if isinstance(exc, ValueError) else 'Format gambar rusak.'), 400
    if BUNDLE.get('comparators'):
        result['kernel_predictions'] = {
            key: str(model.predict(x.reshape(1, -1))[0])
            for key, model in BUNDLE['comparators'].items()
        }
    result.update(label_info=CLASS_INFO.get(result['label'], ''),
                  stages=[dict(title=t, src=data_uri(im)) for t, im in zip(
                      ['Ukuran baku', 'Denoising', 'Mask', 'Segmentasi'], stages)],
                  hsv=dict(H=x[9:25].tolist(), S=x[25:33].tolist(), V=x[33:41].tolist()),
                  glcm=x[41:].reshape(6,3).tolist(),
                  seconds=round(time.perf_counter()-start, 3))
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error=f'Maksimal {MAX_MB} MB per berkas.'), 413


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False)