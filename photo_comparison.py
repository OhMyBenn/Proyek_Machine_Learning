"""Galeri validasi dan perbandingan prediksi per foto pada fitur yang sama."""
import argparse
import csv
import hashlib
from io import BytesIO
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

from accuracy_comparison import logistic_model
from features import extract_features
from inference import describe

PNG = 'perbandingan_foto.png'
MODEL = 'pembanding_foto.joblib'


def region_features(x, stages, grid=7):
    """Keluarkan satu blok mask per giliran. Segmentasi lainnya tetap."""
    _, _, mask, masked = stages
    h, w = mask.shape
    rows = [x]
    regions = []
    for r in range(grid):
        for c in range(grid):
            region = np.s_[r*h//grid:(r+1)*h//grid, c*w//grid:(c+1)*w//grid]
            if not mask[region].any():
                continue
            remaining = mask.copy()
            remaining[region] = 0
            if remaining.any():
                rows.append(extract_features(masked, remaining))
                regions.append(region)
    return np.asarray(rows), regions


def sensitivity(model, values, regions, stages):
    """Warna menunjukkan perubahan absolut skor keputusan kelas prediksi awal."""
    label = model.predict(values[:1])[0]
    scores = model.decision_function(values)
    if scores.ndim == 2:
        scores = scores[:, list(model.classes_).index(label)]
    effect = np.abs(scores[1:] - scores[0])
    strength = np.zeros(stages[2].shape, dtype=np.float32)
    peak = effect.max(initial=0)
    if peak > 1e-10:
        for region, change in zip(regions, effect):
            strength[region] = change / peak
    strength[stages[2] == 0] = 0
    # Latar abu-abu membedakan penanda kuning dari warna asli tomat.
    gray = cv2.cvtColor(stages[3], cv2.COLOR_BGR2GRAY)[..., None]
    weight = strength[..., None] * .88
    overlay = gray * .79 * (1 - weight) + np.array([8, 208, 255]) * weight
    return str(label), overlay.astype(np.uint8)


def compare_photo(x, stages, logistic, rbf, actual=None):
    values, regions = region_features(x, stages)
    left, right = [sensitivity(m, values, regions, stages) for m in (logistic, rbf)]
    return dict(actual=actual, logistic=left[0], rbf=right[0],
                images=[stages[0], stages[2], stages[3], left[1], right[1]])


def render_gallery(rows, split=None):
    """Buat PNG dalam memori agar foto unggahan tidak ditulis ke disk."""
    from matplotlib import get_data_path
    fonts = Path(get_data_path())/'fonts'/'ttf'
    width, top, step = 1552, 166, 348
    height = top + step*len(rows) + 94
    canvas = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    ink, muted, blue, green = '#17372f', '#48625a', '#355aa0', '#087556'

    def text(x, y, label, size=23, color=ink, bold=False, anchor='mm'):
        file = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        font = ImageFont.truetype(str(fonts/file), size)
        draw.text((x,y), label, font=font, fill=color, anchor=anchor)

    text(32, 42, 'Prediksi kematangan pada foto yang sama', 36, ink, True, 'lm')
    source = {'val':'Validasi', 'test':'Uji'}.get(split, 'Foto unggahan')
    text(width-32, 42, source, 24, muted, True, 'rm')
    draw.line((32, 80, width-32, 80), fill='#d6e2dc', width=2)
    headings = [('Foto masukan', 'Ukuran baku', ink), ('Mask', 'Area objek', ink),
                ('Area fitur', 'HSV + GLCM', ink), ('Tanpa kernel', 'Regresi logistik', blue),
                ('Dengan kernel', 'SVM RBF', green)]
    for j, (title, sub, color) in enumerate(headings):
        center = 176 + 300*j
        text(center, 111, title, 26, color, True)
        text(center, 142, sub, 21, muted)
    for i, row in enumerate(rows):
        y = top + step*i
        for j, img in enumerate(row['images']):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            tile = Image.fromarray(rgb).resize((288,288), Image.Resampling.BILINEAR)
            canvas.paste(tile, (32+300*j,y))
        actual = row['actual']
        if actual:
            text(176, y+314, 'Asli · '+actual, 23, ink, True)
        for j, key, color in [(3,'logistic',blue), (4,'rbf',green)]:
            label = row[key]
            if actual:
                label += ' · Benar' if label == actual else ' · Salah'
            text(176+300*j, y+314, label, 23, color, True)
    y = height - 94
    draw.rectangle((32,y,width-32,height-12), fill='#f0f5f2')
    draw.rectangle((56,y+17,79,y+40), fill='#ffd008')
    text(96, y+28, 'Kuning lebih pekat berarti skor prediksi lebih berubah saat blok itu dikeluarkan dari area fitur.',
         22, ink, True, 'lm')
    text(96, y+60, 'Skala warna dihitung terpisah untuk setiap foto dan model. Gunakan label di bawah gambar untuk melihat prediksi.',
         21, muted, anchor='lm')
    buf = BytesIO()
    canvas.save(buf, format='PNG', compress_level=3)
    return buf.getvalue()


def save_gallery(data, bundle, root, out):
    from audit import read_image
    selected = data['original']
    x = data['X'][selected]
    ref = bundle['reference']
    if x.shape != ref['tree'].data.shape or not np.allclose(ref['scaler'].transform(x), ref['tree'].data):
        raise ValueError('Model dan train.npz harus berasal dari pelatihan yang sama.')
    with threadpool_limits(limits=1, user_api='blas'):
        logistic = logistic_model().fit(x, data['y'][selected])
    rbf = bundle['comparators']['rbf']
    split = bundle['metrics']['split']
    with (out/split/'predictions.csv').open(encoding='utf8') as handle:
        accepted = [r for r in csv.DictReader(handle) if r['predicted'] != 'Ditolak']

    # Prioritaskan buah utuh dan paling banyak satu contoh yang sengaja berbeda.
    chosen, found_difference = [], False
    for label in bundle['classes']:
        candidates = [r for r in accepted if r['actual'] == label]
        if not candidates:
            continue
        candidates.sort(key=lambda r: abs(float(r['area'])-42))
        choices = []
        for item in candidates[:12]:
            v, stages = describe(read_image(root/item['path']), bundle['img_size'], bundle['denoise'])
            mask = stages[2]
            border = np.count_nonzero(mask[[0,-1],:]) + np.count_nonzero(mask[:,[0,-1]])
            diff = logistic.predict(v[None])[0] != rbf.predict(v[None])[0]
            contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                          key=cv2.contourArea)
            solidity = cv2.contourArea(contour) / max(1, cv2.contourArea(cv2.convexHull(contour)))
            rank = (border > 0, not (diff and not found_difference), border, -solidity)
            choices.append((rank, v, stages, item['path'], diff))
        _, v, stages, name, diff = min(choices, key=lambda entry: entry[0])
        found_difference |= diff
        row = compare_photo(v, stages, logistic, rbf, label)
        row['path'] = name
        chosen.append(row)
    if not chosen:
        raise ValueError('Tidak ada contoh evaluasi yang lolos.')
    png = render_gallery(chosen, split)
    (out/PNG).write_bytes(png)
    examples = [{k:v for k,v in row.items() if k != 'images'} for row in chosen]
    joblib.dump(dict(logistic=logistic, examples=examples, split=split,
                     model_hash=hashlib.sha256((out/'svm_tomato.joblib').read_bytes()).digest(),
                     png_hash=hashlib.sha256(png).digest()), out/MODEL, compress=3)
    print('Perbandingan foto', out/PNG, examples, flush=True)


def load_gallery(model_path):
    folder = model_path.parent
    if not (folder/MODEL).is_file():
        return None, None
    try:
        meta = joblib.load(folder/MODEL)
        if meta['model_hash'] != hashlib.sha256(model_path.read_bytes()).digest():
            return None, None
        png = (folder/PNG).read_bytes() if (folder/PNG).is_file() else b''
        return meta, png if hashlib.sha256(png).digest() == meta['png_hash'] else None
    except (OSError, EOFError, ValueError, TypeError, KeyError):
        return None, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    model = joblib.load(args.out_dir/'svm_tomato.joblib')
    with np.load(args.out_dir/'train.npz') as cache:
        save_gallery(cache, model, args.data_dir, args.out_dir)
