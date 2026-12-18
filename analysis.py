"""Galeri kesalahan, contoh kelas, dan simulasi gangguan untuk evaluasi."""
from pathlib import Path
import argparse
import csv
import numpy as np
import cv2
import joblib
import skimage
from audit import read_image, write_csv
from preprocessing import preprocess, augment
from evaluate import evaluate, stress
from features import surface_features
import matplotlib.pyplot as plt


def gallery(root, out, bundle, split):
    def load(name):
        with (out/name).open(encoding='utf8') as fh:
            return list(csv.DictReader(fh))
    rows = load(split+'/predictions.csv')
    errors = [r for r in rows if r['actual'] != r['predicted']]
    size, den = bundle['img_size'], bundle['denoise']
    diagnostics = []
    for r in rows:
        _, img, mask, _ = preprocess(read_image(root/r['path']), size, den)
        if r['predicted'] == 'Ditolak':
            continue
        red, green, edge, _, _, texture = surface_features(img, mask)
        diagnostics.append(dict(path=r['path'], actual=r['actual'], predicted=r['predicted'],
                                red=red, green=green, edge=edge, texture=texture, area=r['area']))
    if diagnostics:
        write_csv(out/'diagnostics.csv', diagnostics, list(diagnostics[0]))
    if errors:
        # Batasi gambar komposit untuk dataset yang besar. CSV menyimpan semua kasus.
        errors = errors[:64]
        cols = 4
        fig, axes = plt.subplots((len(errors)+cols-1)//cols, cols, squeeze=False,
                                 figsize=(12, 2.1*((len(errors)+cols-1)//cols)), layout='constrained')
        for ax in axes.flat:
            ax.axis('off')
        for ax, r in zip(axes.flat, errors):
            original, _, mask, _ = preprocess(read_image(root/r['path']), size, den)
            ax.imshow(cv2.cvtColor(np.hstack([original, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]),
                                   cv2.COLOR_BGR2RGB))
            ax.set_title(f"{r['actual']} → {r['predicted']} · {r['area']}%", fontsize=10)
        fig.savefig(out/'errors.png', dpi=125)
        plt.close(fig)
    manifest = load('manifest.csv')
    train = [r for r in manifest if r['split']=='train' and r['status']=='pakai']
    fig, axes = plt.subplots(len(bundle['classes']), 5, figsize=(10, 2*len(bundle['classes'])),
                             layout='constrained')
    for axs, c in zip(axes, bundle['classes']):
        path = next(r['path'] for r in train if r['label']==c)
        base, filtered, mask, masked = preprocess(read_image(root/path), size, den)
        for a, img, title in zip(axs, [base, augment(base, np.random.default_rng(42)),filtered,mask,masked],
                                 [c, 'Contoh augmentasi', 'Denoising asli', 'Mask', 'Area fitur']):
            a.imshow(img if img.ndim==2 else img[:,:,::-1], cmap='gray')
            a.set_title(title, fontsize=10)
            a.axis('off')
    fig.savefig(out/'contoh_preprocessing.png', dpi=140)
    plt.close(fig)
    return [dict(path=r['path'], label=r['actual']) for r in rows]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=Path('outputs'))
    parser.add_argument('--stress', action='store_true')
    args = parser.parse_args()
    out = args.out_dir
    model = joblib.load(out/'svm_tomato.joblib')
    rows = gallery(args.data_dir, out, model, model['metrics']['split'])
    if args.stress:
        source = Path(skimage.__file__).parent/'data'
        examples = [dict(path=p.name, label='NonTomat') for p in sorted(source.glob('*.png'))]
        if examples:
            evaluate(model, examples, source, out, 'non_tomat')
        stress(model, args.data_dir, rows, out)
