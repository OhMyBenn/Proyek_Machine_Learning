"""Ekstraksi fitur tanpa memakai data uji untuk memilih parameter."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from joblib import Parallel, delayed
from audit import audit, read_image, write_csv
from dataset import DEFAULT_CLASSES, download_dataset
from preprocessing import augment, resize
from inference import Rejected, describe
from features import extract_features, surface_features


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', type=Path)
    ap.add_argument('--out_dir', type=Path, default=Path('outputs'))
    ap.add_argument('--img_size', type=int, default=128)
    ap.add_argument('--n_aug', type=int, default=1)
    ap.add_argument('--denoise', default='nlm', choices=['nlm','bilateral','median','gaussian'])
    ap.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES)
    ap.add_argument('--test_size', type=float, default=.2)
    ap.add_argument('--max_per_class', type=int, default=0)
    ap.add_argument('--probability', action='store_true')
    ap.add_argument('--n_jobs', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    return ap


def extract_train(row, args):
    img = resize(read_image(args.data_dir / row['path']), args.img_size)
    rng = np.random.default_rng(args.seed + int(row['sha256'][:8], 16))
    results = []
    for i in range(args.n_aug + 1):
        variant = augment(img, rng) if i else img
        try:
            x, (_, den, mask, _) = describe(variant, args.img_size, args.denoise)
        except Rejected as error:
            if i == 0:
                return [], dict(path=row['path'], reason=str(error), area=error.area)
            continue
        plain = extract_features(den, np.full_like(mask, 255)) if not i else np.zeros(59)
        extra = surface_features(den, mask) if not i else np.zeros(6)
        results.append((x, plain, extra, row['label'], row['group'], i == 0, row['path']))
    return results, None


def prepare(args):
    if args.n_aug < 0 or args.img_size < 32 or args.max_per_class < 0:
        raise ValueError('Periksa ukuran gambar dan jumlah sampel')
    args.data_dir = args.data_dir or download_dataset()
    cv2.setNumThreads(1)
    rows = audit(args.data_dir, args.out_dir, args.classes, args.max_per_class, args.seed, args.test_size)
    items = Parallel(n_jobs=args.n_jobs, prefer='threads', verbose=5)(
        delayed(extract_train)(r, args) for r in rows if r['split']=='train')
    rejected = [err for _, err in items if err]
    write_csv(args.out_dir/'rejected_train.csv', rejected, ['path','reason','area'])
    data = [v for batch, _ in items for v in batch]
    if not data:
        raise ValueError('Tidak ada gambar latih yang lolos')
    values = dict(zip(['X','plain','extra','y','groups','original','paths'], map(np.array, zip(*data))))
    if set(values['y']) != set(args.classes):
        raise ValueError('Ada kelas latih yang kosong')
    np.savez_compressed(args.out_dir/'train.npz', **values)
    print('Latih', len(data), 'ditolak', len(rejected), flush=True)
    return rows, values


if __name__ == '__main__':
    prepare(arguments().parse_args())
