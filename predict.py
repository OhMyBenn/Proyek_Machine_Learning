"""Identifikasi satu atau beberapa berkas dengan pemeriksaan objek."""
import argparse
from pathlib import Path
import joblib
import cv2
from inference import identify
from audit import read_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='+', type=Path)
    parser.add_argument('--model', default='outputs/svm_tomato.joblib')
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    for path in args.images:
        try:
            result, _, _ = identify(bundle, read_image(path))
            print(path, result['label'], result['score_kind'], result['prediction_score'])
        except (OSError, ValueError, cv2.error) as err:
            print(path, 'Ditolak', err)


if __name__ == '__main__':
    main()