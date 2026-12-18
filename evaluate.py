"""Evaluasi set terpisah, termasuk penolakan dan kasus di luar kelas."""
import argparse
import json
from pathlib import Path
from collections import Counter
import cv2
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, f1_score, log_loss)
from audit import read_image, write_csv
from dataset import scan_images
from inference import identify, Rejected


def evaluate(bundle, rows, root, out, name, transform=None):
    folder = out/name
    folder.mkdir(parents=True, exist_ok=True)
    labels = bundle['classes']
    results, scores, actual, pred = [], [], [], []
    negatives = rejected_negatives = 0
    for row in rows:
        true = row['label']
        img = read_image(root/row['path'])
        if transform:
            img = transform(img)
        try:
            answer, _, _ = identify(bundle, img)
            prediction, area = answer['label'], answer['mask_area']
            reason = ''
            if true in labels:
                actual.append(true)
                pred.append(prediction)
                scores.append([answer['class_scores'][c]/100 for c in labels])
        except Rejected as error:
            prediction, reason, area = 'Ditolak', str(error), 100*error.area
        if true not in labels:
            negatives += 1
            rejected_negatives += int(prediction == 'Ditolak')
        results.append(dict(path=row['path'], actual=true, predicted=prediction,
                            area=round(area, 2), reason=reason))
    write_csv(folder/'predictions.csv', results, list(results[0]))
    total = len(rows) - negatives
    counts = Counter(r['actual'] for r in results if r['predicted']=='Ditolak')
    info = dict(n_test_images=total, accepted=len(actual), rejected=total-len(actual),
                rejected_by_class=dict(counts), non_tomato=negatives,
                non_tomato_rejected=rejected_negatives, accuracy=None, f1_macro=None,
                coverage=len(actual)/total if total else None,
                correct_over_total=sum(a == b for a,b in zip(actual,pred))/total if total else None)
    if actual:
        opts = dict(labels=labels, zero_division=0)
        report = classification_report(actual, pred, digits=4, **opts)
        (folder/'classification_report.txt').write_text(report, encoding='utf8')
        cm = confusion_matrix(actual, pred, labels=labels)
        info.update(accuracy=accuracy_score(actual,pred),
                    f1_macro=f1_score(actual,pred,average='macro',**opts),
                    confusion=cm.tolist(), report=classification_report(actual,pred,output_dict=True,**opts))
        if bundle.get('calibrated'):
            prob = np.array(scores)
            prob /= prob.sum(axis=1, keepdims=True)
            truth = np.array(actual)[:,None] == np.array(labels)
            info['log_loss'] = log_loss(actual, prob, labels=labels)
            info['brier'] = float(np.mean(np.sum((truth-prob)**2, axis=1)))
        fig, ax = plt.subplots(figsize=(6,5), layout='constrained')
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap='Greens', colorbar=False)
        ax.set(xlabel='Prediksi', ylabel='Kelas asli', title=f'{name} · {len(actual)} dari {total} foto diterima')
        fig.savefig(folder/'confusion_matrix.png', dpi=150)
        plt.close(fig)
    elif total:
        (folder/'classification_report.txt').write_text('Semua gambar ditolak.', encoding='utf8')
        if name in ('val','test'):
            raise ValueError(f'Tidak ada foto yang lolos pada {name}')
    (folder/'summary.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print(name, info['accepted'], total, info['accuracy'], info['f1_macro'], flush=True)
    return info


def stress(bundle, root, rows, out):
    from preprocessing import preprocess

    def new_background(img):
        small, _, mask, _ = preprocess(img, bundle['img_size'], bundle['denoise'])
        small[mask == 0] = (205, 175, 155)
        return small

    changes = {'redup':lambda a: cv2.convertScaleAbs(a, alpha=.65),
               'terang':lambda a: cv2.convertScaleAbs(a, alpha=1.20, beta=12),
               'latar':new_background}
    return {name:evaluate(bundle, rows, root, out, name, fn) for name,fn in changes.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='outputs/svm_tomato.joblib')
    parser.add_argument('--data_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, default=Path('outputs/external'))
    parser.add_argument('--stress', action='store_true')
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    paths, classes, _ = scan_images(args.data_dir, [*bundle['classes'], 'NonTomat'])
    if not paths:
        parser.error('Gunakan folder per kelas atau NonTomat')
    rows = [dict(path=p.relative_to(args.data_dir).as_posix(), label=c) for p,c in zip(paths,classes)]
    evaluate(bundle, rows, args.data_dir, args.out_dir, 'external')
    if args.stress:
        stress(bundle, args.data_dir, rows, args.out_dir)
