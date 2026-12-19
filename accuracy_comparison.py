"""Bandingkan akurasi regresi logistik dan SVM RBF pada foto latih asli."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

PNG = 'perbandingan_akurasi.png'
REPORT = 'perbandingan_akurasi.json'


def logistic_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight='balanced', max_iter=3000))


def compare_accuracy(data, kernels):
    """Pakai kembali skor RBF dari kernel_comparison pada lima fold yang sama."""
    from sklearn.model_selection import cross_val_score
    from threadpoolctl import threadpool_limits
    from experiments import folds

    original = data['original']
    splits = [(a[original[a]], b) for a, b in folds(data, kernels['seed'])]
    model = logistic_model()
    with threadpool_limits(limits=1, user_api='blas'):
        logistic = cross_val_score(model, data['X'], data['y'], cv=splits,
                                   scoring='accuracy', error_score='raise')
    rbf = np.array([fold['accuracy'] for fold in kernels['rbf']['folds']])
    if len(rbf) != len(splits) or kernels['n_images'] != original.sum():
        raise ValueError('Laporan RBF dan data latih tidak cocok.')
    return dict(n_images=kernels['n_images'], n_features=data['X'].shape[1],
                seed=kernels['seed'], fold_sizes=[len(b) for _, b in splits],
                logistic=dict(folds=logistic.tolist(), mean=float(logistic.mean())),
                rbf=dict(folds=rbf.tolist(), mean=float(rbf.mean())),
                delta_pp=float(100 * (rbf.mean() - logistic.mean())))


def draw_accuracy(report, path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle

    def pct(value):
        return f'{100 * value:.2f}%'.replace('.', ',')

    def delta(value):
        return f'{value:+.2f}'.replace('.', ',')

    fig = Figure(figsize=(12, 6.1), dpi=150, facecolor='white')
    FigureCanvasAgg(fig)
    ink, muted, blue, green = '#17372f', '#50665f', '#355aa0', '#087556'

    def text(x, y, label, size=12, color=ink, bold=False, align='left'):
        fig.text(x, y, label, fontsize=size, color=color, va='center', ha=align,
                 fontweight='bold' if bold else 'normal')

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure,
                                 facecolor=color, edgecolor='none', zorder=0))

    count = f"{report['n_images']:,}".replace(',', '.')
    text(.04, .925, 'Akurasi tanpa kernel dan dengan kernel RBF', 21, ink, True)
    text(.04, .85, f"{count} foto latih asli   /   {report['n_features']} fitur HSV + GLCM   /   "
         "5 fold yang sama   /   Tanpa augmentasi", 12, muted)
    models = [('Regresi logistik', 'Tanpa kernel', blue, report['logistic']),
              ('SVM RBF', 'Dengan kernel RBF', green, report['rbf'])]
    for i, (name, subtitle, color, scores) in enumerate(models):
        y = .718 - i * .138
        text(.04, y+.018, name, 14, color, True)
        text(.04, y-.025, subtitle, 11, muted)
        rect(.272, y-.022, .55, .044, '#ecf0ef')
        rect(.272, y-.022, .55*scores['mean'], .044, color)
        text(.96, y, pct(scores['mean']), 19, color, True, 'right')
    for value in (0, 25, 50, 75, 100):
        text(.272+.55*value/100, .514, f'{value}%', 10, muted, align='center')
    rect(.03, .376, .94, .078, '#f0f5f2')
    text(.04, .415, 'Akurasi', 12, ink, True)
    columns = np.linspace(.32, .91, 6)
    for x, header in zip(columns, ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5', 'Rerata']):
        text(x, .415, header, 11, ink, True, 'center')
    for i, (name, _, color, scores) in enumerate(models):
        y = .33 - i*.08
        text(.04, y, name, 12, color, True)
        for j, value in enumerate(scores['folds']+[scores['mean']]):
            text(columns[j], y, pct(value), 12, color, j == 5, 'center')
    rect(.03, .125, .94, .085, '#f0f5f2')
    text(.04, .167, 'Selisih (poin %)', 12, ink, True)
    for x, a, b in zip(columns, report['logistic']['folds'], report['rbf']['folds']):
        text(x, .167, delta(100*(b-a)), 12, ink, align='center')
    text(columns[-1], .167, delta(report['delta_pp']), 12, ink, True, 'center')
    text(.04, .062, 'Selisih = SVM RBF dikurangi regresi logistik, dihitung sebelum pembulatan.', 11, muted)
    fig.savefig(path, format='png')


def save_comparison(data, bundle, model_path):
    report = compare_accuracy(data, bundle['metrics']['kernels'])
    folder = model_path.parent
    draw_accuracy(report, folder/PNG)
    report['model_sha256'] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    report['png_sha256'] = hashlib.sha256((folder/PNG).read_bytes()).hexdigest()
    (folder/REPORT).write_text(json.dumps(report, indent=2), encoding='utf8')
    print(f"Grafik {folder/PNG} | Logistik {report['logistic']['mean']:.2%} | "
          f"RBF {report['rbf']['mean']:.2%}", flush=True)


def load_comparison(model_path):
    """Sembunyikan grafik lama bila model atau gambar sudah diganti."""
    folder = model_path.parent
    try:
        report = json.loads((folder/REPORT).read_text(encoding='utf8'))
        png = (folder/PNG).read_bytes()
        if (report['model_sha256'] == hashlib.sha256(model_path.read_bytes()).hexdigest()
                and report['png_sha256'] == hashlib.sha256(png).hexdigest()):
            return report, png
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default=Path('outputs'))
    folder = parser.parse_args().out_dir
    path = folder/'svm_tomato.joblib'
    bundle = joblib.load(path)
    with np.load(folder/'train.npz') as cache:
        data = {key:cache[key] for key in ('X','y','original','groups')}
    ref = bundle['reference']
    z = ref['scaler'].transform(data['X'][data['original']])
    if z.shape != ref['tree'].data.shape or not np.allclose(z, ref['tree'].data):
        raise ValueError('Gunakan train.npz dan model dari pelatihan yang sama.')
    save_comparison(data, bundle, path)
