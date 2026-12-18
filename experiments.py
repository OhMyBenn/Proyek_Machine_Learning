"""Eksperimen eksploratif pada train saja."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from audit import write_csv


def folds(data, seed):
    original = np.flatnonzero(data['original'])
    y, groups = data['y'], data['groups']
    if any(len(np.unique(groups[y == c])) < 5 for c in np.unique(y)):
        raise ValueError('Setiap kelas membutuhkan minimal lima kelompok untuk CV')
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for a, b in cv.split(original, y[original], groups[original]):
        train = np.flatnonzero(np.isin(groups, groups[original[a]]))
        yield train, original[b]


def estimator(kernel='rbf', c=1, gamma='scale'):
    return make_pipeline(StandardScaler(), SVC(kernel=kernel, C=c, gamma=gamma,
                                              class_weight='balanced'))


def kernel_comparison(data, seed, jobs):
    """Ubah hanya kernel. Gunakan foto asli yang sama di kedua sisi tiap fold."""
    original = data['original']
    x, y = data['X'], data['y']
    labels = np.unique(y)
    splits = [(a[original[a]], b) for a, b in folds(data, seed)]
    kernels = ('linear', 'rbf')

    def score(kernel, train, valid):
        prediction = estimator(kernel).fit(x[train], y[train]).predict(x[valid])
        truth = y[valid]
        opts = dict(labels=labels, average='macro', zero_division=0)
        values = dict(accuracy=accuracy_score(truth, prediction),
                      precision=precision_score(truth, prediction, **opts),
                      recall=recall_score(truth, prediction, **opts),
                      f1_macro=f1_score(truth, prediction, **opts))
        return values, confusion_matrix(truth, prediction, labels=labels)

    results = Parallel(n_jobs=jobs, prefer='threads')(
        delayed(score)(kernel, a, b) for kernel in kernels for a, b in splits)
    report = dict(n_images=int(original.sum()), seed=seed, classes=labels.tolist())
    models = {}
    for i, kernel in enumerate(kernels):
        subset = results[i*len(splits):(i+1)*len(splits)]
        values, matrices = zip(*subset)
        mean = {k:float(np.mean([v[k] for v in values])) for k in values[0]}
        report[kernel] = dict(mean=mean, folds=list(values),
                              confusion=np.sum(matrices, axis=0).tolist())
        # Pasangan untuk foto baru dilatih ulang pada seluruh foto asli latih.
        models[kernel] = estimator(kernel).fit(x[original], y[original])
    return report, models


def eda(data, out):
    ids = data['original']
    x, y = data['X'][ids], data['y'][ids]
    classes, counts = np.unique(y, return_counts=True)
    pc = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(x))
    fig, ax = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    colors = ['#804226', '#d3422c', '#167858', '#5263ae'] * len(classes)
    ax[0, 0].bar(classes, counts, color=colors[:len(classes)])
    ax[0, 0].set_title('Gambar latih yang lolos')
    for c, color in zip(classes, colors):
        use = y == c
        ax[0, 1].scatter(*pc[use].T, s=6, alpha=.35, color=color, label=c)
        ax[0, 2].hist(np.log1p(x[use, 41]), bins=30, color=color, alpha=.5, density=True)
        for panel, title, section in zip(ax[1], ['Hue','Saturasi','Nilai terang'],
                                         [slice(9,25),slice(25,33),slice(33,41)]):
            panel.plot(x[use, section].mean(axis=0), color=color, marker='.')
            panel.set_title(title + ' · proporsi rata-rata per bin')
    ax[0, 1].set_title('PCA · PC1 dan PC2')
    ax[0, 1].legend()
    ax[0, 2].set_title('Distribusi log(1 + kontras GLCM), d=1')
    fig.savefig(out/'eda.png', dpi=135)
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for panel, k, prop in zip(axs.flat, range(41,59,3),
                              ['Kontras','Perbedaan','Homogenitas','Energi','Korelasi','ASM']):
        panel.boxplot([x[y == c, k:k+3].mean(axis=1) for c in classes],
                      tick_labels=classes, showfliers=False)
        panel.set_title(prop + ' · rerata tiga jarak')
    fig.savefig(out/'glcm.png', dpi=135)
    plt.close(fig)


def compare(data, out, seed=42, jobs=4):
    eda(data, out)
    x, y = data['X'], data['y']
    variants = [('Mayoritas', x, 'dummy'), ('HSV', x[:,:41], 'rbf'),
                ('GLCM', x[:,41:], 'rbf'), ('HSV + GLCM', x, 'rbf'),
                ('Linear', x, 'linear'), ('Polinomial', x, 'poly'),
                ('Tanpa mask', data['plain'], 'rbf'),
                ('Tambahan permukaan', np.column_stack([x, data['extra']]), 'rbf')]
    if not data['original'].all():
        variants.append(('Dengan augmentasi', x, 'rbf'))
    splits = list(folds(data, seed))

    def score(name, values, kernel, a, b):
        if name != 'Dengan augmentasi':
            a = a[data['original'][a]]
        model = DummyClassifier(strategy='most_frequent') if kernel == 'dummy' else estimator(kernel)
        pred = model.fit(values[a], y[a]).predict(values[b])
        return f1_score(y[b], pred, average='macro')

    scores = Parallel(n_jobs=jobs, prefer='threads', verbose=5)(
        delayed(score)(*v, a, b) for v in variants for a, b in splits)
    rows = []
    for (name, _, _), vals in zip(variants, np.reshape(scores, (-1,5))):
        row = dict(name=name, mean=vals.mean(), std=vals.std())
        row.update({f'fold_{i+1}': s for i, s in enumerate(vals)})
        rows.append(row)
        print(name, row['mean'])
    write_csv(out/'experiments.csv', rows, list(rows[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', type=Path, default=Path('outputs'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with np.load(args.out_dir/'train.npz') as cache:
        compare(dict(cache), args.out_dir, args.seed)
