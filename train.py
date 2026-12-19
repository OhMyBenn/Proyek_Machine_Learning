"""Latih SVM pada data yang telah diaudit. Jalankan python train.py --help."""
import json
import joblib
import numpy as np
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from experiments import compare, estimator, folds, kernel_comparison
from prepare import arguments, prepare
from features import feature_names
from audit import write_csv
from accuracy_comparison import save_comparison
from photo_comparison import save_gallery


def fit_reference(x):
    """Ambang dihitung hanya dari jarak antarfoto latih asli."""
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    tree = cKDTree(z)
    distances = tree.query(z, k=2)[0][:, 1]
    return dict(scaler=scaler, tree=tree, threshold=float(np.percentile(distances, 99)))


def fit(args, data):
    x, y = data['X'], data['y']
    cv = list(folds(data, args.seed))
    grid = {'svc__C':[1, 10, 100], 'svc__gamma':['scale', .01, .003]}
    search = GridSearchCV(estimator(), grid, cv=cv, scoring='f1_macro', n_jobs=args.n_jobs,
                          error_score='raise', verbose=1)
    with joblib.parallel_backend('threading'):
        search.fit(x, y)
        model = search.best_estimator_
        if args.probability:
            # Masing-masing estimator hanya dikalibrasi pada foto asli grup lain.
            model = CalibratedClassifierCV(model, cv=cv, ensemble=True, n_jobs=args.n_jobs)
            model.fit(x, y)
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results['params']):
        rows.append(dict(C=params['svc__C'], gamma=params['svc__gamma'],
                         mean=results['mean_test_score'][i], std=results['std_test_score'][i],
                         **{f'fold_{j+1}': results[f'split{j}_test_score'][i] for j in range(5)}))
    write_csv(args.out_dir/'grid.csv', rows, list(rows[0]))
    meta = dict(classes=list(map(str, model.classes_)), img_size=args.img_size, denoise=args.denoise,
                feature_names=feature_names(), seed=args.seed, n_aug=args.n_aug,
                n_train_images=int(data['original'].sum()), n_train_samples_after_aug=len(y),
                cv_f1_macro=float(search.best_score_), best_params=search.best_params_,
                calibrated=args.probability)
    print(meta['best_params'], meta['cv_f1_macro'], flush=True)
    return dict(model=model, reference=fit_reference(x[data['original']]), **meta)


def finish(args, rows, data):
    from evaluate import evaluate
    bundle = fit(args, data)
    sets = {}
    for split in ('val', 'test'):
        targets = [r for r in rows if r['split'] == split]
        if targets:
            sets[split] = evaluate(bundle, targets, args.data_dir, args.out_dir, split)
    primary = 'test' if 'test' in sets else 'val'
    if primary not in sets:
        raise ValueError('Data evaluasi kosong')
    metrics = {k:v for k,v in bundle.items() if k not in ('model','feature_names','reference')}
    metrics['distance_threshold'] = bundle['reference']['threshold']
    metrics.update(split=primary, evaluations=sets, **sets[primary])
    metrics['kernels'], bundle['comparators'] = kernel_comparison(data, args.seed, args.n_jobs)
    bundle['metrics'] = metrics
    joblib.dump(bundle, args.out_dir/'svm_tomato.joblib', compress=3)
    (args.out_dir/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
    for name in ['confusion_matrix.png','classification_report.txt']:
        (args.out_dir/name).write_bytes((args.out_dir/primary/name).read_bytes())
    save_comparison(data, bundle, args.out_dir/'svm_tomato.joblib')
    save_gallery(data, bundle, args.data_dir, args.out_dir)


if __name__ == '__main__':
    parser = arguments()
    parser.add_argument('--experiments', action='store_true')
    args = parser.parse_args()
    rows, data = prepare(args)
    if args.experiments:
        compare(data, args.out_dir, args.seed, args.n_jobs)
    finish(args, rows, data)
    from analysis import gallery
    bundle = joblib.load(args.out_dir/"svm_tomato.joblib")
    gallery(args.data_dir, args.out_dir, bundle, bundle["metrics"]["split"])
