"""Pipeline lengkap: load dataset -> split -> augmentasi (train saja) ->
preprocessing -> ekstraksi fitur HSV+GLCM -> SVM RBF (GridSearch) -> evaluasi."""
import argparse
import json
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset import DEFAULT_CLASSES, download_dataset, scan_images, summarize
from features import extract_features, feature_names
from preprocessing import augment, preprocess, resize


def read_img(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"gagal membaca {path}")
    return img


def process_one(path, label, gid, n_aug, size, den, seed):
    """Satu citra asli -> 1 fitur (asli) + n_aug fitur (augmentasi)."""
    rng = np.random.default_rng(seed)
    base = resize(read_img(path), size)
    variants = [base] + [augment(base, rng) for _ in range(n_aug)]
    out = []
    for v in variants:
        _, _, mask, masked = preprocess(v, size, den)
        out.append((extract_features(masked, mask), label, gid))
    return out


def build_features(paths, labels, gids, n_aug, size, den, seed, n_jobs):
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(process_one)(p, l, g, n_aug, size, den, seed + g)
        for p, l, g in zip(paths, labels, gids))
    rows = [r for sub in res for r in sub]
    X = np.stack([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    g = np.array([r[2] for r in rows])
    return X, y, g


def save_preprocessing_demo(paths, size, den, out_png, k=4):
    """Gambar contoh tiap tahap: asli, resize, augmentasi, denoise, mask, hasil."""
    rng = np.random.default_rng(0)
    cols = ["Asli", "Resize", "Augmentasi", "Denoising", "Mask", "Hasil segmentasi"]
    fig, ax = plt.subplots(k, len(cols), figsize=(2.2 * len(cols), 2.2 * k))
    idx = np.linspace(0, len(paths) - 1, k).astype(int)
    for r, i in enumerate(idx):
        orig = read_img(paths[i])
        rs = resize(orig, size)
        aug = augment(rs, rng)
        _, dn, mask, masked = preprocess(aug, size, den)
        imgs = [orig, rs, aug, dn, mask, masked]
        for c, im in enumerate(imgs):
            a = ax[r, c]
            a.imshow(im, cmap="gray") if im.ndim == 2 else a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            a.axis("off")
            if r == 0:
                a.set_title(cols[c], fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", help="folder dataset lokal; jika kosong diunduh dari Kaggle")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--img_size", type=int, default=128)
    ap.add_argument("--n_aug", type=int, default=2, help="jumlah varian augmentasi per citra train")
    ap.add_argument("--denoise", default="nlm", choices=["nlm", "bilateral", "median", "gaussian"])
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES,
                    help="kelas yang dipakai (default: Old Ripe Unripe; 'Damaged' dikecualikan)")
    ap.add_argument("--test_size", type=float, default=0.2,
                    help="hanya dipakai jika dataset tidak punya folder train/validation")
    ap.add_argument("--max_per_class", type=int, default=0,
                    help="batasi citra per kelas per split (0 = semua)")
    ap.add_argument("--probability", action="store_true",
                    help="latih ulang model terbaik dengan probability=True (untuk web app)")
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    root = Path(a.data_dir) if a.data_dir else download_dataset()
    print(f"Dataset: {root}")
    paths, labels, splits = scan_images(root, a.classes)
    if not paths:
        raise SystemExit("Tidak ada citra ditemukan. Periksa --data_dir dan --classes "
                         "(nama folder kelas harus sama dengan nama kelas).")

    if a.max_per_class:
        keep, cnt = [], {}
        for i, (l, s) in enumerate(zip(labels, splits)):
            cnt[(l, s)] = cnt.get((l, s), 0) + 1
            if cnt[(l, s)] <= a.max_per_class:
                keep.append(i)
        paths = [paths[i] for i in keep]
        labels = [labels[i] for i in keep]
        splits = [splits[i] for i in keep]

    print(f"Kelas dipakai: {a.classes}")
    print(f"Total citra: {len(paths)}\nDistribusi kelas per split:\n{summarize(labels, splits)}")

    # --- pakai split bawaan dataset (train / validation). Augmentasi hanya pada
    #     data train, sehingga data validation tetap murni.
    ids = np.arange(len(paths))
    tr_ids = ids[[s == "train" for s in splits]]
    te_ids = ids[[s in ("val", "test") for s in splits]]
    if len(tr_ids) == 0 or len(te_ids) == 0:
        print(f"Folder split train/validation tidak lengkap -> split acak "
              f"{int((1 - a.test_size) * 100)}:{int(a.test_size * 100)} (stratified).")
        tr_ids, te_ids = train_test_split(ids, test_size=a.test_size, stratify=labels,
                                          random_state=a.seed)
    print(f"Data train: {len(tr_ids)} citra | data validation/uji: {len(te_ids)} citra")
    P = lambda ii: [paths[i] for i in ii]
    L = lambda ii: [labels[i] for i in ii]

    save_preprocessing_demo(P(tr_ids), a.img_size, a.denoise, out / "contoh_preprocessing.png")

    print("\nEkstraksi fitur data latih (dengan augmentasi)...")
    Xtr, ytr, gtr = build_features(P(tr_ids), L(tr_ids), tr_ids, a.n_aug, a.img_size,
                                   a.denoise, a.seed, a.n_jobs)
    print("Ekstraksi fitur data uji (tanpa augmentasi)...")
    Xte, yte, _ = build_features(P(te_ids), L(te_ids), te_ids, 0, a.img_size,
                                 a.denoise, a.seed, a.n_jobs)
    print(f"Shape fitur: train {Xtr.shape}, test {Xte.shape}")

    # --- SVM RBF + standardisasi; CV dikelompokkan per citra asli
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("svm", SVC(kernel="rbf", class_weight="balanced"))])
    grid = {"svm__C": [1, 10, 100, 1000],
            "svm__gamma": ["scale", 0.1, 0.03, 0.01, 0.003, 0.001]}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=a.n_jobs, verbose=1)
    gs.fit(Xtr, ytr, groups=gtr)
    print(f"\nParameter terbaik: {gs.best_params_}  (CV F1-macro = {gs.best_score_:.4f})")

    model = gs.best_estimator_
    if a.probability:
        # refit sekali dengan parameter terbaik agar model bisa memberi probabilitas
        # (dipakai web app untuk menampilkan persentase keyakinan)
        print("Refit model terbaik dengan probability=True ...")
        model = clone(model).set_params(svm__probability=True, svm__random_state=a.seed)
        model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro")
    classes = list(model.classes_)
    report = classification_report(yte, pred, labels=classes, digits=4)
    print(f"\nAkurasi test: {acc:.4f} | F1-macro: {f1:.4f}\n{report}")

    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 4, 1.2 * len(classes) + 3))
    ConfusionMatrixDisplay.from_predictions(yte, pred, labels=classes, ax=ax,
                                            cmap="Blues", xticks_rotation=45)
    ax.set_title("Confusion Matrix - SVM RBF")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=140)
    plt.close()

    joblib.dump({"model": model, "classes": classes, "img_size": a.img_size,
                 "denoise": a.denoise, "feature_names": feature_names()},
                out / "svm_tomato.joblib")
    (out / "metrics.json").write_text(json.dumps(
        {"accuracy": acc, "f1_macro": f1, "best_params": {k: str(v) for k, v in gs.best_params_.items()},
         "cv_f1_macro": gs.best_score_, "classes": classes,
         "n_train_images": int(len(tr_ids)), "n_train_samples_after_aug": int(len(ytr)),
         "n_test_images": int(len(te_ids))}, indent=2))
    (out / "classification_report.txt").write_text(report)
    print(f"\nSemua keluaran tersimpan di: {out.resolve()}")


if __name__ == "__main__":
    main()