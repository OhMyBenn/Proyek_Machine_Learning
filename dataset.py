"""Memuat dataset Kaggle `enalis/tomatoes-dataset`. Label diambil dari nama folder
kelas, split (train/validation) diambil dari nama folder split bawaan dataset.
Dataset sudah berlabel, tidak perlu pelabelan manual."""
from collections import Counter
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".webp"}
KAGGLE_ID = "enalis/tomatoes-dataset"
DEFAULT_CLASSES = ["Old", "Ripe", "Unripe"]  # kelas "Damaged" tidak dipakai

SPLIT_MAP = {"train": "train", "training": "train",
             "val": "val", "valid": "val", "validation": "val",
             "test": "test", "testing": "test"}


def download_dataset():
    """Unduh dataset lewat kagglehub (perlu internet; untuk dataset publik biasanya
    tidak perlu login. Jika diminta, siapkan ~/.kaggle/kaggle.json)."""
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_ID + "/versions/4"))


def scan_images(root, classes=None):
    """Return (paths, labels, splits).

    - label  : nama folder kelas terdekat (bukan nama split). Jika `classes` diberikan,
               hanya kelas tersebut yang diambil (cocok tanpa peduli huruf besar/kecil)
               dan label diseragamkan ke penulisan di `classes`.
    - split  : 'train' / 'val' / 'test' sesuai folder split di jalur file,
               atau None bila dataset tidak punya folder split.
    """
    root = Path(root)
    want = {c.lower(): c for c in classes} if classes else None
    paths, labels, splits = [], [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        parts = [x.name for x in p.relative_to(root).parents if x.name]  # terdekat dulu
        split = next((SPLIT_MAP[n.lower()] for n in parts if n.lower() in SPLIT_MAP), None)
        label = next((n for n in parts if n.lower() not in SPLIT_MAP), None)
        if label is None:
            continue
        if want is not None:
            if label.lower() not in want:
                continue
            label = want[label.lower()]
        paths.append(p)
        labels.append(label)
        splits.append(split)
    return paths, labels, splits


def summarize(labels, splits=None):
    if splits is None:
        c = Counter(labels)
        return "\n".join(f"  {k:<12} {v}" for k, v in sorted(c.items()))
    c = Counter(zip(labels, splits))
    names = sorted({l for l, _ in c})
    split_names = sorted({s for _, s in c}, key=lambda s: str(s))
    head = f"  {'kelas':<12}" + "".join(f"{str(s):>8}" for s in split_names) + f"{'total':>8}"
    rows = [head]
    for n in names:
        vals = [c.get((n, s), 0) for s in split_names]
        rows.append(f"  {n:<12}" + "".join(f"{v:>8}" for v in vals) + f"{sum(vals):>8}")
    return "\n".join(rows)