"""Bangun manifest tanpa mengubah berkas sumber."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from dataset import scan_images, DEFAULT_CLASSES


def read_image(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gambar rusak di {path}")
    return img


def signature(path):
    img = read_image(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    block = cv2.dct(small.astype('f'))[:8, :8]
    return hashlib.sha256(path.read_bytes()).hexdigest(), np.packbits(block > np.median(block))


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(root, out, classes=DEFAULT_CLASSES, limit=0, seed=42, test_size=.2):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths, labels, splits = scan_images(root, classes)
    if not paths:
        raise ValueError('Tidak ada gambar yang cocok')
    if set(splits) not in ({None}, {'train'}) and (None in splits or 'train' not in splits):
        raise ValueError('Folder split tidak lengkap atau bercampur')
    with ThreadPoolExecutor(5) as pool:
        sig = list(pool.map(signature, paths))
    sha, hashes = zip(*sig)
    hashes = np.stack(hashes)
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    names = [p.relative_to(root).as_posix() for p in paths]
    pairs = []
    bits = np.array([i.bit_count() for i in range(256)], np.uint8)
    for i in range(len(paths)):
        distances = bits[hashes[:i] ^ hashes[i]].sum(axis=1)
        for j in np.flatnonzero(distances <= 6):
            exact = sha[i] == sha[j]
            if exact and labels[i] != labels[j]:
                raise ValueError(f'Label bertentangan pada {names[i]} dan {names[j]}')
            mae = 0
            if not exact:
                a, b = read_image(paths[i]), read_image(paths[j])
                if a.shape != b.shape:
                    continue
                mae = float(cv2.absdiff(a, b).mean())
                if mae >= 5:
                    continue
            parent[find(i)] = find(int(j))
            pairs.append(dict(a=names[j], b=names[i], kind='identik' if exact else 'mirip',
                              distance=int(distances[j]), mae=round(mae, 4)))
    groups = defaultdict(list)
    for i in range(len(paths)):
        groups[find(i)].append(i)
    if set(splits) in ({None}, {'train'}):
        _, val = train_test_split(list(groups), stratify=[labels[g] for g in groups],
                                  test_size=test_size, random_state=seed)
        holdout = set(val)
        splits = ['val' if find(i) in holdout else 'train' for i in range(len(paths))]
    rows = []
    counts = Counter()
    rank = {'train': 0, 'val': 1, 'test': 2}
    for g, ids in groups.items():
        target = max((splits[i] for i in ids), key=rank.get)
        seen = set()
        for i in ids:
            key = splits[i], labels[i]
            if splits[i] != target:
                status = 'lintas_split'
            elif sha[i] in seen:
                status = 'duplikat'
            elif limit and counts[key] >= limit:
                status = 'batas'
            else:
                status = 'pakai'
                counts[key] += 1
                seen.add(sha[i])
            rows.append(dict(path=names[i], label=labels[i], split=splits[i],
                             sha256=sha[i], group=g, status=status))
    write_csv(out/'manifest.csv', rows, list(rows[0]))
    write_csv(out/'pairs.csv', pairs, ['a', 'b', 'kind', 'distance', 'mae'])
    print('Audit', len(rows), Counter(r['status'] for r in rows), counts, flush=True)
    return [r for r in rows if r['status'] == 'pakai']