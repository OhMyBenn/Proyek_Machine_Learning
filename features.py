"""Ekstraksi fitur HSV (warna) dan GLCM (tekstur) pada area tomat saja (mask)."""
import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix

GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 2, 3]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
H_BINS, S_BINS, V_BINS = 16, 8, 8


# ------------------------------------------------------------------ HSV
def hsv_features(img_bgr, mask):
    """Mean, std, skewness tiap kanal H,S,V + histogram ternormalisasi (piksel mask).
    Histogram hue dipakai karena hue bersifat melingkar (merah ada di 0 dan 179)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    px = hsv[mask > 0].astype(np.float64)
    if len(px) == 0:
        px = hsv.reshape(-1, 3).astype(np.float64)

    feats = []
    for c in range(3):
        v = px[:, c]
        sk = skew(v) if v.std() > 1e-6 else 0.0
        feats += [v.mean(), v.std(), float(sk)]

    for c, bins, rng in ((0, H_BINS, 180), (1, S_BINS, 256), (2, V_BINS, 256)):
        hist, _ = np.histogram(px[:, c], bins=bins, range=(0, rng))
        feats += list(hist / max(hist.sum(), 1))
    return np.array(feats, dtype=np.float64)


# ----------------------------------------------------------------- GLCM
def glcm_features(img_bgr, mask):
    """GLCM dari citra grayscale area tomat.
    Latar belakang diberi level 0 lalu baris/kolom 0 pada GLCM dibuang,
    sehingga hanya pasangan piksel di dalam objek yang dihitung."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gray, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1]

    # kuantisasi objek ke level 1..L-1, latar = 0
    q = (gray.astype(np.float32) / 256.0 * (GLCM_LEVELS - 1)).astype(np.uint8) + 1
    q[m == 0] = 0

    glcm = graycomatrix(q, GLCM_DISTANCES, GLCM_ANGLES, levels=GLCM_LEVELS,
                        symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0
    tot = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = np.divide(glcm, tot, out=np.zeros_like(glcm), where=tot > 0)

    i = np.arange(GLCM_LEVELS).reshape(-1, 1, 1, 1)
    j = np.arange(GLCM_LEVELS).reshape(1, -1, 1, 1)
    diff = i - j
    contrast = (glcm * diff ** 2).sum(axis=(0, 1))
    dissim = (glcm * np.abs(diff)).sum(axis=(0, 1))
    homog = (glcm / (1.0 + diff ** 2)).sum(axis=(0, 1))
    asm = (glcm ** 2).sum(axis=(0, 1))
    energy = np.sqrt(asm)
    mu_i = (glcm * i).sum(axis=(0, 1), keepdims=True)
    mu_j = (glcm * j).sum(axis=(0, 1), keepdims=True)
    sd_i = np.sqrt((glcm * (i - mu_i) ** 2).sum(axis=(0, 1)))
    sd_j = np.sqrt((glcm * (j - mu_j) ** 2).sum(axis=(0, 1)))
    cov = (glcm * (i - mu_i) * (j - mu_j)).sum(axis=(0, 1))
    corr = np.divide(cov, sd_i * sd_j, out=np.ones_like(cov), where=(sd_i * sd_j) > 1e-9)

    props = {"contrast": contrast, "dissimilarity": dissim, "homogeneity": homog,
             "energy": energy, "correlation": corr, "ASM": asm}
    # rata-rata atas 4 arah -> 1 nilai per (properti, jarak): 6 x 3 = 18 fitur
    return np.concatenate([props[p].mean(axis=1) for p in GLCM_PROPS])


# --------------------------------------------------------------- gabungan
def extract_features(masked_bgr, mask):
    return np.concatenate([hsv_features(masked_bgr, mask),
                           glcm_features(masked_bgr, mask)])


def feature_names():
    names = []
    for c in "HSV":
        names += [f"{c}_mean", f"{c}_std", f"{c}_skew"]
    for c, b in (("H", H_BINS), ("S", S_BINS), ("V", V_BINS)):
        names += [f"{c}_hist{k}" for k in range(b)]
    for p in GLCM_PROPS:
        names += [f"glcm_{p}_d{d}" for d in GLCM_DISTANCES]
    return names

def surface_features(img, mask):
    """Proporsi merah/hijau, tepi halus dan tekstur lokal untuk eksperimen."""
    core = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    if not core.any():
        core = mask > 0
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0][core]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[core]
    local = cv2.blur(gray**2, (5, 5)) - cv2.blur(gray, (5, 5))**2
    return np.array([((h < 10) | (h >= 165)).mean(), ((h >= 35) & (h < 86)).mean(),
                     lap.mean(), np.percentile(lap, 90), (lap > 15).mean(),
                     np.sqrt(np.maximum(local[core], 0)).mean()])
