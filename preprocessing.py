"""Preprocessing citra tomat: resize, augmentasi, denoising, segmentasi/masking."""
import cv2
import numpy as np

IMG_SIZE = 128  # sisi citra setelah resize (piksel)


# ---------------------------------------------------------------- resize
def resize(img_bgr, size=IMG_SIZE):
    return cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------- augmentasi
def augment(img_bgr, rng):
    """Satu varian augmentasi acak: flip, rotasi, zoom, brightness/contrast, noise."""
    out = img_bgr.copy()
    h, w = out.shape[:2]

    if rng.random() < 0.5:
        out = cv2.flip(out, 1)  # horizontal
    if rng.random() < 0.3:
        out = cv2.flip(out, 0)  # vertikal

    # rotasi + zoom
    angle = rng.uniform(-30, 30)
    scale = rng.uniform(0.9, 1.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    out = cv2.warpAffine(out, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # brightness & contrast (hati-hati: warna adalah penentu kematangan,
    # jadi perubahan dibuat kecil dan tidak mengubah hue)
    alpha = rng.uniform(0.85, 1.15)  # contrast
    beta = rng.uniform(-15, 15)  # brightness
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # noise gaussian ringan
    if rng.random() < 0.5:
        noise = rng.normal(0, 4, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


# -------------------------------------------------------------- denoising
def denoise(img_bgr, method="nlm"):
    """method: 'nlm' (Non-Local Means), 'bilateral', 'median', 'gaussian'."""
    if method == "nlm":
        return cv2.fastNlMeansDenoisingColored(img_bgr, None, 5, 5, 5, 15)
    if method == "bilateral":
        return cv2.bilateralFilter(img_bgr, 7, 40, 40)
    if method == "median":
        return cv2.medianBlur(img_bgr, 3)
    if method == "gaussian":
        return cv2.GaussianBlur(img_bgr, (3, 3), 0)
    raise ValueError(f"metode denoising tidak dikenal: {method}")


# ------------------------------------------------------------ segmentasi
def segment(img_bgr, min_area_ratio=0.03):
    """Segmentasi tomat dari latar dengan threshold Otsu pada kanal Saturation
    (+ Value), operasi morfologi, lalu ambil komponen terhubung terbesar.

    Return: (mask uint8 0/255, citra ter-masking dengan latar hitam)
    Jika segmentasi gagal (objek terlalu kecil/besar), dipakai mask penuh.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mask_s = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # buang piksel sangat gelap (bayangan / latar hitam)
    mask = cv2.bitwise_and(mask_s, (hsv[:, :, 2] > 30).astype(np.uint8) * 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # komponen terhubung terbesar
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)
        # isi lubang (highlight/specular pada kulit tomat)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
        mask = filled

    ratio = float((mask > 0).mean())
    if ratio < min_area_ratio or ratio > 0.97:  # fallback
        mask = np.full(mask.shape, 255, np.uint8)

    masked = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return mask, masked


# --------------------------------------------------------------- pipeline
def preprocess(img_bgr, size=IMG_SIZE, denoise_method="nlm"):
    """resize -> denoising -> segmentasi. Return (resized, denoised, mask, masked)."""
    resized = resize(img_bgr, size)
    den = denoise(resized, denoise_method)
    mask, masked = segment(den)
    return resized, den, mask, masked
