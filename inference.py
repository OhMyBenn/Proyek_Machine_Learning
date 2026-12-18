"""Jalur tunggal untuk pelatihan, evaluasi, CLI, dan web."""
import cv2
import numpy as np
from preprocessing import preprocess
from features import extract_features


class Rejected(ValueError):
    def __init__(self, reason, area, segmentation_ok=False):
        super().__init__(reason)
        self.area = area
        self.segmentation_ok = segmentation_ok


def check_object(img, mask):
    """Penyaring heuristik satu buah. Bukan detektor semua jenis objek."""
    valid = mask > 0
    ratio = float(valid.mean())
    if not .03 <= ratio <= .97:
        raise Rejected('Objek tidak dapat dipisahkan. Gunakan latar polos dan sisakan tepi.', ratio)
    h, s, v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[valid].T
    color = ((h < 86) | (h >= 160)) & (s >= 40) & (v > 35)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    _, _, w, height = cv2.boundingRect(contour)
    fill = valid.sum() / (w * height)
    if color.mean() < .45 or min(w, height) / max(w, height) < .38 or fill < .35 or fill > .96:
        raise Rejected('Warna atau bentuk kurang sesuai. Foto satu tomat dari dekat.', ratio)
    if v.std() < 2 and s.std() < 2:
        raise Rejected('Detail permukaan tidak terlihat. Coba pencahayaan lain.', ratio)


def describe(img, size, denoise):
    stages = preprocess(img, size, denoise)
    _, den, mask, masked = stages
    check_object(den, mask)
    x = extract_features(masked, mask)
    if len(x) != 59 or not np.isfinite(x).all():
        raise ValueError('Fitur tidak valid')
    return x, stages


def identify(bundle, img):
    x, stages = describe(img, bundle['img_size'], bundle['denoise'])
    values = x.reshape(1, -1)
    ref = bundle.get('reference')
    if ref is not None:
        distance = ref['tree'].query(ref['scaler'].transform(values))[0][0]
        if distance > ref['threshold']:
            raise Rejected('Foto terlalu berbeda dari contoh tomat. Periksa objek dan pencahayaan.',
                           float((stages[2] > 0).mean()), segmentation_ok=True)
    model = bundle['model']
    label = str(model.predict(values)[0])
    if hasattr(model, 'predict_proba'):
        scores = model.predict_proba(values)[0]
        kind = 'probabilitas'
    else:
        d = np.atleast_1d(model.decision_function(values)[0])
        if len(d) == 1:
            d = np.array([-d[0], d[0]])
        exp = np.exp(d - d.max())
        scores, kind = exp / exp.sum(), 'relatif'
    by_class = {str(c): round(float(s)*100, 3) for c, s in zip(model.classes_, scores)}
    return dict(label=label, prediction_score=by_class[label], score_kind=kind,
                class_scores=by_class, segmentation_ok=True,
                mask_area=round(float((stages[2] > 0).mean())*100, 2)), x, stages
