"""DocRes illumination estimates, applied to original-resolution scan pixels.

Only smooth gains sampled on exposed paper are used. Neural predictions never
replace text, signatures, photographs or other high-frequency image content.
"""
import threading

import cv2 as cv
import numpy as np

from .local_models import infer

_inference_lock = threading.Lock()
MODEL_EDGE = 256


def appearance_prompt(bgr):
    """DocRes's published appearance prompt (BGR, 1024-square estimation)."""
    h, w = bgr.shape[:2]
    resized = cv.resize(bgr, (1024, 1024), interpolation=cv.INTER_LINEAR)
    channels = []
    for plane in cv.split(resized):
        background = cv.medianBlur(cv.dilate(plane, np.ones((7, 7), np.uint8)), 21)
        difference = 255 - cv.absdiff(plane, background)
        channels.append(cv.normalize(difference, None, 0, 255, cv.NORM_MINMAX, cv.CV_8UC1))
    return cv.resize(cv.merge(channels), (w, h), interpolation=cv.INTER_LINEAR)


def fit_paper_gain(source, predicted, fields, paper_mask=None):
    """Fit a low-frequency light field; exclude ink and photo interiors."""
    gray = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    paper = fields[:, :, 0].astype(np.float32)
    photo = fields[:, :, 1]
    gradient = cv.morphologyEx(gray, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    valid = ((gray > 45) & (gray >= .91 * paper - 2) & (photo < 20)
             & (gradient < 24) & (source.min(axis=2) > 25))
    if paper_mask is not None:
        valid &= cv.resize(paper_mask.astype(np.uint8), gray.shape[::-1], interpolation=cv.INTER_NEAREST) != 0
    if np.mean(valid) < .12:
        return None
    ratio = np.clip(predicted.astype(np.float32) / np.maximum(source, 1), .8, 3.)
    h, w = gray.shape
    ny, nx = max(3, round(h / 20)), max(3, round(w / 20))
    ys, xs = np.rint(np.linspace(0, h, ny + 1)).astype(int), np.rint(np.linspace(0, w, nx + 1)).astype(int)
    gain = np.ones((ny, nx, 3), np.float32)
    missing = np.ones((ny, nx), np.uint8)
    for y in range(ny):
        for x in range(nx):
            region = np.s_[ys[y]:ys[y + 1], xs[x]:xs[x + 1]]
            mask = valid[region]
            if np.count_nonzero(mask) >= max(8, .12 * mask.size):
                gain[y, x] = np.median(ratio[region][mask], axis=0)
                missing[y, x] = 0
    if np.mean(missing) > .75:
        return None
    if missing.any():
        for channel in range(3):
            gain[:, :, channel] = cv.inpaint(gain[:, :, channel], missing, 3, cv.INPAINT_NS)
    gain = cv.GaussianBlur(gain, (3, 3), .7)
    # Avoid color amplification or large exposure changes from uncertain output.
    luminance = gain.mean(axis=2, keepdims=True)
    gain = np.clip(gain, .82 * luminance, 1.18 * luminance)
    return np.ascontiguousarray(np.clip(gain, .85, 2.8), dtype=np.float32)


def estimate_lighting(rgb, paper_mask=None):
    from .enhance import paper_fields
    from .geometry import small

    sample = small(rgb, MODEL_EDGE)
    fields = paper_fields(sample, paper_mask=paper_mask)
    paper = fields[:, :, 0]
    exposed = fields[:, :, 1] < 20
    if paper_mask is not None:
        exposed &= cv.resize(paper_mask.astype(np.uint8), paper.shape[::-1], interpolation=cv.INTER_NEAREST) != 0
    if not exposed.any():
        return None
    # Clean screenshots and evenly lit paper do not need a neural restoration.
    values = paper[exposed]
    low, high = np.percentile(values, (15, 90))
    if high - low < 18 and low >= 205:
        return None
    bgr = np.ascontiguousarray(sample[:, :, ::-1])
    data = np.concatenate((bgr, appearance_prompt(bgr)), axis=2)
    h, w = data.shape[:2]
    data = cv.copyMakeBorder(data, 0, (-h) % 8, 0, (-w) % 8, cv.BORDER_REFLECT_101)
    tensor = np.ascontiguousarray(data.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    # Bound peak activation memory when several preview jobs arrive together.
    with _inference_lock:
        predicted = infer("restoration.onnx", 2, tensor)
    if predicted.ndim != 4 or predicted.shape[0:2] != (1, 3):
        raise ValueError("Invalid document restoration output")
    if not np.isfinite(predicted).all():
        raise ValueError("Non-finite document restoration output")
    predicted = np.clip(predicted[0, :, :h, :w].transpose(1, 2, 0)[:, :, ::-1], 0, 1) * 255
    return fit_paper_gain(sample, predicted, fields, paper_mask)


def apply_lighting(rgb, gain):
    """Apply a smooth field without clipping or creating ink-dependent exposure.

    One common exposure scale leaves the field's spatial and colour ratios
    intact. A local highlight limiter instead follows individual strokes and
    can produce gray outlines even when the model's field is perfectly smooth.
    """
    h, w = rgb.shape[:2]
    sy, sx = gain.shape[0] / h, gain.shape[1] / w
    def local_gain(start, end):
        matrix = np.float32([[sx, 0, (sx - 1) / 2], [0, sy, (start + .5) * sy - .5]])
        return cv.warpAffine(gain, matrix, (w, end - start),
                             flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)

    peak = 0.
    # Two bounded passes avoid both a full-resolution float field and local
    # clipping at hard shadows. The final paper renderer restores the white point.
    for start in range(0, h, 256):
        end = min(h, start + 256)
        peak = max(peak, float(np.max(rgb[start:end].astype(np.float32) * local_gain(start, end))))
    scale = min(1., 252. / max(peak, 1.))
    result = np.empty_like(rgb)
    for start in range(0, h, 256):
        end = min(h, start + 256)
        corrected = rgb[start:end].astype(np.float32) * local_gain(start, end) * scale
        result[start:end] = np.rint(np.clip(corrected, 0, 255)).astype(np.uint8)
    return result
