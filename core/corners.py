"""Local heatmap inference, followed by independent checks on all four edges."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort


@lru_cache(maxsize=1)
def session():
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    path = Path(__file__).resolve().parents[1]/"assets"/"corners.onnx"
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def predicted(rgb):
    model = session()
    # DocAligner uses BGR in [0,1] at 256 x 256.
    blob = cv.dnn.blobFromImage(rgb, 1/255., (256, 256), swapRB=True)
    maps = model.run(None, {model.get_inputs()[0].name: blob})[0][0]
    corners = []
    for heat in maps[:4]:
        peak = float(heat.max())
        if peak < .57:
            return None
        heat = cv.resize(heat, (256, 256))
        binary = np.uint8(heat > max(.30, .56*peak))
        contours = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return None
        moments = cv.moments(max(contours, key=cv.contourArea))
        if moments["m00"] <= 0:
            return None
        corners.append([moments["m10"]/moments["m00"]/255, moments["m01"]/moments["m00"]/255])
    return np.float32(corners), float(maps[:4].max(axis=(1, 2)).min())


def fit_edge(lab, a, b):
    h, w = lab.shape[:2]
    vec = b-a
    normal = np.array([-vec[1], vec[0]])/np.linalg.norm(vec)
    base = a+np.linspace(.05, .95, 64)[:, None]*vec
    radius = max(4, round(min(w, h)*.021))
    shifts = np.arange(-radius, radius+1)
    points = base[:, None, :]+shifts[None, :, None]*normal

    def sample(offset):
        x, y = np.rint(points+offset*normal).astype(int).transpose(2, 0, 1)
        return lab[y.clip(0, h-1), x.clip(0, w-1)]

    # A broad step rules out a dark line surrounded by white paper; both bright
    # and dark desktops are valid. The narrower step locates the actual edge.
    broad = np.linalg.norm(sample(7)-sample(-7), axis=2)
    # A wide printed frame can support a narrow color transition on both
    # sides of its stroke. Verify the paper colors beyond the stroke too.
    broad = np.minimum(broad, np.linalg.norm(sample(14)-sample(-14), axis=2))
    sharp = np.linalg.norm(sample(2)-sample(-2), axis=2)
    narrow = np.linalg.norm(sample(1)-sample(-1), axis=2)
    quality = np.minimum(broad, sharp)*.55 + np.minimum(broad, narrow)*.45
    peak = np.argmax(quality/(1+.6*np.abs(shifts)/radius), axis=1)
    rows = np.arange(len(base))
    supported = quality[rows, peak] >= 8
    if supported.mean() < .55:
        return None
    peak_offsets = shifts[peak].astype(float)
    neighborhood = np.abs(shifts[None, :]-peak_offsets[:, None]) <= 2
    weights = neighborhood*quality**2
    offsets = (weights*shifts).sum(axis=1)/np.maximum(1., weights.sum(axis=1))
    matches = (base+offsets[:, None]*normal)[supported].astype(np.float32)
    vx, vy, x, y = cv.fitLine(matches, cv.DIST_HUBER, 0, .01, .01).ravel()
    residual = np.abs((matches[:, 0]-x)*vy-(matches[:, 1]-y)*vx)
    if np.mean(residual < max(2.3, radius*.28)) < .69:
        return None
    return np.array([-vy, vx, vy*x-vx*y])


def _refine_prediction(rgb, q, confidence):
    h, w = rgb.shape[:2]
    if not cv.isContourConvex(q) or not .12 < cv.contourArea(q, oriented=True) < .985:
        return None
    size = np.array([w-1, h-1])
    p = q*size
    lab = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2LAB), (3, 3), 0).astype(np.float32)
    lines = [fit_edge(lab, a, b) for a, b in zip(p, np.roll(p, -1, axis=0))]
    if any(line is None for line in lines):
        return None
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    if min(abs(corners[:, 2])) < .1:
        return None
    refined = corners[:, :2]/corners[:, 2:]
    if np.max(np.linalg.norm(refined-p, axis=1)) > min(h, w)*.045:
        return None
    refined = np.clip(refined/size, 0, 1).astype(np.float32)
    if not cv.isContourConvex(refined):
        return None
    return tuple(tuple(map(float, point)) for point in refined), confidence



def learned_boundary(rgb):
    # A rotated view can resolve a weak corner heatmap in the original view.
    for turns in (0, 2, 1, 3):
        result = predicted(np.rot90(rgb, turns))
        if result is None:
            continue
        q, confidence = result
        for _ in range(turns):
            q = np.column_stack((1-q[:, 1], q[:, 0]))
        q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
        refined = _refine_prediction(rgb, q, confidence)
        if refined is not None:
            return refined
    return None
