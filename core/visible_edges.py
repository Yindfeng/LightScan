"""Recover perspective from visible stretches of paper edges, including clipped corners."""
from itertools import combinations

import cv2 as cv
import numpy as np


def _samples(lab, points):
    h, w = lab.shape[:2]
    x, y = np.rint(points).astype(int).T
    return lab[y.clip(0, h - 1), x.clip(0, w - 1)]


def _lines(lab):
    h, w = lab.shape[:2]
    detector = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    candidates = []
    for channel in (0, 1, 2):
        segments = detector.detect(lab[:, :, channel].astype(np.uint8))[0]
        if segments is None:
            continue
        segments = segments.reshape(-1, 2, 2)
        lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
        for i in np.argsort(lengths)[::-1][:36]:
            if lengths[i] < .11 * min(w, h):
                break
            a, b = segments[i]
            tangent = (b - a) / lengths[i]
            normal = np.array([-tangent[1], tangent[0]])
            mid = a + np.linspace(.08, .92, 25)[:, None] * (b - a)
            step = np.linalg.norm(_samples(lab, mid + 5 * normal) -
                                  _samples(lab, mid - 5 * normal), axis=1)
            if np.median(step) < 7:
                continue
            line = np.r_[normal, -np.dot(normal, a)]
            candidates.append((lengths[i] * min(1., np.median(step) / 20), line, a, b))
    lines = []
    for _, line, a, b in sorted(candidates, key=lambda item: -item[0]):
        if any(max(abs(a @ other[:2] + other[2]), abs(b @ other[:2] + other[2])) < 4
               for other in lines):
            continue
        lines.append(line)
        if len(lines) == 24:
            break
    return lines


def visible_edges(rgb):
    """Return a quad only if four long color transitions delimit the same sheet."""
    h, w = rgb.shape[:2]
    lab = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2LAB), (3, 3), .7).astype(np.float32)
    lines = _lines(lab)
    pairs = [(a, b) for a, b in combinations(lines, 2) if abs(a[:2] @ b[:2]) > .88]
    extent = np.array([w-1, h-1])
    best_score = 0.
    best = None
    for (a, b), (c, d) in combinations(pairs, 2):
        if max(abs(a[:2] @ c[:2]), abs(b[:2] @ d[:2])) > .72:
            continue
        cross = np.cross([a,b,b,a], [c,c,d,d])
        if np.min(abs(cross[:,2])) < .35:
            continue
        q = (cross[:,:2] / cross[:,2:]).astype(np.float32)
        if not cv.isContourConvex(q) or np.any(q < -.35*extent) or np.any(q > 1.35*extent):
            continue
        area = cv.contourArea(q, oriented=True)
        if not .13*w*h < abs(area) < 1.6*w*h:
            continue
        if area < 0:
            q = q[::-1].copy()
        q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
        supports = []
        for p, v in zip(q, np.roll(q,-1,axis=0)-q):
            normal = np.array([-v[1],v[0]]) / np.linalg.norm(v)
            mid = p + np.linspace(.04,.96,48)[:,None]*v
            mid = mid[((mid > 11) & (mid < extent-11)).all(axis=1)]
            if len(mid) < 12:
                break
            inside = _samples(lab, mid + 7*normal)
            outside = _samples(lab, mid - 7*normal)
            broad = np.linalg.norm(inside-outside,axis=1)
            narrow = np.linalg.norm(_samples(lab,mid+2*normal)-_samples(lab,mid-2*normal),axis=1)
            # Printed rules return to the same paper color on either side.
            step = np.minimum(broad, 1.8*narrow)
            confirmed = (step > 6) & (np.linalg.norm(inside-_samples(lab,mid+11*normal),axis=1)
                                      < np.maximum(9, .7*broad))
            if confirmed.mean() < .54:
                break
            supports.append(float(np.mean(confirmed * np.clip(step / 22, 0, 1))))
        if len(supports) == 4:
            score = .65*np.mean(supports) + .20*min(supports) + .15*min(1.,abs(area)/(.62*w*h))
            if score > max(.73,best_score):
                best_score,best = score,q
    if best is not None:
        return tuple(tuple(map(float, p)) for p in best/extent), float(best_score)
    return None
