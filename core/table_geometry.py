"""Measure continuous printed rules and gently flatten well-supported table grids."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Rule:
    # Centre of the straight target and measured centres along this rule, in page fractions.
    target: float
    start: float
    end: float
    positions: tuple[float, ...]


@dataclass(frozen=True)
class TableMesh:
    rows: tuple[Rule, ...]
    columns: tuple[Rule, ...]


def _trace(scores, knots, predicted, slope, midpoint):
    h = scores.shape[0]
    peaks = np.full(len(knots), np.nan)
    mid = int(np.argmin(abs(knots-midpoint)))
    for scan in (range(mid, len(knots)), range(mid-1, -1, -1)):
        recent = []
        for k in scan:
            center = predicted[k]
            if recent:
                last = recent[-1]
                local_slope = slope
                if len(recent) >= 3:
                    prior = recent[-3]
                    local_slope = (peaks[last]-peaks[prior])/(knots[last]-knots[prior])
                center = peaks[last]+np.clip(local_slope, -.09, .09)*(knots[k]-knots[last])
            radius = 3 if recent else 4
            lo, hi = max(1, round(center)-radius), min(h-1, round(center)+radius+1)
            if hi <= lo:
                break
            profile = scores[lo:hi, knots[k]]
            best = lo+int(profile.argmax())
            if scores[best, knots[k]] < 13:
                if recent and abs(k-recent[-1]) < 3:
                    continue
                break
            # The weighted centroid gives subpixel locations on antialiased strokes.
            bins = np.arange(max(0, best-2), min(h, best+3))
            weights = np.maximum(scores[bins, knots[k]]-6, 0)
            peaks[k] = np.average(bins, weights=weights)
            recent.append(k)
    return peaks


def _rules(ink):
    h, w = ink.shape
    # Isolate long thin strokes before measuring their centre through the paper bend.
    run = max(5, round(w*.011)) | 1
    lines = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((1, run), np.uint8))
    band = max(9, round(w*.023)) | 1
    scores = cv.blur(lines.astype(np.float32), (band, 1))
    edges = np.uint8(scores > 13)*255
    seeds = cv.HoughLinesP(edges, 1, np.pi/360, max(35, w//14),
                           minLineLength=max(55, w//5), maxLineGap=w//50)
    if seeds is None or len(seeds) > 1200:
        return []
    knots = np.rint(np.linspace(.018*w, .982*w, 55)).astype(int)
    results = []
    for x, y, xx, yy in sorted(seeds[:, 0], key=lambda s: -abs(s[2]-s[0])):
        if xx == x or abs(yy-y) > .075*abs(xx-x):
            continue
        slope = (yy-y)/(xx-x)
        predicted = y+(knots-x)*slope
        # Several Hough segments often describe the same rule.
        middle = (x+xx)/2/(w-1)
        if any(r.start <= middle <= r.end and
               abs((_profile(r, middle)+r.target)*(h-1) - (y+yy)/2) < 3.2 for r in results):
            continue
        peaks = _trace(scores, knots, predicted, slope, (x+xx)/2)
        good = np.flatnonzero(np.isfinite(peaks))
        if len(good) < 18 or (good[-1]-good[0]+1)*.84 > len(good):
            continue
        x0, x1 = knots[good[[0, -1]]]/(w-1)
        ys = peaks[good]
        centre = float(np.median(ys)/(h-1))
        if not .035 < centre < .965 or np.ptp(ys) > .07*h:
            continue
        sample = np.interp(np.arange(good[0], good[-1]+1), good, ys)
        smooth = cv.GaussianBlur(sample[None].astype(np.float32), (7, 1), 1.15,
                                 borderType=cv.BORDER_REPLICATE)[0]
        if np.percentile(abs(smooth[(good-good[0])]-ys), 90) > 1.6:
            continue
        results.append(Rule(centre, float(x0), float(x1), tuple(map(float, smooth/(h-1)))))
    # Reject ambiguous parallel rules, giving priority to longer coverage.
    keep = []
    for row in sorted(results, key=lambda r:r.start-r.end):
        if all(abs(row.target-r.target) > max(.014, 6/h) for r in keep):
            keep.append(row)
    return sorted(keep, key=lambda r:r.target)


def _long_rules(ink):
    # Rules terminating at a picture or merged cell are weak curvature references.
    rules = _rules(ink)
    longest = max((r.end-r.start for r in rules), default=0)
    return [r for r in rules if r.end-r.start >= .84*longest]


def _intersects(row, col):
    return row.start-.035 <= col.target <= row.end+.035 and col.start-.035 <= row.target <= col.end+.035


def _profile(rule, along):
    axis = np.linspace(rule.start, rule.end, len(rule.positions))
    return np.interp(along, axis, rule.positions) - rule.target


def _consistent_rules(rules, cross_length, along_length):
    """Longest sequence of mutually compatible rules, with positive local scale."""
    axis = np.linspace(0, 1, 65)
    profiles = [_profile(r, axis) for r in rules]
    paths = []
    for i, (rule, shift) in enumerate(zip(rules, profiles)):
        peak = np.max(abs(shift))
        if peak >= .032 or np.max(abs(np.diff(shift)))*64*cross_length/along_length > .15:
            paths.append([])
            continue
        path = [i] if peak < .28*rule.target else []
        for j in range(i):
            gap = rule.target-rules[j].target
            if paths[j] and len(paths[j])+1 > len(path) and np.max(abs(shift-profiles[j])) < .12*gap:
                path = paths[j]+[i]
        paths.append(path)
    eligible = [path for path in paths if path and
                np.max(abs(profiles[path[-1]])) < .28*(1-rules[path[-1]].target)]
    return [rules[i] for i in max(eligible, key=len, default=[])]


def measure_table(rgb):
    h, w = rgb.shape[:2]
    scale = min(1., 1050/max(h, w))
    if min(h, w)*scale < 150:
        return None
    gray = cv.cvtColor(cv.resize(rgb, (round(w*scale), round(h*scale)), interpolation=cv.INTER_AREA),
                       cv.COLOR_RGB2GRAY)
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    ink = cv.subtract(background, gray)
    rows = _long_rules(ink)
    cols = _long_rules(ink.T.copy())
    # Printed boundaries must intersect as a grid. A handful of independent
    # baselines, a page rectangle, or a single signature stroke cannot qualify.
    rows = [r for r in rows if sum(_intersects(r, c) for c in cols) >= 2]
    cols = [c for c in cols if sum(_intersects(r, c) for r in rows) >= 3]
    rows = [r for r in rows if sum(_intersects(r, c) for c in cols) >= 2]
    rows = _consistent_rules(rows,h,w)
    cols = _consistent_rules(cols,w,h)
    if (len(rows) < 3 or len(cols) < 2 or rows[-1].target-rows[0].target < .28
            or cols[-1].target-cols[0].target < .28
            or max(max(np.ptp(r.positions) for r in rows)*gray.shape[0],
                   max(np.ptp(c.positions) for c in cols)*gray.shape[1]) < 2.0):
        return None
    return TableMesh(tuple(rows), tuple(cols))


def _offsets(rules, along, across):
    # Each displacement is linearly interpolated between neighbouring printed rules.
    anchors = np.array([0., *(r.target for r in rules), 1.])
    profiles = np.stack([np.zeros_like(along), *(_profile(r, along) for r in rules), np.zeros_like(along)])
    hi = np.searchsorted(anchors, across, side="right").clip(1, len(anchors)-1)
    lo = hi-1
    alpha = ((across-anchors[lo])/(anchors[hi]-anchors[lo]))[:, None]
    return profiles[lo]*(1-alpha)+profiles[hi]*alpha


def _point_offsets(rules, along, across):
    """Evaluate the existing piecewise-linear rule field at arbitrary points."""
    anchors = np.array([0., *(r.target for r in rules), 1.])
    hi = np.searchsorted(anchors, across, side="right").clip(1, len(anchors)-1)
    lo = hi-1
    alpha = (across-anchors[lo])/(anchors[hi]-anchors[lo])
    result = np.zeros_like(along, dtype=np.float32)
    # Evaluate only the two neighboring rules at each point, without allocating
    # a page-sized field for every rule in a large table.
    for index, rule in enumerate(rules, 1):
        lower, upper = lo == index, hi == index
        selected = lower | upper
        if selected.any():
            weight = np.where(lower[selected], 1-alpha[selected], alpha[selected])
            result[selected] += _profile(rule, along[selected])*weight
    return result


def table_coordinates(x, y, mesh, width, height, *, rectangular=False):
    """Compose table flattening with a later source sample; no pixels are read."""
    if mesh is None:
        return x, y
    if rectangular:
        # With no fine rotation the query points form a Cartesian product; use
        # the original separable estimator instead of fitting every point again.
        u, v = x[0]/(width-1), y[:, 0]/(height-1)
        dx = _offsets(mesh.columns, v, u).T*(width-1)
        dy = _offsets(mesh.rows, u, v)*(height-1)
        return x+dx, y+dy
    u, v = x/(width-1), y/(height-1)
    dx = _point_offsets(mesh.columns, v, u)*(width-1)
    dy = _point_offsets(mesh.rows, u, v)*(height-1)
    return x+dx, y+dy


def flatten_table(rgb, mesh):
    if mesh is None:
        return rgb
    h, w = rgb.shape[:2]
    # Banded inverse mapping keeps memory proportional to one strip, even on large photos.
    out = np.empty_like(rgb)
    xs = np.arange(w, dtype=np.float32)
    band_height = max(1, min(160, 400_000//w))
    for top in range(0, h, band_height):
        ys = np.arange(top, min(h, top+band_height), dtype=np.float32)
        dx = _offsets(mesh.columns, ys/(h-1), xs/(w-1)).T*(w-1)
        dy = _offsets(mesh.rows, xs/(w-1), ys/(h-1))*(h-1)
        out[top:top+len(ys)] = cv.remap(rgb, np.float32(xs[None, :]+dx), np.float32(ys[:, None]+dy),
                                        cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
    return out

