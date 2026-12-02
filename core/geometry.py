from __future__ import annotations

from dataclasses import replace
import threading

import cv2 as cv
import numpy as np

from .model import Geometry
from .local_models import ModelUnavailable, model_bytes
from .surface import (content_supports_dewarp, curved_content, detect_surface,
                      rectify, valid_surface)
from .corners import learned_boundary
from .visible_edges import visible_edges
from .sources import check_size
from .table_geometry import flatten_table, measure_table, table_coordinates

_net = None
_net_lock = threading.Lock()


def small(rgb, edge):
    h, w = rgb.shape[:2]
    scale = min(1., edge/max(h, w))
    if scale == 1:
        return rgb
    return cv.resize(rgb, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv.INTER_AREA)


def ordered(points):
    pts = np.asarray(points, np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1]-center[1], pts[:, 0]-center[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def valid_quad(q):
    p = np.asarray(q, np.float32)
    return (p.shape == (4, 2) and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            and cv.isContourConvex(p) and cv.contourArea(p, oriented=True) > .008
            and min(np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1)) > .025)


def refine_boundary(points, gray, distance):
    """Fit each long paper edge independently, including a shadowed corner."""
    h, w = gray.shape
    lines = []
    reliability = []
    fraction = np.linspace(.045, .955, 60)
    radius = min(w, h)*.045
    shifts = np.linspace(-radius, radius, 71)
    da, db = np.meshgrid(shifts, shifts)
    offset = da.ravel()[:, None]*(1-fraction)+db.ravel()[:, None]*fraction
    for p, q in zip(points, np.roll(points, -1, axis=0)):
        vec = q-p
        n = np.array([-vec[1], vec[0]])/np.linalg.norm(vec)
        base = p + fraction[:, None]*vec
        xy = base[None, :, :] + offset[:, :, None]*n
        def sample(im, at):
            x, y = np.rint(at).astype(np.int32).transpose(2, 0, 1)
            return im[y.clip(0, h-1), x.clip(0, w-1)].astype(np.float32)
        delta = sample(gray, xy+5*n)-sample(gray, xy-5*n)
        broad = sample(gray, xy+12*n)-sample(gray, xy-12*n)
        supported = sample(distance, xy) <= 2.6
        votes = supported*(.22+.48*np.clip(delta/23, 0, 1)+.30*np.clip(broad/23, 0, 1))
        score = votes.mean(axis=1) - .035*np.mean(abs(offset), axis=1)/radius
        k = int(score.argmax())
        a, b = p+da.ravel()[k]*n, q+db.ravel()[k]*n
        lines.append(np.cross(np.r_[a, 1.], np.r_[b, 1.]))
        reliability.append(float(votes[k].mean()))
    cross = np.cross(np.roll(lines, 1, axis=0), lines)
    if min(abs(cross[:, 2])) < 1e-6:
        return points, False
    refined = (cross[:, :2]/cross[:, 2:]).astype(np.float32)
    if (not cv.isContourConvex(refined) or max(np.linalg.norm(refined-points, axis=1)) > radius*1.9
            or not .78 < cv.contourArea(refined)/cv.contourArea(points) < 1.28):
        return points, False
    # A single side on the frame can be retained if the other three are visible.
    for i, support in enumerate(reliability):
        side = refined[[i, (i+1)%4]]
        on_frame = any(np.all(abs(side[:, axis]-edge) < 5) for axis, edge in ((0, 0), (1, 0), (0, w-1), (1, h-1)))
        if support < .41 and not on_frame:
            return points, False
    return refined, True


def frame_filling_paper(gray):
    """Measure an almost full-frame sheet against a dark surround, including a clipped side."""
    h, w = gray.shape
    rim = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    dark = np.percentile(rim, 20)
    paper = np.median(gray[h//6:5*h//6, w//6:5*w//6])
    if dark > 68 or paper-dark < 65:
        return None
    cut = dark+.49*(paper-dark)
    light = np.uint8(gray > cut)
    contours = cv.findContours(light, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    contour = max(contours, key=cv.contourArea)
    if cv.contourArea(contour) < .76*w*h:
        return None
    hull = cv.convexHull(contour)
    if cv.contourArea(contour) < .965*cv.contourArea(hull):
        return None
    return _four_paper_sides(gray, cut, hull) or _clipped_paper(gray, cut, contour)


def _four_paper_sides(gray, cut, hull):
    h, w = gray.shape
    # The hull bridges ink that touches the paper edge. Keep its curved outline
    # separate from the four lines used for perspective correction.
    outline = cv.approxPolyDP(hull, .4, True).reshape(-1, 2)
    mask = np.zeros_like(gray)
    cv.fillConvexPoly(mask, outline, 1)
    lines = []
    visible = 0
    for side, (columns, intensity) in enumerate(((mask.T, gray.T), (mask[:, ::-1], gray[:, ::-1]),
                                                 (mask[::-1].T, gray[::-1].T), (mask, gray))):
        indices = np.linspace(.08, .92, 75)*(len(columns)-1)
        indices = np.rint(indices).astype(int)
        depths = columns[indices].argmax(axis=1)
        if np.percentile(depths, 90) > .14*min(w, h):
            return None
        # The sheet must meet the image frame, or show a sustained dark/light step.
        inner = intensity[indices, (depths+4).clip(0, columns.shape[1]-1)].astype(float)
        outer = intensity[indices, (depths-4).clip(0, columns.shape[1]-1)].astype(float)
        strong = (depths >= 2) & (inner-outer > 38)
        if strong.mean() >= .75:
            visible += 1
            m, b = np.polyfit(indices[strong], depths[strong], 1)
            if np.percentile(np.abs(depths[strong]-(m*indices[strong]+b)), 90) > .012*min(w, h):
                return None
        elif np.mean((depths <= 1) & (inner > cut)) >= .90:
            m, b = 0., 0.
        else:
            return None
        line = ((m, -1, b), (1, m, b-w+1), (m, 1, b-h+1), (-1, m, b))[side]
        lines.append(line)
    if visible < 3:
        return None
    cross = np.cross(np.roll(lines, 1, axis=0), lines)
    if min(abs(cross[:, 2])) < .5:
        return None
    size = np.array([w-1, h-1])
    q = np.clip(cross[:, :2]/cross[:, 2:]/size, 0, 1)
    if not valid_quad(q):
        return None
    points = tuple(tuple(map(float, p)) for p in q)
    polygon = tuple(tuple(map(float, p)) for p in outline/size)
    return Geometry(points, .94 if visible == 4 else .89, False, outline=polygon)


def _clipped_paper(gray, cut, contour):
    """Follow a bowed sheet when only two adjacent physical edges are in shot."""
    h, w = gray.shape
    silhouette = np.zeros_like(gray)
    cv.drawContours(silhouette, [contour], 0, 1, cv.FILLED)
    # Close narrow bites (a letter or stamp touching the edge), while retaining
    # broad inward curves of the actual sheet rather than bridging them by a hull.
    radius = max(3, round(min(w, h)*.009))
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    margin = 2*radius
    padded = cv.copyMakeBorder(silhouette, margin, margin, margin, margin, cv.BORDER_REPLICATE)
    silhouette = cv.morphologyEx(padded, cv.MORPH_CLOSE, disk)[margin:-margin, margin:-margin].copy()
    sides = ((silhouette.T, gray.T), (silhouette[:, ::-1], gray[:, ::-1]),
             (silhouette[::-1].T, gray[::-1].T), (silhouette, gray))
    visible = []
    lines = []
    changes_depth = False
    for side, (mask, light) in enumerate(sides):
        pos = np.rint(np.linspace(.055, .945, 129)*(len(mask)-1)).astype(int)
        depths = mask[pos].argmax(axis=1)
        if np.percentile(depths, 90) > .12*min(w, h):
            return None
        inner = light[pos, (depths+4).clip(0, mask.shape[1]-1)].astype(float)
        outer = light[pos, (depths-4).clip(0, mask.shape[1]-1)].astype(float)
        step = (depths >= 1) & (inner-outer >= 42) & (outer < cut)
        clipped = (depths <= 1) & (inner > cut)
        if np.mean(step | clipped) < .92:
            return None
        if step.mean() >= .80:
            visible.append(side)
            x, y = pos[step], depths[step]
            changes_depth |= np.ptp(np.percentile(y, [10, 90])) > max(2.5, .006*min(w, h))
        # A partially clipped edge has no reliable vanishing direction.
        # Keep that side exactly at the camera boundary. For visible edges
        # put the line outside the observed silhouette, preserving bowed tips.
        if clipped.mean() >= .10:
            m, b = 0., 0.
        else:
            x, y = pos[step], depths[step]
            m = np.polyfit(x, y, 1)[0]
            if abs(m) > .23 or np.ptp(y-m*x) > .07*min(w, h):
                return None
            all_pos = np.arange(len(mask))
            all_depths = mask.argmax(axis=1)
            usable = mask.any(axis=1)
            b = float(np.min((all_depths-m*all_pos)[usable])) - 1
        lines.append(((m, -1, b), (1, m, b-w+1), (m, 1, b-h+1), (-1, m, b))[side])
    if not changes_depth or not any((i+1) % 4 in visible for i in visible):
        return None
    cross = np.cross(np.roll(lines, 1, axis=0), lines)
    if min(abs(cross[:, 2])) < .5:
        return None
    extent = np.array([w-1, h-1])
    quad = np.clip(cross[:, :2]/cross[:, 2:]/extent, 0, 1)
    if not valid_quad(quad):
        return None
    exterior = max(cv.findContours(silhouette, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0], key=cv.contourArea)
    outline = cv.approxPolyDP(exterior, .45, True).reshape(-1, 2)/extent
    return Geometry(tuple(tuple(map(float, p)) for p in quad), .85, False,
                    outline=tuple(tuple(map(float, p)) for p in outline))


def detect(rgb, use_models=True):
    sample = small(rgb, 880)
    h, w = sample.shape[:2]
    if min(h, w) < 45:
        return Geometry(None, 0, True)
    gray = cv.cvtColor(sample, cv.COLOR_RGB2GRAY)
    full = frame_filling_paper(gray)
    if full is not None:
        return full
    # Cross-check neural predictions against color steps before cropping.
    learned = learned_boundary(sample) if use_models else None
    if learned is not None:
        quad, score = learned
        return Geometry(quad, score, False)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    lab = cv.cvtColor(sample, cv.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1]-128, lab[:, :, 2]-128)
    paper = cv.GaussianBlur(np.uint8(np.clip(lab[:, :, 0]-1.45*chroma, 0, 255)), (5, 5), 0)
    contrast = cv.createCLAHE(2., (8, 8)).apply(blur)
    edges = cv.bitwise_or(cv.Canny(contrast, 28, 85), cv.Canny(paper, 22, 60))
    distance = cv.distanceTransform(255-edges, cv.DIST_L2, 3)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    masks = [cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel, iterations=2)]
    _, whiteness = cv.threshold(paper, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)
    masks.append(cv.morphologyEx(whiteness, cv.MORPH_CLOSE, kernel, iterations=2))
    for level in [cv.threshold(blur, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU)[0], np.percentile(blur, 53)]:
        masks.append(cv.morphologyEx(np.uint8(blur > level)*255, cv.MORPH_CLOSE, kernel, iterations=2))

    best = None
    best_score = 0.
    for mask in masks:
        contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours, key=cv.contourArea, reverse=True)[:20]:
            hull = cv.convexHull(contour)
            if cv.contourArea(hull) < .16*w*h:
                continue
            for eps in (.012, .024, .042):
                poly = cv.approxPolyDP(hull, eps*cv.arcLength(hull, True), True)
                if len(poly) != 4:
                    continue
                pts = ordered(poly)
                area = cv.contourArea(pts)/(w*h)
                if not .16 <= area <= .97:
                    continue
                sides = np.roll(pts, -1, axis=0)-pts
                lengths = np.linalg.norm(sides, axis=1)
                if min(lengths) < .14*min(h, w):
                    continue
                unit = sides/lengths[:, None]
                cosine = np.abs((unit*np.roll(unit, 1, axis=0)).sum(axis=1))
                if cosine.max() > .79:
                    continue
                aspect = (lengths[0]+lengths[2])/(lengths[1]+lengths[3])
                if not .24 < aspect < 4.2:
                    continue
                supports, steps, contacts = [], [], 0
                for p, d, u in zip(pts, sides, unit):
                    line = p + np.linspace(.06, .94, 44)[:, None]*d
                    normal = np.array([-u[1], u[0]])
                    offset = max(5, min(w, h)*.016)*normal
                    def values(img, at):
                        x, y = np.rint(at).astype(int).T
                        return img[y.clip(0, h-1), x.clip(0, w-1)].astype(float)
                    outside = line-offset
                    valid = ((outside[:, 0] > 0) & (outside[:, 0] < w-1) &
                             (outside[:, 1] > 0) & (outside[:, 1] < h-1))
                    contacts += int(valid.mean() < .55)
                    supports.append((values(distance, line) < 4.8).mean())
                    delta = values(paper, line+offset)-values(paper, outside)
                    steps.append(np.median(delta[valid]) if valid.any() else 0.)
                # A dark rectangle printed on paper has little sustained inside/outside contrast.
                if contacts > 1 or sum(s > 5 for s in steps) < 3 or np.median(supports) < .56:
                    continue
                score = (.27*np.mean(supports) + .25*np.mean(np.clip(np.array(steps)/28, 0, 1))
                         + .16*(1-cosine.mean()) + .15*min(1, area/.55)
                         + .10*min(1, min(aspect, 1/aspect)/.52) + .07*(1-contacts*.7))
                if score > best_score:
                    best_score, best = float(score), pts
                break
    if best is None or best_score < .765:
        return Geometry(None, best_score, True)
    best, confirmed = refine_boundary(best, paper, distance)
    if not confirmed:
        return Geometry(None, min(best_score, .70), True)
    # A small outward allowance protects strokes at the document edge.
    best = best.mean(axis=0) + 1.006*(best-best.mean(axis=0))
    q = np.clip(best/[w-1, h-1], 0, 1)
    return Geometry(tuple(tuple(map(float, p)) for p in q), best_score, False)


def table_frame(rgb):
    """Use an intact multi-cell table to refine a slightly bowed sheet's axes."""
    gray = cv.cvtColor(small(rgb, 950), cv.COLOR_RGB2GRAY)
    h, w = gray.shape
    field = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ink = np.uint8(cv.subtract(field, gray) > 14)*255
    closed = cv.morphologyEx(ink, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, tree = cv.findContours(closed, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return None
    for i in sorted(range(len(contours)), key=lambda k: cv.contourArea(contours[k]), reverse=True):
        area = cv.contourArea(contours[i])
        if area < .20*w*h:
            break
        if tree[0, i, 3] >= 0:
            continue
        cells = np.flatnonzero(tree[0, :, 3] == i)
        if sum(cv.contourArea(contours[j]) > .008*w*h for j in cells) < 3:
            continue
        hull = cv.convexHull(contours[i])
        poly = cv.approxPolyDP(hull, .007*cv.arcLength(hull, True), True)
        if len(poly) != 4 or area < .975*cv.contourArea(poly):
            continue
        p = ordered(poly)
        unit = p/[w-1, h-1]
        if unit.min() < .012 or unit.max() > .988:
            continue
        sides = np.roll(p, -1, axis=0)-p
        drift = max(abs(sides[0, 1]/max(1, abs(sides[0, 0]))), abs(sides[2, 1]/max(1, abs(sides[2, 0]))),
                    abs(sides[1, 0]/max(1, abs(sides[1, 1]))), abs(sides[3, 0]/max(1, abs(sides[3, 1]))))
        if .003 < drift < .075:
            return tuple(tuple(map(float, a)) for a in unit)
    return None


def _perspective_map(shape, quad, grid=None):
    """Return the established crop transform and size without sampling pixels."""
    h, w = shape[:2]
    p = (np.asarray(quad)*[w-1, h-1]).astype(np.float32)
    sides = np.linalg.norm(np.roll(p, -1, axis=0)-p, axis=1)
    a, b = (sides[0]+sides[2])/2, (sides[1]+sides[3])/2
    # Recover metric aspect from two orthogonal vanishing directions when conditioned.
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    H = cv.getPerspectiveTransform(unit, p)
    u, v = H[:, 0].copy(), H[:, 1].copy()
    for vec in (u, v):
        vec[:2] -= vec[2]*np.array([w/2, h/2])
    denom = u[2]*v[2]
    if abs(denom) > 1e-7:
        f2 = -np.dot(u[:2], v[:2])/denom
        if (.35*max(h, w))**2 < f2 < (3*max(h, w))**2:
            u[2] *= np.sqrt(f2)
            v[2] *= np.sqrt(f2)
            ratio = np.linalg.norm(u)/np.linalg.norm(v)
            if .62 < ratio/(a/b) < 1.6:
                a, b = np.sqrt(a*b*ratio), np.sqrt(a*b/ratio)
    ow, oh = max(2, round(a)), max(2, round(b))
    check_size(ow, oh)
    frame = unit*np.array([ow-1, oh-1], np.float32)
    M = cv.getPerspectiveTransform(p, frame)
    if grid is not None:
        table = np.float32(grid)*np.float32([ow-1, oh-1])
        size = np.linalg.norm(np.roll(table, -1, axis=0)-table, axis=1)
        target = (unit-.5)*np.float32([(size[0]+size[2])/2, (size[1]+size[3])/2])+table.mean(axis=0)
        align = cv.getPerspectiveTransform(table, target)
        mapped = cv.perspectiveTransform(frame[None], align)[0]
        left, top = np.floor(mapped.min(axis=0))
        width, height = np.ceil(mapped.max(axis=0))-[left, top]+1
        if width <= 1.15*ow and height <= 1.15*oh:
            T = np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]], np.float64)
            check_size(int(width), int(height))
            return T@align@M, (int(width), int(height))
    return M, (ow, oh)


def warp(rgb, quad, grid=None):
    if quad is None:
        return rgb
    matrix, size = _perspective_map(rgb.shape, quad, grid)
    return cv.warpPerspective(rgb, matrix, size, flags=cv.INTER_CUBIC,
                              borderMode=cv.BORDER_CONSTANT, borderValue=(255, 255, 255))


def orientation(rgb):
    global _net
    h, w = rgb.shape[:2]
    factor = 256/min(w, h)
    # Sample just the center crop to avoid allocating a huge strip on panoramas.
    side = max(1, round(224/factor))
    x, y = (w-side)//2, (h-side)//2
    inp = cv.resize(rgb[y:y+side, x:x+side], (224, 224)).astype(np.float32)/255
    inp = (inp-np.float32([.485, .456, .406]))/np.float32([.229, .224, .225])
    try:
        with _net_lock:
            if _net is None:
                _net = cv.dnn.readNetFromONNX(np.frombuffer(model_bytes("orientation.onnx"), np.uint8))
            _net.setInput(inp.transpose(2, 0, 1)[None].copy())
            probs = _net.forward().ravel()
    except (OSError, cv.error) as exc:
        raise ModelUnavailable("orientation.onnx") from exc
    return int(np.argmax(probs)) if probs.max() >= .82 else 0


def text_skew(gray):
    """Find a shared baseline angle for ordinary text without table rules."""
    field = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    ink = np.uint8(field.astype(np.int16)-gray > 24)
    n, labels, stats, _ = cv.connectedComponentsWithStats(ink)
    if n < 22:
        return None
    w, h, a = stats[:, 2], stats[:, 3], stats[:, 4]
    keep = (w >= 2) & (h >= 3) & (h <= gray.shape[0]*.065) & (w <= gray.shape[1]*.12) & (a >= 5)
    keep[0] = False
    y, x = np.nonzero(keep[labels])
    if len(x) < 180 or np.ptp(x) < .32*gray.shape[1]:
        return None
    stride = max(1, len(x)//18000)
    x, y = x[::stride], y[::stride]
    def score(angle):
        rows = np.rint(y-x*np.tan(np.radians(angle))).astype(int)
        counts = np.bincount(rows-rows.min()).astype(float)
        return np.sum(np.diff(np.convolve(counts, [.25, .5, .25]))**2)
    angles = np.arange(-17., 17.1, .5)
    scores = np.array([score(angle) for angle in angles])
    peak = scores.argmax()
    angle = angles[peak]
    if peak in (0, len(angles)-1) or scores[peak] < 1.12*max(scores[np.abs(angles-angle) > 2.5]):
        return None
    if abs(angle) < .35 or scores[peak] < 1.18*score(0):
        return 0.
    return float(max(np.arange(angle-.4, angle+.41, .1), key=score))


def skew(rgb):
    gray = cv.cvtColor(small(rgb, 800), cv.COLOR_RGB2GRAY)
    baseline = text_skew(gray)
    if baseline is not None:
        return baseline
    edges = cv.Canny(gray, 50, 145)
    lines = cv.HoughLinesP(edges, 1, np.pi/360, 35, minLineLength=max(30, gray.shape[1]//9), maxLineGap=9)
    if lines is None:
        return 0.
    slopes = []
    for x, y, xx, yy in lines[:, 0]:
        ang = np.degrees(np.arctan2(yy-y, xx-x))
        if abs(ang) <= 7:
            slopes.append(ang)
    if len(slopes) >= 5:
        med = float(np.median(slopes))
        if np.mean(np.abs(np.array(slopes)-med) < .9) >= .67:
            return med if abs(med) > .35 else 0.
    return 0.


def surface_plane(surface, outline):
    """Fit one perspective transform and enclose the entire visible paper contour."""
    corners = np.float32(surface[[0, 0, -1, -1], [0, -1, -1, 0]])
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    to_plane = cv.getPerspectiveTransform(corners, unit)
    border = cv.perspectiveTransform(np.float32(outline)[None], to_plane)[0]
    low, high = border.min(axis=0), border.max(axis=0)
    outer = low + unit * (high - low)
    quad = cv.perspectiveTransform(outer[None], cv.getPerspectiveTransform(unit, corners))[0]
    return tuple(tuple(map(float, point)) for point in quad)


def clean_page(rgb):
    """Recognize a flat white raster page, including a page with an inset photograph."""
    sample = small(rgb, 700)
    h, w = sample.shape[:2]
    if min(h, w) < 60:
        return False
    floor = sample.min(axis=2)
    white = floor >= 249
    if white.mean() < .53:
        return False
    # Blank margins surround the layout even when a capture has a thin viewer border.
    # A white desk around a darker piece of paper only satisfies the margins test.
    y, x = max(2, h//13), max(2, w//13)
    margins = (white[:y], white[-y:], white[:, :x], white[:, -x:])
    if min(edge.mean() for edge in margins) < .46 or white[y:-y, x:-x].mean() < .46:
        return False
    # Shaded paper has broad, almost white areas below the digital white point.
    near_white = (floor >= 206) & (floor < 246) & (np.ptp(sample, axis=2) < 12)
    return cv.erode(near_white.astype(np.uint8), np.ones((7, 7), np.uint8)).mean() < .013


def clean_page_geometry(rgb):
    gray = cv.cvtColor(small(rgb, 800), cv.COLOR_RGB2GRAY)
    # Direction and baseline should come from the writing outside large illustrations.
    density = cv.blur(np.float32(gray < 234), (9, 9))
    blocks = cv.morphologyEx(np.uint8(density > .53), cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    for contour in cv.findContours(blocks, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        if cv.contourArea(contour) > .009*gray.size:
            cv.drawContours(gray, [cv.convexHull(contour)], 0, 255, cv.FILLED)
    geom = Geometry(None, 1., False, preserve_tones=True)
    if np.count_nonzero(gray < 180) < .001*gray.size:
        return geom
    try:
        turns = orientation(cv.cvtColor(gray, cv.COLOR_GRAY2RGB))
    except ModelUnavailable as exc:
        return replace(geom, review=True, model_notice=f"请核对阅读方向（{exc}）。")
    angle = text_skew(np.ascontiguousarray(np.rot90(gray, turns)))
    return replace(geom, turns=turns, angle=angle or 0.)


def inset_picture(view, kept):
    """An inset print is darker on the inside and surrounded by paper carrying other marks."""
    h, w = kept.shape
    if kept.mean() > .82 or kept.mean() < .012:
        return False
    gray = cv.cvtColor(view, cv.COLOR_RGB2GRAY)
    pad = max(5, round(min(w, h)*.023))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*pad+1, 2*pad+1))
    inner = (kept != 0) & (cv.erode(kept, kernel) == 0)
    outer = (kept == 0) & (cv.dilate(kept, kernel) != 0)
    if min(inner.sum(), outer.sum()) < 60:
        return False
    paper = np.median(gray[outer])
    if (paper < 85 or np.mean(gray[outer] >= paper-15) < .75
            or np.mean(gray[inner] < paper-24) < .47
            or np.percentile(gray[kept != 0], 80)-float(np.percentile(gray[kept != 0], 20)) < 32):
        return False
    # Require writing surrounded by similar paper well outside the picture.
    surround = cv.medianBlur(gray, 9)
    marks = np.uint8((cv.dilate(kept, kernel) == 0) & (abs(surround.astype(int)-paper) < 32)
                     & (cv.subtract(surround, gray) > 24))
    _, _, stats, _ = cv.connectedComponentsWithStats(marks)
    letters = stats[1:]
    return np.count_nonzero((letters[:, 4] >= 4) & (letters[:, 2] < .11*w)
                            & (letters[:, 3] < .08*h)) >= 6


def crop_cuts_ink(rgb, geom):
    """Check the area an automatic crop or its paper mask would discard."""
    if geom.corners is None:
        return False
    view = small(rgb, 800)
    h, w = view.shape[:2]
    if min(h, w) < 60:
        return False
    scale = np.float32([w-1, h-1])
    kept = np.zeros((h, w), np.uint8)
    cv.fillConvexPoly(kept, np.int32(np.rint(np.asarray(geom.corners)*scale)), 1)
    if geom.outline:
        silhouette = np.zeros_like(kept)
        cv.fillPoly(silhouette, [np.int32(np.rint(np.asarray(geom.outline)*scale))], 1)
        kept &= silhouette
    if not kept.any():
        return True
    if kept.all():
        return False
    if inset_picture(view, kept):
        return True
    # Sample the nearby paper, away from the actual boundary. Compare its
    # color at both the exterior mark and the midpoint back to the document.
    inside = cv.erode(kept, np.ones((9, 9), np.uint8))
    if not inside.any():
        return True
    distance, labels = cv.distanceTransformWithLabels(1-inside, cv.DIST_L2, 5,
                                                       labelType=cv.DIST_LABEL_PIXEL)
    area = (kept == 0) & (distance < .27*min(w, h))
    if not area.any():
        return False
    lab = cv.cvtColor(view, cv.COLOR_RGB2LAB)
    paper = cv.medianBlur(lab, 7)
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    paper[:, :, 0] = cv.morphologyEx(paper[:, :, 0], cv.MORPH_CLOSE, disk)
    dark = cv.subtract(paper[:, :, 0], lab[:, :, 0])
    yy, xx = np.nonzero(area & (dark >= 20))
    if len(xx) < 12:
        return False
    rows, cols = np.nonzero(inside)
    nearest = np.zeros((labels.max()+1, 2), np.int32)
    nearest[labels[rows, cols]] = np.column_stack((rows, cols))
    ry, rx = nearest[labels[yy, xx]].T
    local = paper[yy, xx].astype(np.int16)
    ref = paper[ry, rx].astype(np.int16)
    mid = paper[(yy+ry)//2, (xx+rx)//2].astype(np.int16)
    continuous = ((local[:, 0] > 50) & (abs(local[:, 0]-ref[:, 0]) < 19)
                  & (abs(mid[:, 0]-ref[:, 0]) < 19)
                  & (np.max(abs(local[:, 1:]-ref[:, 1:]), axis=1) < 9)
                  & (np.max(abs(mid[:, 1:]-ref[:, 1:]), axis=1) < 9))
    marks = np.zeros_like(kept)
    marks[yy[continuous], xx[continuous]] = 1
    _, ids, stats, _ = cv.connectedComponentsWithStats(marks)
    widths, heights, sizes = stats[:, 2], stats[:, 3], stats[:, 4]
    cap = min(w, h)
    plausible = ((widths >= 2) & (heights >= 2) & (sizes >= 5)
                 & (widths < .23*cap) & (heights < .23*cap)
                 & (sizes > .10*widths*heights))
    plausible[0] = False
    # Look for a group of strokes (text in either orientation) or a single
    # sizeable, high-contrast mark such as a signature. Dust is insufficient.
    if np.any(plausible & (sizes > max(35, .00024*cap*cap))
              & (np.minimum(widths, heights) > .012*cap)):
        return True
    if np.count_nonzero(plausible) < 3:
        return False
    usable = np.uint8(plausible[ids])
    pad = max(3, round(.021*cap))
    groups = cv.dilate(usable, np.ones((pad, pad), np.uint8))
    _, clusters = cv.connectedComponents(groups)
    centers = np.flatnonzero(plausible)
    owners = np.zeros(len(stats), np.int32)
    owners[ids[usable != 0]] = clusters[usable != 0]
    return np.bincount(owners[centers]).max() >= 3


def _retain_safe_plane(rgb, geom):
    """Discard an unsafe silhouette without discarding a safe planar crop.

    A rejected surface model may still supply an outline. It must not mask a
    margin note that the perspective quadrilateral already includes. Keep the
    original ink check on both candidates, and never change a validated surface
    or a table mapping that was measured using the silhouette.
    """
    if (geom.corners is not None and geom.outline and geom.surface is None
            and geom.grid is None and geom.mesh is None and crop_cuts_ink(rgb, geom)):
        plane = replace(geom, outline=None)
        if not crop_cuts_ink(rgb, plane):
            return plane
    return geom


def analyze(rgb, page):
    if page.corners is None and not page.native and clean_page(rgb):
        # Digital page captures already have their page coordinates and tonal range.
        # A neural locator can confidently lock onto an inset photo on these pages.
        return clean_page_geometry(rgb)
    try:
        geom = _analyze(rgb, page, True)
        guarded = page.corners is None and page.source.kind == "image"
        if guarded:
            geom = _retain_safe_plane(rgb, geom)
        if page.corners is None and page.source.kind == "image" and crop_cuts_ink(rgb, geom):
            geom = _analyze(rgb, page, True, repair=True)
        else:
            return geom
    except ModelUnavailable as exc:
        geom = _analyze(rgb, page, False)
        geom = replace(geom, review=True, model_notice=f"已使用兼容算法，请核对方向和纸边（{exc}）。")
    if page.corners is None and page.source.kind == "image":
        geom = _retain_safe_plane(rgb, geom)
    if page.corners is None and page.source.kind == "image" and crop_cuts_ink(rgb, geom):
        upright = np.ascontiguousarray(np.rot90(rgb, geom.turns))
        mesh = measure_table(upright)
        return Geometry(None, geom.confidence, True, turns=geom.turns, mesh_turns=geom.turns,
                        mesh=mesh, angle=0 if mesh else skew(upright), model_notice=geom.model_notice)
    return geom


def _camera_surface(surface, turns):
    if surface is not None and turns:
        # Return both grid indices and source coordinates to camera space.
        surface = np.rot90(surface, -turns)
        for _ in range(turns):
            surface = np.stack((1-surface[:, :, 1], surface[:, :, 0]), axis=-1)
    return surface


def _validated_surface(rgb, surface, turns, *, plane=None, preserve_frame=False):
    if not valid_surface(surface):
        return None
    outline = np.concatenate((surface[0], surface[1:, -1],
                              surface[-1, -2::-1], surface[-2:0:-1, 0]))
    quad = None if preserve_frame else surface_plane(surface, outline)
    sample = small(rgb, 1100)
    before = warp(sample, quad) if plane is None else plane
    after = rectify(sample, surface)
    upright = np.ascontiguousarray(np.rot90(after, turns))
    if not content_supports_dewarp(np.ascontiguousarray(np.rot90(before, turns)), upright):
        return None
    return Geometry(quad, .82, bool(quad is not None and not valid_quad(quad)), turns=turns, surface=surface,
                    outline=None if preserve_frame else tuple(map(tuple, outline)),
                    angle=skew(upright))


def _analyze(rgb, page, use_models, *, repair=False):
    if page.native:
        return Geometry(None, 1., False)
    if page.corners is not None:
        base = Geometry(page.corners, 1., False)
    elif page.source.kind == "scan":
        # A PDF scan already has a page boundary. Avoid cutting off margins.
        base = Geometry(None, 1., False)
    elif repair:
        base = Geometry(None, 0., True)
    else:
        base = detect(rgb, use_models)
    if not repair and base.review and page.source.kind == "image" and page.corners is None:
        visible = visible_edges(small(rgb, 650))
        if visible is not None and visible[1] >= .88:
            base = Geometry(visible[0], visible[1], False)
    surface_tried = False
    if use_models and base.review and page.source.kind == "image" and page.corners is None:
        surface_tried = True
        turns = orientation(rgb)
        upright = np.ascontiguousarray(np.rot90(small(rgb, 880), turns))
        surface = detect_surface(upright, suppress_print=True) if repair else detect_surface(upright)
        surface = _camera_surface(surface, turns)
        if surface is not None:
            outline = np.concatenate((surface[0],surface[1:,-1],surface[-1,-2::-1],surface[-2:0:-1,0]))
            lo,hi = outline.min(axis=0),outline.max(axis=0)
            box = ((lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1]))
            measured = warp(rgb,box)
            mesh = measure_table(np.ascontiguousarray(np.rot90(measured, turns)))
            if mesh is not None:
                return Geometry(box,.82,False,turns=turns,mesh_turns=turns,
                                outline=tuple(map(tuple,outline)),mesh=mesh)
            candidate = _validated_surface(rgb, surface, turns)
            if candidate is not None:
                return candidate
            # A surface prediction identifies the paper, but does not establish
            # that the printed content is curved. A homography preserves lines.
            if cv.contourArea(np.float32(outline)) >= .65:
                base = Geometry(surface_plane(surface, outline), .82, False,
                                outline=tuple(map(tuple, outline)))
    if base.corners is not None and not valid_quad(base.corners):
        # Extrapolated intersections can straighten the visible sheet, but
        # the operator should check any content outside the camera frame.
        base = replace(base, review=True)
    straight = rectify(rgb,base.surface) if base.surface is not None else warp(rgb,base.corners)
    turns = orientation(straight) if use_models else 0
    if page.source.kind == "image" and page.corners is None:
        grid = table_frame(straight) if base.outline else None
        aligned = warp(rgb, base.corners, grid) if grid is not None else straight
        mesh = measure_table(aligned)
        if grid is not None or mesh is not None:
            return replace(base, turns=turns, grid=grid, mesh=mesh)
    if (use_models and not surface_tried and page.corners is None
            and page.source.kind in ("image", "scan")
            and curved_content(np.ascontiguousarray(np.rot90(straight, turns)))):
        upright = np.ascontiguousarray(np.rot90(small(rgb, 880), turns))
        preserve_frame = page.source.kind == "scan"
        surface = detect_surface(upright, preserve_frame=True) if preserve_frame else detect_surface(upright)
        surface = _camera_surface(surface, turns)
        if surface is not None:
            candidate = _validated_surface(rgb, surface, turns, plane=straight,
                                           preserve_frame=preserve_frame)
            if candidate is not None:
                # A reliable existing crop must not be substantially narrowed by
                # a second model. The outer analyze() also checks discarded ink.
                old_area = cv.contourArea(np.float32(base.corners)) if base.corners else 0
                new_area = cv.contourArea(np.float32(candidate.outline)) if candidate.outline else 1
                if new_area >= .90*old_area:
                    return candidate
    return replace(base, turns=turns, angle=skew(np.ascontiguousarray(np.rot90(straight, turns))))


def _remove_tabletop(rgb, source, outline):
    h, w = rgb.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    contour = np.rint(np.asarray(outline)*[w-1, h-1]).astype(np.int32)
    cv.fillPoly(mask, [contour], 1)
    # The dark/light transition varies along the sheet with illumination.
    # Measure the nearby paper, then flood only from confirmed tabletop.
    radius = max(2, int(np.ceil(max(w, h)/440)))
    gray = cv.cvtColor(source, cv.COLOR_RGB2GRAY)
    ref = cv.dilate(small(gray, 880), cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    cut = cv.resize(np.uint8(.95*ref), (w, h))
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    interior = cv.erode(mask, kernel, borderType=cv.BORDER_CONSTANT, borderValue=0)
    # Keep pen strokes entering the edge band from within the document.
    ink = cv.bitwise_and(cv.compare(gray, cv.convertScaleAbs(cut, alpha=.79), cv.CMP_LT), interior)
    protected = cv.dilate(ink, kernel)
    perimeter = np.uint8((mask == 0) | ((interior == 0) & (gray < cut) & (protected == 0)))
    y, x = np.nonzero((perimeter != 0) & (mask != 0))
    colorful = np.ptp(source[y, x], axis=1) > 30
    perimeter[y[colorful], x[colorful]] = 0
    # A clipped photo edge can carry ink. Connect the outer flood only
    # through places where the measured paper outline leaves the frame.
    spill = cv.copyMakeBorder(perimeter, 2, 2, 2, 2, cv.BORDER_CONSTANT, value=1)
    spill[1, 2:-2], spill[-2, 2:-2] = 1-mask[0], 1-mask[-1]
    spill[2:-2, 1], spill[2:-2, -2] = 1-mask[:, 0], 1-mask[:, -1]
    cv.floodFill(spill, None, (0, 0), 2)
    rgb = rgb.copy()
    rgb[spill[2:-2, 2:-2] == 2] = 255
    return rgb


def _deskew_map(width, height, angle):
    matrix = cv.getRotationMatrix2D((width/2, height/2), angle, 1.)
    out_width = int(np.ceil(height*abs(matrix[0, 1])+width*abs(matrix[0, 0])))
    out_height = int(np.ceil(height*abs(matrix[0, 0])+width*abs(matrix[0, 1])))
    check_size(out_width, out_height)
    matrix[:, 2] += [(out_width-width)/2, (out_height-height)/2]
    return matrix, (out_width, out_height)


def _quarter_map(width, height, turns):
    turns %= 4
    if turns == 1:
        quarter = np.array([[0, 1, 0], [-1, 0, width-1], [0, 0, 1]], np.float64)
    elif turns == 2:
        quarter = np.array([[-1, 0, width-1], [0, -1, height-1], [0, 0, 1]], np.float64)
    elif turns == 3:
        quarter = np.array([[0, -1, height-1], [1, 0, 0], [0, 0, 1]], np.float64)
    else:
        quarter = np.eye(3)
    return quarter, (height, width) if turns % 2 else (width, height)


def _bound_sample(rgb, sampled, map_x, map_y):
    """Limit one sampled band to its enclosing 2x2 camera pixels per channel.

    Cubic retains small stroke/gap contrast better than linear interpolation,
    but its negative weights can add dark/bright rims. Local bounds remove
    those excursions without averaging the stroke back into the paper.
    Outside the source is white, matching the renderer's constant border.
    """
    h, w = rgb.shape[:2]
    # Clip before conversion so distant projective coordinates cannot overflow.
    # -2 / size still leave all four neighbors outside, with a white bound.
    ix = np.floor(np.clip(map_x, -2, w)).astype(np.int32)
    iy = np.floor(np.clip(map_y, -2, h)).astype(np.int32)
    low = np.full_like(sampled, 255)
    high = np.zeros_like(sampled)
    for dy in (0, 1):
        for dx in (0, 1):
            x, y = ix+dx, iy+dy
            pixels = rgb[y.clip(0, h-1), x.clip(0, w-1)]
            pixels[(x < 0) | (x >= w) | (y < 0) | (y >= h)] = 255
            np.minimum(low, pixels, out=low)
            np.maximum(high, pixels, out=high)
    np.maximum(sampled, low, out=sampled)
    np.minimum(sampled, high, out=sampled)
    return sampled


def _planar_straighten(rgb, geom, interpolation=None):
    """Compose geometry once; default to cubic within the local camera range."""
    bounded = interpolation is None
    interpolation = cv.INTER_CUBIC if bounded else interpolation
    if geom.corners is None:
        perspective, (width, height) = np.eye(3), rgb.shape[:2][::-1]
    else:
        perspective, (width, height) = _perspective_map(rgb.shape, geom.corners, geom.grid)
    if geom.mesh is None and not geom.angle:
        # Already a single transform: retain OpenCV's fast homography kernel.
        sampled = cv.warpPerspective(rgb, perspective, (width, height), flags=interpolation,
                                     borderMode=cv.BORDER_CONSTANT, borderValue=(255, 255, 255))
        if bounded:
            inverse = np.linalg.inv(perspective)
            xs = np.arange(width, dtype=np.float64)[None, :]
            band = max(1, min(192, 400_000//width))
            for top in range(0, height, band):
                ys = np.arange(top, min(top+band, height), dtype=np.float64)[:, None]
                denominator = inverse[2, 0]*xs + inverse[2, 1]*ys + inverse[2, 2]
                x = (inverse[0, 0]*xs + inverse[0, 1]*ys + inverse[0, 2])/denominator
                y = (inverse[1, 0]*xs + inverse[1, 1]*ys + inverse[1, 2])/denominator
                _bound_sample(rgb, sampled[top:top+len(ys)], x, y)
        return np.ascontiguousarray(np.rot90(sampled, geom.turns))
    mesh_turn, (mesh_width, mesh_height) = _quarter_map(width, height, geom.mesh_turns)
    remaining, (width, height) = _quarter_map(mesh_width, mesh_height, geom.turns-geom.mesh_turns)
    deskew, (out_width, out_height) = _deskew_map(width, height, geom.angle)
    to_crop = cv.invertAffineTransform(deskew)
    to_mesh = np.linalg.inv(remaining)
    to_source = np.linalg.inv(mesh_turn @ perspective)
    result = np.empty((out_height, out_width, 3), np.uint8)
    xs = np.arange(out_width, dtype=np.float64)[None, :]
    band = max(1, min(192, 400_000//out_width))
    for top in range(0, out_height, band):
        ys = np.arange(top, min(top+band, out_height), dtype=np.float64)[:, None]
        x = to_crop[0, 0]*xs + to_crop[0, 1]*ys + to_crop[0, 2]
        y = to_crop[1, 0]*xs + to_crop[1, 1]*ys + to_crop[1, 2]
        # The old second rotation saw only the cropped rectangle. A combined
        # transform must not recover surrounding desktop from the original photo.
        # Linear edge coverage preserves its one-pixel antialiased white border.
        coverage = (np.clip(x+1, 0, 1)*np.clip(width-x, 0, 1)
                    *np.clip(y+1, 0, 1)*np.clip(height-y, 0, 1)).astype(np.float32)
        np.clip(x, 0, width-1, out=x)
        np.clip(y, 0, height-1, out=y)
        x, y = (to_mesh[0, 0]*x + to_mesh[0, 1]*y + to_mesh[0, 2],
                to_mesh[1, 0]*x + to_mesh[1, 1]*y + to_mesh[1, 2])
        if geom.mesh is not None:
            x, y = table_coordinates(x, y, geom.mesh, mesh_width, mesh_height,
                                     rectangular=not geom.angle and (geom.turns-geom.mesh_turns) % 2 == 0)
            # flatten_table historically replicated the cropped page boundary.
            np.clip(x, 0, mesh_width-1, out=x)
            np.clip(y, 0, mesh_height-1, out=y)
        denominator = to_source[2, 0]*x + to_source[2, 1]*y + to_source[2, 2]
        map_x = np.float32((to_source[0, 0]*x + to_source[0, 1]*y + to_source[0, 2])/denominator)
        map_y = np.float32((to_source[1, 0]*x + to_source[1, 1]*y + to_source[1, 2])/denominator)
        sampled = cv.remap(rgb, map_x, map_y, interpolation,
                           borderMode=cv.BORDER_CONSTANT, borderValue=(255, 255, 255))
        if bounded:
            _bound_sample(rgb, sampled, map_x, map_y)
        result[top:top+len(ys)] = np.rint(255-(255-sampled.astype(np.float32))*coverage[:, :, None]).astype(np.uint8)
    return result


def straighten(rgb, geom, rotation, *, edge_source=None):
    if geom.outline:
        rgb = _remove_tabletop(rgb, rgb if edge_source is None else edge_source, geom.outline)
    if geom.surface is None and (geom.corners is not None or geom.mesh is not None):
        return np.ascontiguousarray(np.rot90(_planar_straighten(rgb, geom), -rotation))
    out = rectify(rgb, geom.surface) if geom.surface is not None else warp(rgb, geom.corners, geom.grid)
    if geom.mesh_turns:
        out = np.ascontiguousarray(np.rot90(out, geom.mesh_turns))
    out = flatten_table(out, geom.mesh)
    out = np.ascontiguousarray(np.rot90(out, geom.turns - geom.mesh_turns))
    if geom.angle:
        h, w = out.shape[:2]
        matrix, size = _deskew_map(w, h, geom.angle)
        out = cv.warpAffine(out, matrix, size, borderValue=(255, 255, 255))
    return np.ascontiguousarray(np.rot90(out, -rotation))


def source_paper_mask(rgb, geom):
    """Mask observed paper in camera coordinates, before any white padding."""
    if not geom.outline:
        return None
    sample = small(rgb, 900)
    h, w = sample.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    boundary = np.rint(np.asarray(geom.outline) * [w - 1, h - 1]).astype(np.int32)
    cv.fillPoly(mask, [boundary], 1)
    return mask != 0

