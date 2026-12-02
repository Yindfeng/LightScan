"""Validate a learned document surface against observed paper edges in the photo."""

import cv2 as cv
import numpy as np
from .local_models import infer

from .sources import check_size


def _boundary(strip, along, predicted, direction):
    """Search across each predicted edge; a printed rule lacks a sustained color step."""
    length, depth = strip.shape[:2]
    at = np.clip(np.rint(along*(length-1)).astype(int), 0, length-1)
    center = predicted*(depth-1)
    radius = max(12, round(depth*.095))
    offsets = np.arange(-radius, radius+1)
    candidates = np.rint(center[:,None]+offsets).astype(int)
    def sample(step):
        return strip[at[:,None], np.clip(candidates+direction*step, 0, depth-1)].astype(np.float32)
    inside, outside = sample(6), sample(-6)
    wide = np.linalg.norm(inside-outside, axis=2)
    narrow = np.linalg.norm(sample(2)-sample(-2), axis=2)
    # Both sides of a real paper edge have roughly consistent local colors.
    stable = np.linalg.norm(inside-sample(11),axis=2)+np.linalg.norm(outside-sample(-11),axis=2)
    score = np.minimum(wide, 2*narrow) - .55*stable
    score *= 1-.55*np.abs(offsets)/radius
    score[(candidates<3)|(candidates>depth-4)] = -100
    # Track a continuous boundary across the whole side. Independent maxima
    # jump between the sheet, furniture seams and printed characters.
    costs = np.clip(score,0,35)
    paths = np.zeros(costs.shape,np.int32)
    total = costs[0].copy()
    delta = np.abs(offsets[:,None]-offsets)
    for i in range(1,len(at)):
        transitions = total[:,None] - 1.8*delta
        paths[i] = transitions.argmax(axis=0)
        total = costs[i] + transitions.max(axis=0)
    best = np.empty(len(at),np.int32)
    best[-1] = total.argmax()
    for i in range(len(at)-1,0,-1):
        best[i-1] = paths[i,best[i]]
    picked = candidates[np.arange(len(at)),best].astype(float)
    valid = score[np.arange(len(at)),best] > 5.5
    # Fit the boundary only if long stretches agree on a smooth camera-space edge.
    for _ in range(3):
        if valid.sum() < max(7,len(at)*.48):
            break
        poly = np.polyfit(along[valid],picked[valid],2)
        fit = np.polyval(poly,along)
        keep = np.abs(picked-fit) < max(3., .009*depth)
        if np.array_equal(valid,valid & keep):
            break
        valid &= keep
    if valid.mean() >= .55 and np.ptp(along[valid])>.53:
        # Smooth measured deviations from the parabola (bent paper).
        fit = np.polyval(np.polyfit(along[valid],picked[valid],2),along)
        residual = np.interp(along,along[valid],(picked-fit)[valid])
        residual = cv.GaussianBlur(residual[None,:],(5,1),1)[0]
        curve = fit+residual
        # Stacked sheets may have two parallel edges. Walk inwards across the
        # narrow uncertainty band to the last step into continuous paper.
        pos = np.rint(curve[:,None]+direction*np.arange(round(.037*depth)+1)).astype(int)
        def near(delta):
            return strip[at[:,None],np.clip(pos+direction*delta,0,depth-1)].astype(np.float32)
        interior = near(4)
        step = np.linalg.norm(near(2)-near(-2),axis=2)
        smooth = np.maximum(np.linalg.norm(interior-near(8),axis=2),
                            np.linalg.norm(interior-near(14),axis=2))
        difference = np.linalg.norm(interior-near(-3),axis=2)
        transition = (step>5) & (difference>6) & (smooth < np.maximum(5.,.27*difference))
        shift = (transition*np.arange(pos.shape[1])).max(axis=1)
        shift = cv.medianBlur(shift.astype(np.float32)[None,:],5)[0]
        # A second stacked sheet has an edge along most of the side. Reject
        # localized jumps into an annotation or a group of pen strokes.
        typical = np.median(shift)
        coherent = (shift > 2) & (np.abs(shift - typical) <= max(3., .006 * depth))
        if coherent.mean() >= .65 and np.ptp(along[coherent]) > .55:
            shift = np.interp(along, along[coherent], shift[coherent])
        else:
            shift = np.minimum(shift, max(2., .003*depth))
        return np.clip((curve+direction*(shift+1.0))/(depth-1),0,1), True
    border = 0. if direction==1 else 1.
    if np.max(np.abs(predicted-border)) < .18:
        return np.full_like(predicted,border),False
    return None,False


def valid_surface(grid):
    """A usable inverse map must preserve orientation throughout every cell."""
    g = np.asarray(grid)
    if (g.ndim != 3 or g.shape[2] != 2 or min(g.shape[:2]) < 3
            or not np.isfinite(g).all() or g.min() < 0 or g.max() > 1):
        return False
    top, bottom = np.diff(g, axis=1)[:-1], np.diff(g, axis=1)[1:]
    left, right = np.diff(g, axis=0)[:, :-1], np.diff(g, axis=0)[:, 1:]
    determinants = np.stack([dx[:, :, 0]*dy[:, :, 1]-dx[:, :, 1]*dy[:, :, 0]
                             for dx, dy in ((top, left), (top, right),
                                            (bottom, left), (bottom, right))])
    area = determinants.mean(axis=0)
    return bool(determinants.min() > 0 and area.sum() >= .24
                and np.percentile(area, 99) <= 4*np.percentile(area, 1))


def _frame_surface(grid):
    """Keep an existing PDF page's entire perimeter, including its margins."""
    g = np.asarray(grid, dtype=np.float32)
    u, v = np.meshgrid(np.linspace(0, 1, g.shape[1]), np.linspace(0, 1, g.shape[0]))
    identity = np.float32(np.stack((u, v), axis=-1))
    delta = g-identity
    border = np.concatenate((delta[0], delta[-1], delta[:, 0], delta[:, -1]))
    if np.max(np.linalg.norm(border, axis=1)) > .06:
        return None
    u, v = u[:, :, None], v[:, :, None]
    edges = (1-u)*delta[:, :1] + u*delta[:, -1:] + (1-v)*delta[:1] + v*delta[-1:]
    corners = ((1-u)*(1-v)*delta[0, 0] + u*(1-v)*delta[0, -1]
               + (1-u)*v*delta[-1, 0] + u*v*delta[-1, -1])
    g = np.float32(g-edges+corners)
    g[[0, -1]] = identity[[0, -1]]
    g[:, [0, -1]] = identity[:, [0, -1]]
    return g if valid_surface(g) else None


def detect_surface(rgb, *, suppress_print=False, preserve_frame=False):
    h,w = rgb.shape[:2]
    if min(w,h)<96 or max(w,h)>5*min(w,h):
        return None
    tensor = np.ascontiguousarray(rgb[:,:,::-1].transpose(2,0,1)[None],np.float32)/255
    g = (infer("page-grid.onnx", 2, tensor)[0].transpose(1,2,0)+1)*.5
    if not np.isfinite(g).all():
        return None
    if preserve_frame:
        return _frame_surface(g)
    lab = cv.GaussianBlur(cv.cvtColor(rgb,cv.COLOR_RGB2LAB),(3,3),.7)
    # Remove narrow ink strokes from the boundary evidence. Otherwise a row
    # of characters above a ruled table can look like a continuous paper edge.
    if suppress_print:
        lab = cv.medianBlur(lab, 7)
        lab[:, :, 0] = cv.morphologyEx(lab[:, :, 0], cv.MORPH_CLOSE,
                                       cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    u,v = np.linspace(0,1,g.shape[1])[None,:], np.linspace(0,1,g.shape[0])[:,None]
    edges = []
    for strip,side,axis,d in ((lab,g[:,0],0,1),(lab,g[:,-1],0,-1),
                              (lab.transpose(1,0,2),g[0],1,1),(lab.transpose(1,0,2),g[-1],1,-1)):
        line,confirmed = _boundary(strip,side[:,1-axis],side[:,axis],d)
        if line is None:
            return None
        edges.append((line,confirmed))
    if not any(confirmed for _, confirmed in edges):
        return None
    if not suppress_print and (not any(e[1] for e in edges[:2]) or not any(e[1] for e in edges[2:])):
        return None
    # Re-evaluate the curved edges at the final coordinates of the other pair
    # (especially important when an unobserved side extends to the frame).
    original = g.copy()
    for _ in range(2):
        for axis in (0,1):
            start,end = (g[:,0],g[:,-1]) if axis==0 else (g[0],g[-1])
            os,oe = (original[:,0],original[:,-1]) if axis==0 else (original[0],original[-1])
            deltas=[]
            for k,(side,old) in enumerate(((start,os),(end,oe))):
                coords = old[:,1-axis]
                curve = edges[axis*2+k][0]
                if np.any(np.diff(coords)<=0):
                    return None
                pos = side[:,1-axis]
                refined=np.interp(pos,coords,curve)
                for idx,neighbor in ((0,1),(-1,-2)):
                    slope=np.clip((curve[idx]-curve[neighbor])/(coords[idx]-coords[neighbor]),-.5,.5)
                    beyond=pos<coords[0] if idx==0 else pos>coords[-1]
                    refined[beyond] += slope*(pos[beyond]-coords[idx])
                deltas.append(refined-old[:,axis])
            if axis==0:
                g[:,:,0]=original[:,:,0]+(1-u)*deltas[0][:,None]+u*deltas[1][:,None]
            else:
                g[:,:,1]=original[:,:,1]+(1-v)*deltas[0]+v*deltas[1]
    g=np.clip(g,0,1)
    return g if valid_surface(g) else None


def _content_lines(rgb):
    """Measure several text/rule baselines independently of the predicted mesh."""
    h, w = rgb.shape[:2]
    scale = min(1., 880/max(h, w))
    if min(h, w)*scale < 160:
        return []
    gray = cv.cvtColor(cv.resize(rgb, (round(w*scale), round(h*scale)),
                                interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)
    h, w = gray.shape
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    ink = np.uint8(cv.subtract(background, gray) > 25)
    # Join neighboring letters into lines; solid photographs and large graphics
    # are excluded by line height, coverage and foreground density below.
    groups = cv.dilate(ink, np.ones((3, max(9, round(.027*w))), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(groups)
    lines = []
    for label, (x, y, width, height, _) in enumerate(stats[1:], 1):
        if width < .38*w or not 2 <= height < .105*h or y < .025*h or y+height > .975*h:
            continue
        pixels = (labels[y:y+height, x:x+width] == label) & (ink[y:y+height, x:x+width] != 0)
        if pixels.mean() > .55:
            continue
        bins = np.linspace(0, width, 25).astype(int)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            rows, cols = np.nonzero(pixels[:, lo:hi])
            if len(rows) >= max(3, (hi-lo)*.3):
                xs.append(x+(lo+hi)/2)
                ys.append(y+float(np.percentile(rows, 65)))
        if len(xs) < 18 or max(xs)-min(xs) < .36*w:
            continue
        xs, ys = np.asarray(xs)/w, np.asarray(ys)/h
        # Smooth letter-height variation before estimating broad page curvature.
        smooth = cv.GaussianBlur(ys[None], (5, 1), 1, borderType=cv.BORDER_REPLICATE)[0]
        slope = np.polyfit(xs, smooth, 1)
        residual = smooth-np.polyval(slope, xs)
        bend = float(np.percentile(residual, 90)-np.percentile(residual, 10))
        lines.append((float(np.median(ys)), bend, float(max(xs)-min(xs))))
    return sorted(lines)


def curved_content(rgb):
    lines = _content_lines(rgb)
    return (len(lines) >= 4 and lines[-1][0]-lines[0][0] >= .28
            and np.median([line[1] for line in lines]) >= .005)


def content_supports_dewarp(before, after):
    """Accept a mesh only when observed curved writing becomes markedly straighter."""
    old, new = _content_lines(before), _content_lines(after)
    if len(old) < 4 or len(new) != len(old):
        return False
    if min(old[-1][0]-old[0][0], new[-1][0]-new[0][0]) < .28:
        return False
    a, b = np.array(old), np.array(new)
    if abs(np.median(a[:, 2])-np.median(b[:, 2])) > .12:
        return False
    # Straight source lines are a veto: a curved model must not bend a header or
    # a table rule while improving only the bulk of a page.
    if np.any((a[:, 1] <= .0035) & (b[:, 1] > np.maximum(.0045, a[:, 1]+.002))):
        return False
    return bool(np.median(a[:, 1]) >= .005
                and np.median(b[:, 1]) <= .60*np.median(a[:, 1])
                and np.percentile(b[:, 1], 85) <= .78*np.percentile(a[:, 1], 85))


def rectify(rgb, grid):
    """Evaluate the preview grid at source resolution without a full-frame float map."""
    h,w=rgb.shape[:2]
    xy=grid*np.float32([w-1,h-1])
    ow=max(2,round(float(np.median(np.linalg.norm(np.diff(xy,axis=1),axis=2).sum(axis=1))))+1)
    oh=max(2,round(float(np.median(np.linalg.norm(np.diff(xy,axis=0),axis=2).sum(axis=0))))+1)
    check_size(ow,oh)
    out=np.empty((oh,ow,3),np.uint8)
    xs=np.linspace(0,grid.shape[1]-1,ow,dtype=np.float32)
    ix=np.minimum(xs.astype(np.int32),grid.shape[1]-2)
    wx=(xs-ix).astype(np.float32)[None,:,None]
    strips=xy[:,ix]*(1-wx)+xy[:,ix+1]*wx
    band=max(1,min(192,400_000//ow))
    for start in range(0,oh,band):
        ys=np.arange(start,min(start+band,oh),dtype=np.float32)*(grid.shape[0]-1)/(oh-1)
        iy=np.minimum(ys.astype(np.int32),grid.shape[0]-2)
        wy=(ys-iy).astype(np.float32)[:,None,None]
        coords=strips[iy]*(1-wy)+strips[iy+1]*wy
        out[start:start+len(ys)]=cv.remap(rgb,coords,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    return out
