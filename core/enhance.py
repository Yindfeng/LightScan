"""Fixed white-paper rendering for photographs and image-only PDF pages."""
import cv2 as cv
import numpy as np

from .geometry import small, straighten


def edge_illumination(gray, paper, chroma):
    """Follow a broad, smooth falloff that continues out of the camera frame."""
    width = min(24, round(min(gray.shape)*.025))
    if width < 10:
        return
    for turn in range(4):
        strip = np.ascontiguousarray(np.rot90(gray, turn)[:, :width])
        # Filtering along the edge ignores crossing pen strokes. Thin rules,
        # hard steps and colored marks cannot establish a lighting gradient.
        quiet = cv.medianBlur(strip, 5)
        field = cv.morphologyEx(quiet, cv.MORPH_CLOSE, np.ones((19, 1), np.uint8))
        field = cv.GaussianBlur(field, (3, 5), .8).astype(np.float32)
        outer = field[:, :2].mean(axis=1)
        inner = np.median(field[:, -4:], axis=1)
        drop = inner-outer
        step = np.diff(field, axis=1)
        reliable = ((drop > 9) & (outer > np.maximum(108, inner*.63))
                    & (step.max(axis=1) < drop*.26+1) & (step.min(axis=1) > -4))
        # Require a sustained run along the edge before lowering the white point.
        confidence = cv.blur(reliable.astype(np.float32)[:, None], (1, 19))
        weight = np.clip((confidence-.68)/.30, 0, 1)
        weight = weight * np.clip((12-np.rot90(chroma, turn)[:, :width])/5, 0, 1)
        field = np.maximum(field, strip.astype(np.float32))
        current = np.rot90(paper, turn)[:, :width]
        current[:] = np.rint(current + weight*np.minimum(0, field-current))


def paper_fields(rgb):
    """Estimate paper brightness and continuous-tone regions at document scale."""
    sample = small(rgb, 900)
    gray = cv.cvtColor(sample, cv.COLOR_RGB2GRAY)
    lab = cv.cvtColor(sample, cv.COLOR_RGB2LAB)
    ab = lab[:, :, 1:].astype(np.float32)-128
    cast = np.median(ab[gray >= np.percentile(gray, 65)], axis=0)
    if np.linalg.norm(cast) > 30:
        cast = np.zeros(2, np.float32)
    chroma = np.linalg.norm(ab-cast, axis=2)
    # Close over letters and rules but retain gradual changes in the underlying sheet.
    radius = max(4, round(min(gray.shape)*.018))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    paper = cv.GaussianBlur(cv.morphologyEx(gray, cv.MORPH_CLOSE, kernel), (0, 0), max(1.5, radius*.43))
    edge_illumination(gray, paper, chroma)

    # Look for filled photographic rectangles against the surrounding sheet.
    # A fine-scale estimate made inside a face or jacket would treat its light
    # areas as paper and remove its continuous range of tones.
    side = max(9, 2*round(min(gray.shape)*.16)+1)
    broad = cv.morphologyEx(gray, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (side, side)))
    filled = (gray < broad.astype(np.float32)*.84) | (chroma > 20)
    density = cv.blur(np.uint8(filled)*255, (9, 9))
    regions = cv.morphologyEx(np.uint8(density > 166)*255, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    photo = np.zeros_like(gray)
    for contour in cv.findContours(regions, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        area = cv.contourArea(contour)
        if area < gray.size*.0013:
            continue
        center, (cw, ch), angle = cv.minAreaRect(contour)
        if min(cw, ch) < max(10, min(gray.shape)*.025) or area < .83*cw*ch:
            continue
        corners = np.rint(cv.boxPoints((center, (cw+5, ch+5), angle))).astype(np.int32)
        x, y, w, h = cv.boundingRect(corners)
        # Use the paper immediately around the photograph as its white point.
        xa, ya = max(0, x-9), max(0, y-9)
        xb, yb = min(gray.shape[1], x+w+9), min(gray.shape[0], y+h+9)
        shape = np.zeros((yb-ya, xb-xa), np.uint8)
        cv.fillConvexPoly(shape, corners-[xa, ya], 255)
        inside = shape != 0
        if np.mean(filled[ya:yb, xa:xb][inside]) < .61:
            continue
        ring = (cv.dilate(shape, np.ones((15, 15), np.uint8)) != 0) & ~inside
        if ring.any():
            white_point = np.percentile(gray[ya:yb, xa:xb][ring], 65)
            paper[ya:yb, xa:xb][inside] = max(40, round(white_point))
            photo[ya:yb, xa:xb] |= shape
    photo = cv.GaussianBlur(photo, (0, 0), .75)
    return np.dstack((paper, photo)), cast


def enhance(rgb):
    fields, cast = paper_fields(rgb)
    h, w = rgb.shape[:2]
    sy, sx = fields.shape[0]/h, fields.shape[1]/w
    output = np.empty_like(rgb)
    for start in range(0, h, 256):
        end = min(h, start+256)
        top, bottom = max(0, start-4), min(h, end+4)
        band = rgb[top:bottom]
        # Sample the two low-resolution fields using the same pixel centres as
        # a full-image resize, without allocating either field at camera resolution.
        matrix = np.float32([[sx, 0, (sx-1)/2], [0, sy, (top+.5)*sy-.5]])
        local = cv.warpAffine(fields, matrix, (w, bottom-top),
                              flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=cv.BORDER_REPLICATE)
        light = np.maximum(local[:, :, 0], 40).astype(np.float32)
        gray = cv.cvtColor(band, cv.COLOR_RGB2GRAY).astype(np.float32)
        darkness = np.maximum((light-gray)*(255/light), 0)
        # Give coherent faint lines a gentler white point than paper grain.
        horizontal = cv.blur(darkness, (7, 1))
        vertical = cv.blur(darkness, (1, 7))
        support = np.clip((np.maximum(horizontal, vertical)-8)/18, 0, 1)
        knee = 8-4*support
        ink = np.maximum(darkness-knee, 0)
        value = np.clip(255-1.38*ink, 0, 255)
        value *= .74+.26*(value/255)

        # Correct colored strokes for the same lighting as the sheet. Saturated
        # ink already has strong separation, while weak ink benefits from
        # restoring its color against the newly white paper.
        ab = cv.cvtColor(band, cv.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)-128
        chroma = np.linalg.norm(ab-cast, axis=2)
        color = np.clip((chroma-6)/12, 0, 1)
        peak = np.maximum(band.max(axis=2), 1)
        saturation = (peak-band.min(axis=2))/peak.astype(np.float32)
        correction = np.clip((.84-saturation)/.27, 0, 1)
        exposed = band*(255/light[:, :, None])
        corrected = np.clip(1.18*exposed-46, 0, 255)
        mean = cv.cvtColor(corrected, cv.COLOR_RGB2GRAY)[:, :, None]
        corrected = np.clip(mean + 1.22*(corrected-mean), 0, 255)
        colored = band + correction[:, :, None]*(corrected-band)
        result = value[:, :, None] + color[:, :, None]*(colored-value[:, :, None])

        # A gentle photographic curve retains gradations through hair, skin,
        # fabric and highlights. Apply one gain per pixel to preserve hue.
        photo = local[:, :, 1]
        if photo.any():
            x, y, rw, rh = cv.boundingRect(photo)
            roi = np.s_[y:y+rh, x:x+rw]
            smooth = cv.bilateralFilter(gray[roi], 7, 12, 2)
            detail = smooth-cv.GaussianBlur(smooth, (0, 0), 1)
            luminance = (smooth + np.clip(.35*detail, -3, 3))*(255/light[roi])
            tones = np.interp(luminance, (0, 32, 64, 120, 166, 220, 255, 330),
                              (0, 10, 43, 130, 176, 220, 243, 255)).astype(np.float32)
            original_tones = np.clip(band[roi]*(tones/np.maximum(gray[roi], 1))[:, :, None], 0, 255)
            result[roi] += (photo[roi].astype(np.float32)/255)[:, :, None]*(original_tones-result[roi])
        output[start:end] = np.rint(result[start-top:end-top]).clip(0, 255).astype(np.uint8)
    return output


def process(rgb, page, geom):
    if geom.outline and not page.native:
        # Measure illumination on the photographed paper. Adding white around
        # a curved edge beforehand would leave a gray halo in the scan.
        scan = straighten(enhance(rgb), geom, 0, edge_source=rgb)
    else:
        straight = straighten(rgb, geom, 0)
        scan = straight if page.native else enhance(straight)
    return np.ascontiguousarray(np.rot90(scan, -page.rotation))
