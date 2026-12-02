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


def colored_panels(ratios):
    """Keep enclosed printed color panels out of the illuminant samples."""
    h, w = ratios.shape[:2]
    edges = np.zeros((h, w), np.uint8)
    for channel in (0, 2):
        relative = np.uint8(np.clip(128 * ratios[:, :, channel], 0, 255))
        edges |= cv.Canny(cv.medianBlur(relative, 5), 10, 22)
    edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # A broad printed header can have a rounded corner or a small break where
    # its edge meets the photographed page. Close that break at document scale,
    # but only admit large panels from this second pass, never merged letters.
    gap = max(3, round(min(h, w)*.024) | 1)
    broad_edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    contours = [(c, .0012) for c in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]]
    contours.extend((c, .012) for c in cv.findContours(broad_edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0])
    mask = np.zeros_like(edges)
    for contour, minimum_area in contours:
        area = cv.contourArea(contour)
        if not minimum_area*h*w < area < .45*h*w:
            continue
        frame = cv.approxPolyDP(contour, .025*cv.arcLength(contour, True), True)
        if len(frame) == 4 and cv.isContourConvex(frame):
            _, (width, height), _ = cv.minAreaRect(contour)
            if area > .80*width*height and min(width, height) > 8:
                x, y, rw, rh = cv.boundingRect(frame)
                left, top = max(0, x-6), max(0, y-6)
                region = ratios[top:y+rh+6, left:x+rw+6]
                shape = np.zeros(region.shape[:2], np.uint8)
                cv.fillConvexPoly(shape, frame - (left, top), 1)
                ring = (cv.dilate(shape, np.ones((9, 9), np.uint8)) != 0) & (shape == 0)
                if ring.any():
                    border = np.median(region[ring], axis=0)
                    difference = np.linalg.norm(region[shape != 0] - border, axis=1)
                    if np.median(difference) > .065:
                        cv.drawContours(mask, [frame], 0, 255, cv.FILLED)
    return cv.dilate(mask, np.ones((5, 5), np.uint8)) != 0


def paper_color(sample, gray, paper, outline, paper_mask=None):
    """Estimate local illuminant chromaticity from exposed, near-neutral paper."""
    h, w = gray.shape
    ratios = sample.astype(np.float32) / np.maximum(gray, 1)[:, :, None]
    usable = ((gray > 32) & (gray >= paper.astype(np.float32) * .92 - 2)
              & (ratios.min(axis=2) > .67) & (ratios.max(axis=2) < 1.42))
    panels = colored_panels(ratios)
    usable &= ~panels
    if paper_mask is not None:
        usable &= cv.erode(paper_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
    if outline is not None:
        interior = np.zeros((h, w), np.uint8)
        cv.fillPoly(interior, [np.int32(np.rint(np.asarray(outline) * [w-1, h-1]))], 1)
        usable &= cv.erode(interior, np.ones((7, 7), np.uint8)) != 0
    step = max(14, round(min(h, w) * .061))
    ny, nx = max(1, round(h / step)), max(1, round(w / step))
    ys, xs = np.rint(np.linspace(0, h, ny+1)).astype(int), np.rint(np.linspace(0, w, nx+1)).astype(int)
    grid = np.full((ny, nx, 2), 128, np.uint8)
    missing = np.ones((ny, nx), np.uint8)
    for y in range(ny):
        for x in range(nx):
            region = np.s_[ys[y]:ys[y+1], xs[x]:xs[x+1]]
            mask = usable[region]
            if np.count_nonzero(mask) >= max(6, .17*mask.size):
                estimate = np.median(ratios[region][mask], axis=0)
                grid[y, x] = np.rint(128 * estimate[[0, 2]])
                missing[y, x] = 0
    if missing.any() and not missing.all():
        for channel in range(2):
            grid[:, :, channel] = cv.inpaint(grid[:, :, channel], missing, 2, cv.INPAINT_NS)
    # Joint upsampling chooses paper samples on the same side of a colored
    # shadow edge. At ink or inside a photograph use the interpolated field.
    fallback = cv.resize(grid, (w, h), interpolation=cv.INTER_LINEAR)
    guide = np.uint8(np.rint(np.clip(ratios[:, :, [0, 2]] * 128, 0, 255)))
    guide = cv.medianBlur(guide, 5).astype(np.float32)
    gx = (np.arange(w, dtype=np.float32) + .5) * nx / w - .5
    gy = (np.arange(h, dtype=np.float32) + .5) * ny / h - .5
    ix, iy = np.rint(gx).astype(int), np.rint(gy).astype(int)
    weight_sum = np.zeros((h, w), np.float32)
    estimate = np.zeros((h, w, 2), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx, cy = (ix + dx).clip(0, nx-1), (iy + dy).clip(0, ny-1)
            candidate = grid[cy[:, None], cx].astype(np.float32)
            distance = (gx - cx)**2 + (gy - cy)[:, None]**2
            difference = np.sum((candidate - guide)**2, axis=2)
            weight = np.exp(-distance - difference / 45).astype(np.float32)
            estimate += candidate * weight[:, :, None]
            weight_sum += weight
    use = (weight_sum > .025) & usable
    fallback[use] = np.uint8(np.rint(estimate[use] / weight_sum[use, None]))
    return fallback, panels


def balance(rgb, colors):
    red, blue = colors[:, :, 0] / np.float32(128), colors[:, :, 1] / np.float32(128)
    green = (1 - .299*red - .114*blue) / .587
    gain = np.stack((red, green, blue), axis=2)
    return np.uint8(np.rint(np.clip(rgb / np.maximum(gain, .6), 0, 255)))


def paper_fields(rgb, outline=None, paper_mask=None):
    """Estimate paper brightness and continuous-tone regions at document scale."""
    sample = small(rgb, 900)
    gray = cv.cvtColor(sample, cv.COLOR_RGB2GRAY)
    if paper_mask is not None:
        paper_mask = cv.resize(paper_mask.astype(np.uint8), gray.shape[::-1], interpolation=cv.INTER_NEAREST) != 0
        outside = np.uint8(~paper_mask) * 255
        if outside.any() and paper_mask.any():
            # Estimate lighting before synthetic white padding can influence a
            # closing/blur at curved paper edges. Pixels in the result stay intact.
            gray = cv.inpaint(gray, outside, 3, cv.INPAINT_TELEA)
    # Close over letters and rules but retain gradual changes in the underlying sheet.
    radius = max(4, round(min(gray.shape)*.018))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    paper = cv.GaussianBlur(cv.morphologyEx(cv.medianBlur(gray, 3), cv.MORPH_CLOSE, kernel), (0, 0), max(1.5, radius*.43))
    # Closing over ink gives an upper envelope. Estimate how far that envelope
    # sits above ordinary paper grain using only nearby paper-like pixels.
    delta = paper.astype(np.float32) - gray
    quiet = (np.abs(delta) <= .082 * paper + 2).astype(np.float32)
    size = (2 * radius + 1, 2 * radius + 1)
    density = cv.blur(quiet, size)
    bias = cv.blur(quiet * delta, size) / np.maximum(density, .25)
    paper = np.uint8(np.rint(paper - np.clip(bias - 1.5, 0, .065 * paper)))
    colors, panels = paper_color(sample, gray, paper, outline, paper_mask)
    neutralized = balance(sample, colors)
    ab = cv.cvtColor(neutralized, cv.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32) - 128
    chroma = np.linalg.norm(ab, axis=2)
    edge_illumination(gray, paper, chroma)

    # Look for filled photographic rectangles against the surrounding sheet.
    # A fine-scale estimate made inside a face or jacket would treat its light
    # areas as paper and remove its continuous range of tones.
    side = max(9, 2*round(min(gray.shape)*.16)+1)
    broad = cv.morphologyEx(gray, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (side, side)))
    filled = (gray < broad.astype(np.float32)*.84) | (chroma > 20) | panels
    density = cv.blur(np.uint8(filled)*255, (9, 9))
    regions = cv.morphologyEx(np.uint8(density > 166)*255, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    photo = np.zeros_like(gray)
    photo_candidates = list(cv.findContours(regions, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0])
    # An identified printed panel also needs the surrounding paper's brightness.
    # Otherwise its own blue/orange plateau becomes the white point and clips
    # the lighter channels even after it is excluded from white-balance fitting.
    # Keep it separate from dark tabletop regions connected at the sheet edge.
    photo_candidates.extend(cv.findContours(np.uint8(panels)*255, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0])
    for contour in photo_candidates:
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
    return np.dstack((paper, photo, colors))


def enhance(rgb, outline=None, paper_mask=None):
    fields = paper_fields(rgb, outline, paper_mask)
    h, w = rgb.shape[:2]
    sy, sx = fields.shape[0]/h, fields.shape[1]/w
    output = np.empty_like(rgb)
    for start in range(0, h, 256):
        end = min(h, start+256)
        top, bottom = max(0, start-4), min(h, end+4)
        band = rgb[top:bottom]
        # Sample the low-resolution fields using the same pixel centres as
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
        balanced = balance(band, local[:, :, 2:])
        ab = cv.cvtColor(balanced, cv.COLOR_RGB2LAB)[:, :, 1:].astype(np.float32)-128
        chroma = np.linalg.norm(ab, axis=2)
        color = np.clip((chroma-6)/12, 0, 1)
        # Faint dyes have low chroma but a consistent hue across the stroke.
        # Use that local agreement to avoid mixing their centers into the gray
        # ink curve. Random chroma noise has little signed support; the original
        # per-pixel RGB is still used, so no neighboring color is painted in.
        nearby = cv.blur(ab, (5, 5))
        coherent = np.linalg.norm(nearby, axis=2)
        agreement = np.sum(ab*nearby, axis=2)/np.maximum(chroma*coherent, 1)
        color = np.maximum(color, np.clip((coherent-3)/5, 0, 1)*np.clip((agreement-.75)/.25, 0, 1))
        peak = np.maximum(balanced.max(axis=2), 1)
        saturation = (peak-balanced.min(axis=2))/peak.astype(np.float32)
        correction = np.clip((.84-saturation)/.27, 0, 1)
        exposed = balanced*(255/light[:, :, None])
        corrected = np.clip(1.18*exposed-46, 0, 255)
        mean = cv.cvtColor(corrected, cv.COLOR_RGB2GRAY)[:, :, None]
        corrected = np.clip(mean + 1.22*(corrected-mean), 0, 255)
        colored = balanced + correction[:, :, None]*(corrected-balanced)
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
            original_tones = np.clip(balanced[roi]*(tones/np.maximum(gray[roi], 1))[:, :, None], 0, 255)
            result[roi] += (photo[roi].astype(np.float32)/255)[:, :, None]*(original_tones-result[roi])
        output[start:end] = np.rint(result[start-top:end-top]).clip(0, 255).astype(np.uint8)
    return output


def process(rgb, page, geom):
    if geom.outline and not page.native:
        # Outline pages keep both the illumination field and paper measurements
        # in camera coordinates. Whiten the photographed sheet before adding
        # white tabletop or geometric padding, and locate its edge on the source.
        corrected = rgb
        if geom.lighting is not None and not geom.preserve_tones:
            from .restoration import apply_lighting
            corrected = apply_lighting(rgb, geom.lighting)
        scan = straighten(enhance(corrected, geom.outline), geom, 0, edge_source=rgb)
    elif geom.lighting is not None and not page.native and not geom.preserve_tones:
        from .restoration import apply_lighting
        scan = enhance(apply_lighting(straighten(rgb, geom, 0), geom.lighting))
    else:
        straight = straighten(rgb, geom, 0)
        scan = straight if page.native or geom.preserve_tones else enhance(straight)
    return np.ascontiguousarray(np.rot90(scan, -page.rotation))
