"""Prepare geometry and neural illumination once, then reuse them for export."""
from dataclasses import replace

from .geometry import analyze as analyze_geometry, straighten, source_paper_mask
from .local_models import ModelUnavailable
from .restoration import estimate_lighting


def analyze(rgb, page):
    geom = analyze_geometry(rgb, page)
    if page.native or geom.preserve_tones:
        return geom
    try:
        # An observed paper outline is measured in camera space. Keep the light
        # field there too: synthetic white tabletop/padding biases paper estimates
        # even when a later mask excludes those pixels from the final fit.
        if geom.outline:
            lighting = estimate_lighting(rgb, source_paper_mask(rgb, geom))
        else:
            lighting = estimate_lighting(straighten(rgb, geom, 0))
    except (ModelUnavailable, ValueError):
        notice = "扫描增强模型不可用，已使用基础增强，请核对明暗。"
        if geom.model_notice:
            notice = geom.model_notice + " " + notice
        return replace(geom, review=True, model_notice=notice)
    return replace(geom, lighting=lighting)
