from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    import numpy as np
    from .table_geometry import TableMesh

PAPERS = {"A4": (210, 297), "A3": (297, 420), "A5": (148, 210), "Letter": (215.9, 279.4)}
Quad = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Settings:
    paper: str = "A4"
    direction: str = "自动"
    margin: float = 0
    dpi: int = 300
    quality: int = 94
    custom: tuple[float, float] = (210, 297)


@dataclass(frozen=True)
class Source:
    path: Path
    index: int
    kind: str
    size: tuple[int, int]
    mm: tuple[float, float]
    taken: float
    stamp: tuple[int, int]

    original: Path | None = None
    original_stamp: tuple[int, int] | None = None

    @property
    def name(self):
        return (self.original or self.path).name

    @property
    def title(self):
        return self.name if self.kind == "image" and not self.index else f"{self.name} · {self.index + 1}"


@dataclass(frozen=True)
class Page:
    source: Source
    order: int
    uid: str = field(default_factory=lambda: uuid4().hex)
    settings: Settings = field(default_factory=Settings)
    rotation: int = 0
    corners: Quad | None = None

    @property
    def native(self):
        return self.source.kind == "native" and self.corners is None

    def scan_key(self):
        return (self.uid, self.source.stamp, self.rotation, self.corners)


@dataclass(frozen=True)
class Geometry:
    corners: Quad | None
    confidence: float
    review: bool
    angle: float = 0
    turns: int = 0
    outline: tuple[tuple[float, float], ...] | None = None
    grid: Quad | None = None
    mesh: TableMesh | None = None
    surface: np.ndarray | None = field(default=None, compare=False, repr=False)
    mesh_turns: int = 0
    model_notice: str = ""
    preserve_tones: bool = False
    lighting: np.ndarray | None = field(default=None, compare=False, repr=False)


def page_mm(page, aspect):
    s = page.settings
    if s.paper == "原始尺寸":
        w, h = page.source.mm
    else:
        w, h = PAPERS.get(s.paper, s.custom)
    landscape = aspect > 1 if s.direction == "自动" else s.direction == "横向"
    return (max(w, h), min(w, h)) if landscape else (min(w, h), max(w, h))


def placement(page, aspect):
    w, h = page_mm(page, aspect)
    m = min(page.settings.margin, min(w, h) * .45)
    iw = min(w - 2*m, (h - 2*m)*aspect)
    ih = iw / aspect
    return (w, h), ((w-iw)/2, (h-ih)/2, iw, ih)

