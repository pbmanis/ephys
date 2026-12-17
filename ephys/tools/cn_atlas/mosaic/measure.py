# Claude added 2026-12-07: measurement aids for the 2D mosaic view.
"""Measurement tools for a pyqtgraph ViewBox showing a mosaic in world metres.

Uses pyqtgraph's own items where they exist (as acq4's Camera module does):

    scale bar   ``pg.ScaleBar``, re-made at a 1-2-5 x 10^n length when zooming.
    ruler       ``RulerROI`` (draws its own length + angle); removable from its
                right-click menu. dx, dy of the last-moved ruler go to the readout.
    cursor      x, y of the mouse (world, um) in a LabelItem under the view
                (no built-in item; same approach as acq4 CameraWindow.updateMouse).

y is the acq4 stage/world y (up is +), not the screen direction.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.ROI import RulerROI


def _nice_length(span: float) -> float:
    """Largest 1-2-5 x 10^n length (metres) that is <= span / 5."""
    target = span / 5.0
    if target <= 0:
        return 1e-6
    p = 10.0 ** np.floor(np.log10(target))
    for m in (5.0, 2.0, 1.0):
        if m * p <= target:
            return m * p
    return p


def _um(v: float) -> str:
    return f"{v * 1e6:,.1f}"


class MeasureTools:
    """Scale bar, cursor readout and rulers for ``vb``; text goes to ``readout``."""

    def __init__(self, vb: pg.ViewBox, readout: pg.LabelItem):
        self.vb = vb
        self.readout = readout
        self._bar = None
        self._bar_size = None
        self.rulers: list = []
        self._cursor_msg = ""
        self._ruler_msg = ""
        vb.sigRangeChanged.connect(self._update_scale_bar)
        self._mouse_proxy = pg.SignalProxy(vb.scene().sigMouseMoved, rateLimit=30,
                                           slot=self._on_mouse)
        self._update_scale_bar()

    # -- scale bar ------------------------------------------------------------
    def _update_scale_bar(self, *args):
        (x0, x1), _ = self.vb.viewRange()
        size = _nice_length(abs(x1 - x0))
        if size == self._bar_size:
            return
        if self._bar is not None and self._bar.scene() is not None:
            self._bar.scene().removeItem(self._bar)
        self._bar = pg.ScaleBar(size=size, suffix="m", brush=pg.mkBrush(255, 255, 0),
                                offset=(-20, -20))
        self._bar.setParentItem(self.vb)
        self._bar_size = size

    # -- cursor readout -------------------------------------------------------
    def _on_mouse(self, evt):
        pos = evt[0]
        if not self.vb.sceneBoundingRect().contains(pos):
            return
        p = self.vb.mapSceneToView(pos)
        self._cursor_msg = f"cursor x {_um(p.x())}, y {_um(p.y())} µm"
        self._show()

    def _show(self):
        self.readout.setText("     ".join(m for m in (self._cursor_msg, self._ruler_msg) if m))

    # -- rulers ---------------------------------------------------------------
    def add_ruler(self):
        """Add a ruler across the middle of the current view (as acq4 does)."""
        (x0, x1), (y0, y1) = self.vb.viewRange()
        cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 8
        roi = RulerROI([(cx - half, cy), (cx + half, cy)], removable=True)
        roi.setPen(pg.mkPen(pg.intColor(len(self.rulers)), width=2))
        roi.setZValue(1000)
        self.vb.addItem(roi)
        roi.sigRegionChanged.connect(self._update_ruler)
        roi.sigRemoveRequested.connect(self._remove_ruler)
        self.rulers.append(roi)
        self._update_ruler(roi)

    def _remove_ruler(self, roi):
        self.vb.removeItem(roi)
        if roi in self.rulers:
            self.rulers.remove(roi)
        self._ruler_msg = ""
        self._show()

    def _update_ruler(self, roi):
        a, b = [roi.mapToParent(h.pos()) for h in roi.getHandles()]
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = self.rulers.index(roi) + 1 if roi in self.rulers else len(self.rulers)
        self._ruler_msg = (f"ruler {n}: dx {_um(dx)}, dy {_um(dy)}, "
                           f"length {_um(float(np.hypot(dx, dy)))} µm")
        self._show()
