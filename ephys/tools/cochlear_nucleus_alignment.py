#!/usr/bin/env python3
"""
cochlear_nucleus_alignment.py

Tool for aligning acq4 microscopy images (and, later, video stacks) of mouse
cochlear-nucleus sections against reference atlases, and for localizing cells
within those atlases. Pure Python: pyqtgraph (OpenGL) for 3D display, no
ParaView.

Build stages:

    Step 1  Muniak et al. (2013) CBA-mouse CN atlas: translucent 3D surface in
            four coordinate frames with tonotopic / cochleotopic overlays.
    Step 2  Kim / Chon (2019) Unified Mouse Brain Atlas: translucent brain
            outline + cochlear-nucleus subregions + a checkable region tree.
    Step 3  Superimpose Muniak on Kim (region boundaries).
    Step 4  Read acq4 tiffs / video stacks and register them.
    Step 5+ Find and localize cells.

Layout
------
This file is the GUI shell + file management + entry point. The atlas readers,
mesh builders, rendering helpers, and per-atlas view controllers live in the
``cn_atlas`` subpackage::

    cn_atlas/config.py    config + path resolution
    cn_atlas/muniak.py    Muniak AVS-UCD reader + surface/cache
    cn_atlas/nifti.py     minimal NIfTI-1 reader
    cn_atlas/kim.py       Kim ontology + region mesh builder/cache
    cn_atlas/render.py    shader + colormaps
    cn_atlas/viewers.py   MuniakViewer / KimViewer controllers + ColorBar

Author: Paul Manis (with Claude Code)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtWidgets

from ephys.tools.cn_atlas import config, kim, muniak, render, session_store
from ephys.tools.cn_atlas.kim_viewer import KimViewer
from ephys.tools.cn_atlas.section_view import SectionPlate
from ephys.tools.cn_atlas.util import cprint
from ephys.tools.cn_atlas.viewers import ColorBar, MuniakViewer

ATLASES = ("Muniak CN", "Kim Unified Brain")


class CNAlignmentWindow(QtWidgets.QMainWindow):
    """Window shell: atlas selector + swappable control panels + shared 3D view."""

    def __init__(self, cfg: dict, rebuild: bool = False):
        super().__init__()
        self.cfg = cfg
        self.rebuild = rebuild
        render.register_shaders()

        self.setWindowTitle("Cochlear Nucleus Alignment")
        self._restore_geometry()

        cache_dir = cfg.get("CacheDir", "~/.cache/cn_alignment")
        muniak_root = config.resolve_root(cfg, "MuniakAtlasRoots")
        kim_root = config.resolve_root(cfg, "KimAtlasRoots")

        # shared 3D view + colorbar + 2D section plate
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(pg.mkColor(18, 20, 26))
        self.colorbar = ColorBar()
        self.section_plate = SectionPlate()
        self.section_plate.setVisible(False)

        # per-atlas viewers (built lazily on first activation)
        self.viewers: dict[str, object] = {}
        self.panels = QtWidgets.QStackedWidget()
        if muniak_root is not None:
            self.viewers["Muniak CN"] = MuniakViewer(
                self.view, self.colorbar, cfg, cache_dir, muniak_root, rebuild)
        if kim_root is not None:
            kv = KimViewer(self.view, self.colorbar, cfg, cache_dir, kim_root, rebuild,
                           section_plate=self.section_plate, muniak_root=muniak_root)
            kv.on_section_visibility = self._set_section_visible
            kv.on_save_session = self._save_session
            kv.on_load_session = self._load_session
            self.viewers["Kim Unified Brain"] = kv

        self._build_ui(muniak_root, kim_root)
        self.active: Optional[str] = None
        start = cfg.get("DefaultAtlas", "Muniak CN")
        start = start if start in self.viewers else next(iter(self.viewers), None)
        if start is not None:
            self.atlas_combo.setCurrentText(start)
            self._switch_atlas(start)

    # Claude added 2026-10-28: remember the window size/position between runs.
    def _restore_geometry(self):
        self.resize(1280, 860)
        geo = self.cfg.get("WindowGeometry")
        try:
            x, y, w, h = [int(v) for v in geo]
        except (TypeError, ValueError):
            return
        screen = QtWidgets.QApplication.screenAt(QtCore.QPoint(x + 20, y + 20))
        if screen is None:      # saved on a monitor that is no longer attached
            self.resize(max(w, 400), max(h, 300))
            return
        avail = screen.availableGeometry()
        w, h = min(max(w, 400), avail.width()), min(max(h, 300), avail.height())
        self.setGeometry(QtCore.QRect(x, y, w, h))

    # -- alignment session (atlas sectioning + mosaic importer) -------------
    def _session_day_dir(self, verb: str):
        """Day directory for the session file: the mosaic importer's, else ask."""
        win = self._mosaic_win
        if win is not None and win.day_dir is not None:
            return win.day_dir
        start = ""
        try:
            from ephys.tools.cn_atlas.mosaic.history import History
            recent = History.load().recent_days
            start = recent[0] if recent else ""
        except Exception:  # noqa: BLE001
            pass
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, f"Select the day directory to {verb} the alignment session", start)
        return Path(chosen) if chosen else None

    def _save_session(self):
        kv = self.viewers.get("Kim Unified Brain")
        if kv is None:
            return
        day = self._session_day_dir("save")
        if day is None:
            return
        mosaics = self._mosaic_win.session_state() if self._mosaic_win is not None else None
        try:
            path = session_store.save_session(day, kv.section_state(), mosaics)
        except OSError as exc:
            kv.status.setText(f"Could not save session: {exc}")
            return
        kv.status.setText(f"Saved alignment session -> {path}")

    def _load_session(self):
        kv = self.viewers.get("Kim Unified Brain")
        if kv is None:
            return
        day = self._session_day_dir("load")
        if day is None:
            return
        doc = session_store.load_session(day)
        if doc is None:
            kv.status.setText(
                f"No readable {session_store.SESSION_NAME} in {day}")
            return
        kv.restore_section_state(doc.get("sectioning"))
        note = ""
        if doc.get("mosaics"):
            self._open_mosaic_importer()
            note = "; mosaics: " + self._mosaic_win.restore_session_state(
                doc["mosaics"], day)
        kv.status.setText(f"Loaded alignment session ({doc.get('saved', '?')}){note}")

    def _build_ui(self, muniak_root, kim_root):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        hbox = QtWidgets.QHBoxLayout(central)

        left = QtWidgets.QWidget()
        left.setFixedWidth(300)
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(QtWidgets.QLabel("<b>Atlas</b>"))
        self.atlas_combo = QtWidgets.QComboBox()
        self.atlas_combo.addItems([a for a in ATLASES if a in self.viewers])
        self.atlas_combo.currentTextChanged.connect(self._switch_atlas)
        lv.addWidget(self.atlas_combo)

        for name in ATLASES:
            if name in self.viewers:
                self.panels.addWidget(self.viewers[name].panel)
        lv.addWidget(self.panels, stretch=1)

        # Claude added 2026-10-22: launch the acq4 mosaic importer (separate
        # window). Lazy import so the main tool starts without it.
        self.mosaic_btn = QtWidgets.QPushButton("Mosaic importer…")
        self.mosaic_btn.clicked.connect(self._open_mosaic_importer)
        lv.addWidget(self.mosaic_btn)
        self._mosaic_win = None

        # Claude added 2026-10-28: hot-reload edited cn_atlas modules (same
        # pattern as the rest of ephys) so code changes can be tried without a restart.
        self.reload_btn = QtWidgets.QPushButton("Reload code")
        self.reload_btn.setToolTip(
            "Reload changed cn_atlas modules in place (existing windows keep their "
            "state; new methods/fixes take effect, but widgets are not rebuilt).")
        self.reload_btn.clicked.connect(self._reload_code)
        lv.addWidget(self.reload_btn)

        if not self.viewers:
            lv.addWidget(QtWidgets.QLabel(
                "<span style='color:#f66'>No atlas found. Mount the drive or "
                "edit the atlas roots in the config.</span>"))

        self.right_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.right_split.addWidget(self.view)
        self.right_split.addWidget(self.section_plate)
        self.right_split.setStretchFactor(0, 3)
        self.right_split.setStretchFactor(1, 2)

        # right-side per-atlas controls (e.g. Muniak placement/fine-tune for Kim)
        self.right_stack = QtWidgets.QStackedWidget()
        self._empty_right = QtWidgets.QWidget()
        self.right_stack.addWidget(self._empty_right)
        self._right_pages = {}
        for name in ATLASES:
            if name in self.viewers:
                rp = getattr(self.viewers[name], "right_panel", None)
                if rp is not None:
                    self.right_stack.addWidget(rp)
                    self._right_pages[name] = rp

        hbox.addWidget(left)
        hbox.addWidget(self.colorbar)
        hbox.addWidget(self.right_split, stretch=1)
        hbox.addWidget(self.right_stack)

        self._missing = []
        if muniak_root is None:
            self._missing.append("Muniak")
        if kim_root is None:
            self._missing.append("Kim")

    def _reload_code(self):
        """Reload edited modules under ephys/tools/cn_atlas via pyqtgraph's reload."""
        from pyqtgraph import reload as pgreload
        prefix = str(Path(config.__file__).parent)
        try:
            result = pgreload.reloadAll(prefix=prefix, debug=False)
        except Exception as exc:  # noqa: BLE001 - report, keep running
            msg = f"Reload failed: {exc}"
            cprint("r", msg)
        else:
            done = sorted(m for m, (ok, _) in result.items() if ok)
            msg = ("Reloaded: " + ", ".join(m.rsplit(".", 1)[-1] for m in done)
                   if done else "No changed modules to reload.")
            cprint("c", f"cn_alignment: {msg}")
        kv = self.viewers.get("Kim Unified Brain")
        if kv is not None:
            kv.status.setText(msg)
        else:
            self.statusBar().showMessage(msg, 8000)

    def _open_mosaic_importer(self):
        # Claude added 2026-10-22: open (or re-show) the mosaic importer window.
        from ephys.tools.cn_atlas.mosaic.browser import MosaicBrowserWindow
        if self._mosaic_win is None:
            # self._mosaic_win = MosaicBrowserWindow(parent=self)
            # Claude added 2026-11-13: pass the experiment-config paths so aligned.mosaic files are listed
            self._mosaic_win = MosaicBrowserWindow(
                parent=self, rawdatapath=self.cfg.get("_rawdatapath"),
                atlasoutputpath=self.cfg.get("_atlasoutputpath"))
        self._mosaic_win.show()
        self._mosaic_win.raise_()
        self._mosaic_win.activateWindow()

    def _set_section_visible(self, on: bool):
        self.section_plate.setVisible(on)

    def _switch_atlas(self, name: str):
        if name not in self.viewers or name == self.active:
            return
        if self.active is not None:
            self.viewers[self.active].deactivate()
        self.active = name
        self.panels.setCurrentWidget(self.viewers[name].panel)
        rp = self._right_pages.get(name)
        if rp is not None:
            self.right_stack.setCurrentWidget(rp)
            self.right_stack.setVisible(True)
        else:
            self.right_stack.setCurrentWidget(self._empty_right)
            self.right_stack.setVisible(False)
        self.viewers[name].activate()

    def closeEvent(self, event):  # noqa: N802 - Qt signature
        prefs = {
            "DefaultAtlas": self.active or self.cfg.get("DefaultAtlas", "Muniak CN"),
            "CacheDir": self.cfg.get("CacheDir", "~/.cache/cn_alignment"),
        }
        g = self.geometry()
        prefs["WindowGeometry"] = [g.x(), g.y(), g.width(), g.height()]
        for v in self.viewers.values():
            v.remember(prefs)
        config.save_user_config(prefs)
        super().closeEvent(event)


def _build_all(cfg: dict, rebuild: bool) -> int:
    """Parse + cache every atlas product without opening a GUI."""
    cache_dir = cfg["CacheDir"]
    status = 0
    mroot = config.resolve_root(cfg, "MuniakAtlasRoots")
    if mroot is not None:
        for frame in muniak.FRAMES:
            muniak.load_frame(frame, mroot, cache_dir, rebuild=rebuild)
    else:
        cprint("y", "cn_alignment: no Muniak atlas root found; skipping")
        status = 2
    kroot = config.resolve_root(cfg, "KimAtlasRoots")
    if kroot is not None:
        atlas = kim.KimAtlas(kroot, cfg, cache_dir)
        atlas.present_labels()
        atlas.brain_outline(rebuild=rebuild)
        for g in kim.CN_GROUPS:
            atlas.group_mesh(g, rebuild=rebuild)
    else:
        cprint("y", "cn_alignment: no Kim atlas root found; skipping")
        status = 2
    return status


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Cochlear nucleus atlas alignment")
    parser.add_argument("--config", default=None, help="extra config file to merge")
    parser.add_argument("--atlas", default=None, choices=list(ATLASES))
    parser.add_argument("--frame", default=None, choices=list(muniak.FRAMES.keys()))
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="re-parse source data, ignoring the cache")
    parser.add_argument("--build-only", action="store_true",
                        help="parse + cache all atlas products and exit (no GUI)")
    parser.add_argument("--experiment", default=None,
                        help="project experiment configuration file (for aligned.mosaic paths)")
    parser.add_argument("--dataset", default=None, help="dataset name in --experiment")
    args = parser.parse_args(argv)

    cfg = config.get_configuration(args.config)
    # Claude added 2026-11-13: raw-data root and atlas output folder from the experiment configuration
    cfg["_rawdatapath"], cfg["_atlasoutputpath"] = config.experiment_mosaic_paths(
        args.experiment, args.dataset)
    if args.atlas:
        cfg["DefaultAtlas"] = args.atlas
    if args.frame:
        cfg["DefaultFrame"] = args.frame

    if args.build_only:
        return _build_all(cfg, args.rebuild_cache)

    app = pg.mkQApp("Cochlear Nucleus Alignment")
    win = CNAlignmentWindow(cfg, rebuild=args.rebuild_cache)
    win.show()
    app.exec()
    return 0


if __name__ == "__main__":
    sys.exit(main())
