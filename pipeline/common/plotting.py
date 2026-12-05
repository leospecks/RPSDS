"""Shared figure style, palette and map helpers (used by steps 4-6).

The palette is the reference instance of the dataviz method (light mode):
one-hue blue ramp for magnitudes, blue-gray-red for signed values, the first
three categorical slots for series.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from shapely.geometry import shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

from pipeline.common.paths import PROCESSED, REPORTS  # noqa: E402

FIG = REPORTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- Palette ----
INK, INK2, GRID, AXIS, SURFACE, NODATA = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#e7e7e7"
SERIES = ["#257de0", "#f47230", "#00b894"]               # categorical slots 1-3
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE_RAMP = ["#fde3d3", "#f9c1a0", "#f69a6c", "#f47230", "#d65a1c", "#a94414", "#7a300d"]
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f6aaaa", "#ec4647", "#a51f20"])

# Map extent in EPSG:3035 (metres): mainland Europe and Turkey; outermost regions are cut off.
EXTENT = (2.45e6, 7.6e6, 1.35e6, 5.45e6)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.dpi": 300, "savefig.bbox": "tight", "svg.fonttype": "none",
})


def save(fig, name: str) -> str:
    """Save a figure as PDF (for the LaTeX slides) and SVG (for the Markdown reports).

    Both are vector formats with a transparent background, so the figures sit on any
    slide or page colour. Returns the SVG path relative to reports/ for embedding.
    """
    stem = Path(name).stem
    for ext in ("pdf", "svg"):
        fig.savefig(FIG / f"{stem}.{ext}", transparent=True)
    plt.close(fig)
    return f"figures/{stem}.svg"


# --------------------------------------------------------------------------
# Maps
# --------------------------------------------------------------------------
def _paths(geom) -> list[MplPath]:
    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    out = []
    for p in polys:
        p = orient(p, 1.0)   # exterior counter-clockwise, holes clockwise -> holes stay empty
        rings = [p.exterior] + list(p.interiors)
        verts, codes = [], []
        for r in rings:
            xy = np.asarray(r.coords)
            verts += xy.tolist()
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(xy) - 2) + [MplPath.CLOSEPOLY]
        out.append(MplPath(verts, codes))
    return out


# Map areas are drawn as an embedded image (rasterized) in the PDF/SVG; text stays vector.
# Drawing tolerance in metres: a Europe-wide map is ~5,000 km wide, so 1.5 km is below one
# pixel at slide size. Keeps the vector maps small without visible loss.
MAP_TOLERANCE = 1500


def load_shapes(mode: str) -> dict[str, list[MplPath]]:
    fc = json.loads((PROCESSED / f"units_{mode}.geojson").read_text(encoding="utf-8"))
    return {f["properties"]["unit"]: _paths(shape(f["geometry"]).simplify(MAP_TOLERANCE, preserve_topology=True))
            for f in fc["features"]}


def choropleth(ax, shapes, values: pd.Series, cmap, norm, title: str) -> None:
    for unit, paths in shapes.items():
        v = values.get(unit, np.nan)
        color = NODATA if pd.isna(v) else cmap(norm(v))
        for p in paths:
            ax.add_patch(PathPatch(p, facecolor=color, edgecolor=SURFACE, linewidth=0.25, rasterized=True))
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left")


def binned_legend(ax, bounds, colors, fmt: str, title: str) -> None:
    labels = [f"{fmt.format(a)} to {fmt.format(b)}" for a, b in zip(bounds[:-1], bounds[1:])]
    handles = [Patch(facecolor=c, edgecolor="none") for c in colors] + [Patch(facecolor=NODATA)]
    ax.legend(handles, labels + ["no data"], title=title, loc="upper right", bbox_to_anchor=(0.0, 1.0),
              fontsize=8, title_fontsize=8, labelcolor=INK2, handlelength=1.2)   # outside, left of map
