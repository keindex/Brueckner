"""Read only the reference data for Wang et al. v1; never imported by the solver."""

import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.image import imread

PAPER = Path("papers/Wang_2021_Full_Dirac_Space")
PDF_SHA256 = "07d884c6959781680ebaff4d350320a567e4b769637cc7f79db4277684b7e8e7"
FIELDS = ("scalar_mev", "timelike_mev", "spatial_mev")
ENERGY = "energy_mev"
TABLE_KEYS = ("density_fm3", ENERGY, "incompressibility_mev", "mass_ratio")
TABLE_I = {
    "A": (0.188, -15.40, 258, 0.55),
    "B": (0.164, -13.36, 206, 0.61),
    "C": (0.144, -12.09, 150, 0.65),
}
# Each axis: first and last frame ticks in pixels, then their physical values.
# Windows exclude legends. Figure 1's empirical rectangle is not a PES band.
CALIBRATION = {
    "fig1": (121, 13, (729, 629), (135, 600, 1.0, 1.8), (20, 593, 5, -20), [(170, 508)]),
    "fig2": (
        131,
        15,
        (614, 787),
        (154, 758, 0, 1),
        (23, 493, 600, -600),
        [(380, 425), (120, 171), (245, 275)],
    ),
    "fig3": (
        136,
        16,
        (700, 629),
        (157, 601, 1.1, 1.6),
        (24, 570, 600, -600),
        [(376, 563), (70, 244), (284, 330)],
    ),
    "fig4": (139, 17, (704, 704), (136, 678, 1.1, 1.6), (24, 566, -9, -17), [(152, 476)]),
}


def _band(rgb: np.ndarray, red: np.ndarray, begin: int, end: int) -> list[int] | None:
    # Desaturated 192-grey interior only. Exclude the one-pixel horizontal rules,
    # edge antialiasing and ambiguous bounds where the thick red line covers grey.
    gray = (np.ptp(rgb, axis=2) < 12) & (abs(rgb[:, :, 0] - 192) < 12)
    y = np.flatnonzero(gray[begin:end].sum(axis=1) >= 2) + begin
    segments = np.split(y, np.where(np.diff(y) > 1)[0] + 1)
    runs = [r for r in segments if len(r) >= 3]
    if not runs:
        return None
    top, bottom = int(runs[0][0]), int(runs[-1][-1])
    bracketed = top < red.min() and bottom > red.max()
    if not bracketed and max(red.min() - bottom, top - red.max()) < 9:
        return None
    if bottom - top > sum(map(len, runs)) + 18:
        return None
    return [bottom, top]


def digitize(name: str, rgb: np.ndarray) -> dict:
    """Return Fig. 1-4 red line centers and visible PES edges with pixel coordinates."""
    block, page, shape, xaxis, yaxis, windows = CALIBRATION[name]
    if rgb.shape != (*shape, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"{name}: unexpected source raster; recalibrate before use")
    x0, x1, left, right = xaxis
    y0, y1, top, bottom = yaxis
    scale = (bottom - top) / (y1 - y0)

    def physical(y):
        return float(top + (y - y0) * scale)

    start, stop = (105, 178) if name == "fig1" else (round(100 * left), round(100 * right))
    labels = FIELDS if len(windows) == 3 else (ENERGY,)
    curves = {key: [] for key in labels}
    for i in range(start, stop + 1):
        x = i / 100
        col = int(round(x0 + (x - left) * (x1 - x0) / (right - left)))
        # Do not read frame pixels as data. At an endpoint use the nearest interior column.
        col = int(np.clip(col, x0 + 3, x1 - 3))
        strip = rgb[:, col - 1 : col + 2].astype(int)
        r, g, b = strip.transpose(2, 0, 1)
        red = (r > 145) & (r - g > 90) & (r - b > 80)
        for key, (begin, end) in zip(labels, windows, strict=True):
            if name == "fig3" and col < 311:
                if key == FIELDS[0]:
                    end = 487
                if key == FIELDS[1]:
                    begin = 124
            ys = np.where(red[begin:end])[0] + begin
            if len(ys) < 2:
                continue
            y = float(np.median(ys))
            half_width = int(np.ptp(ys) + 1) / 2
            item = {
                "x": x,
                "x_pixel": col,
                "y_pixel": y,
                "value_mev": physical(y),
                "vertical_span_px": 2 * half_width,
                "readout_scale_mev": abs(scale) * max(3.0, half_width),
            }
            if name != "fig1" and key != FIELDS[2] and x0 + 15 < col < x1 - 15:
                bounds = _band(strip, ys, begin, end)
                if bounds and (name != "fig2" or bounds[1] < y < bounds[0]):
                    item.update(band_pixels=bounds, band_mev=list(map(physical, bounds)))
            curves[key].append(item)
    return {
        "block": block,
        "pdf_page": page,
        "width": shape[1],
        "height": shape[0],
        "x_axis": xaxis,
        "y_axis": yaxis,
        "x_unit": "p/kF" if name == "fig2" else "fm^-1",
        "mev_per_pixel": abs(scale),
        "x_per_pixel": (right - left) / (x1 - x0),
        "curves": curves,
    }


def references(folder: Path = PAPER) -> dict:
    """Recreate the independent v1 reference record from the cached extraction."""
    idx = next(folder.glob("*_content_list.json"), None)
    if not idx:
        raise FileNotFoundError(f"missing reference index in {folder}")
    blocks = json.loads(idx.read_text(encoding="utf8"))
    pdf = idx.with_name(idx.name.replace("_content_list.json", "_origin.pdf"))
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_SHA256:
        raise ValueError("expected the calibrated v1 PDF; refusing an unverified version")
    plots = {}
    for name, (block, page, *_) in CALIBRATION.items():
        image = folder / blocks[block]["img_path"]
        if blocks[block]["page_idx"] != page - 1:
            raise ValueError(f"{name}: source block/page mismatch")
        plots[name] = {"source": blocks[block]["img_path"], **digitize(name, imread(image))}
    return {
        "paper": "arXiv:2103.12960v1",
        "pdf": pdf.name,
        "sha256": PDF_SHA256,
        "table": {n: dict(zip(TABLE_KEYS, row, strict=True)) for n, row in TABLE_I.items()},
        "table_source": {"pdf_page": 18, "block": 143, "rows": [1, 2, 3]},
        "text_PES": {
            "fig2_widths_mev_approx": [70, 70],
            "fig3_widths_mev_at_1.14": [126, 128],
            "fig4_width_mev_at_1.10": 0.7,
            "K_range_mev": [218, 426],
        },
        "readout": "Median red pixels over three columns. Scale: max(3 px, half vertical span), not a confidence interval. Frame endpoints displaced by up to 3 px. Grey bounds omitted if obscured; approx. 2 px per edge.",
        "figures": plots,
    }
