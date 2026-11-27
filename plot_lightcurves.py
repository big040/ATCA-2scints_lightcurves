#!/usr/bin/env python3
"""Parse ATCA ASCII light-curve files (.cal_I2) and plot flux density vs. time."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


DATA_DIR = Path(__file__).resolve().parent
EPOCH_RE = re.compile(r"(\d{4}[A-Z]{3}\d{2})")
HDR_SRC_FREQ_RE = re.compile(r"^\d{4}[A-Z]{3}\d{2}_(.+?)_c\.(\d{4})$")
FILE_LINE_RE = re.compile(r"File #\s*\d+\s*=\s*(.+?)_c\.(\d{4})\.cal")

FREQ_STYLES = {
    "5500": {"label": "5500 MHz", "color": "#0072B2", "marker": "o"},
    "9000": {"label": "9000 MHz", "color": "#D55E00", "marker": "s"},
}


@dataclass
class LightCurve:
    epoch_str: str
    epoch_date: datetime
    source: str
    freq_mhz: str
    ut_sec: np.ndarray
    flux_jy: np.ndarray
    err_jy: np.ndarray

    @property
    def datetimes(self) -> list[datetime]:
        return [self.epoch_date + timedelta(seconds=float(s)) for s in self.ut_sec]

    @property
    def ut_hours(self) -> np.ndarray:
        return self.ut_sec / 3600.0


def parse_cal_i2(path: Path) -> LightCurve:
    """Parse a single .cal_I2 ASCII file into a LightCurve."""
    lines = path.read_text().splitlines()
    line1 = lines[0].strip()

    epoch_match = EPOCH_RE.search(line1)
    if not epoch_match:
        raise ValueError(f"Could not extract epoch date from line 1 of {path.name}: {line1!r}")
    epoch_str = epoch_match.group(1)
    epoch_date = datetime.strptime(epoch_str, "%Y%b%d")

    hdr_match = HDR_SRC_FREQ_RE.match(line1)
    if hdr_match:
        source, freq_mhz = hdr_match.group(1), hdr_match.group(2)
    else:
        # Fallback for files whose first line is a directory path (e.g. 2023OCT31).
        file_match = FILE_LINE_RE.search(lines[6].strip())
        if not file_match:
            raise ValueError(f"Could not extract source/frequency from {path.name}")
        source, freq_mhz = file_match.group(1), file_match.group(2)

    rows = [list(map(float, ln.split())) for ln in lines[11:] if ln.strip()]
    arr = np.asarray(rows, dtype=float)
    order = np.argsort(arr[:, 0])
    arr = arr[order]

    return LightCurve(
        epoch_str=epoch_str,
        epoch_date=epoch_date,
        source=source.upper(),
        freq_mhz=freq_mhz,
        ut_sec=arr[:, 0],
        flux_jy=arr[:, 1],
        err_jy=arr[:, 3],
    )


def load_dataset(directory: Path) -> dict[str, dict[str, dict[str, LightCurve]]]:
    """Load all .cal_I2 files grouped as data[source][epoch_str][freq_mhz]."""
    grouped: dict[str, dict[str, dict[str, LightCurve]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for path in sorted(directory.glob("*.cal_I2")):
        lc = parse_cal_i2(path)
        grouped[lc.source][lc.epoch_str][lc.freq_mhz] = lc
    return grouped


def sorted_epochs(epoch_dict: dict[str, dict[str, LightCurve]]) -> list[str]:
    return sorted(epoch_dict.keys(), key=lambda e: datetime.strptime(e, "%Y%b%d"))


def format_epoch_label(epoch_str: str) -> str:
    return datetime.strptime(epoch_str, "%Y%b%d").strftime("%Y-%m-%d")


def compute_ylim(epoch_dict: dict[str, dict[str, LightCurve]]) -> tuple[float, float]:
    lows, highs = [], []
    for freqs in epoch_dict.values():
        for lc in freqs.values():
            lows.append(float(np.min(lc.flux_jy - lc.err_jy)))
            highs.append(float(np.max(lc.flux_jy + lc.err_jy)))
    ymin, ymax = min(lows), max(highs)
    pad = 0.10 * (ymax - ymin)
    return max(0.0, ymin - pad), ymax + pad


def plot_epoch_panel(
    ax: plt.Axes,
    freqs: dict[str, LightCurve],
    show_legend: bool = False,
) -> None:
    """Plot 5500 & 9000 MHz light curves vs UT hours for a single epoch."""
    t_min_hr, t_max_hr = np.inf, -np.inf
    for freq_mhz in ("5500", "9000"):
        if freq_mhz not in freqs:
            continue
        lc = freqs[freq_mhz]
        st = FREQ_STYLES[freq_mhz]
        ut_h = lc.ut_hours
        t_min_hr = min(t_min_hr, float(np.min(ut_h)))
        t_max_hr = max(t_max_hr, float(np.max(ut_h)))
        ax.errorbar(
            ut_h,
            lc.flux_jy,
            yerr=lc.err_jy,
            fmt=st["marker"] + "-",
            color=st["color"],
            label=st["label"],
            markersize=4.2,
            linewidth=1.1,
            elinewidth=1.0,
            capsize=2.5,
            alpha=0.92,
        )

    span = t_max_hr - t_min_hr
    pad = max(0.25, 0.12 * span)
    ax.set_xlim(t_min_hr - pad, t_max_hr + pad)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.tick_params(labelsize=8.5)
    if show_legend:
        ax.legend(fontsize=8.5, frameon=True, loc="best")


def make_overview_figure(grouped: dict[str, dict[str, dict[str, LightCurve]]], out_path: Path) -> None:
    """Create a 2-source x 7-epoch comparison grid."""
    sources = sorted(grouped.keys())
    epochs = sorted_epochs(grouped[sources[0]])

    fig, axes = plt.subplots(
        nrows=len(sources),
        ncols=len(epochs),
        figsize=(16.5, 6.8),
        sharey="row",
        constrained_layout=True,
    )

    for r, src in enumerate(sources):
        ylim = compute_ylim(grouped[src])
        for c, ep in enumerate(epochs):
            ax = axes[r, c]
            plot_epoch_panel(ax, grouped[src][ep], show_legend=(r == 0 and c == 0))
            ax.set_ylim(ylim)
            if r == 0:
                ax.set_title(format_epoch_label(ep), fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{src}\nFlux Density (Jy)", fontsize=10, fontweight="bold")
            if r == len(sources) - 1:
                ax.set_xlabel("UT (h)", fontsize=9)

    fig.suptitle(
        "ATCA Radio Light Curves by Source, Epoch, and Frequency",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_source_figure(
    source: str,
    epoch_dict: dict[str, dict[str, LightCurve]],
    out_path: Path,
) -> None:
    """Create a detailed per-source figure: full UTC timeline + zoomed epoch panels."""
    epochs = sorted_epochs(epoch_dict)
    n_ep = len(epochs)
    ylim = compute_ylim(epoch_dict)

    fig = plt.figure(figsize=(15.5, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, n_ep, height_ratios=[1.15, 1.0])

    # Top row: full multi-epoch timeline
    ax_top = fig.add_subplot(gs[0, :])
    seen_labels = set()
    for ep in epochs:
        for freq_mhz in ("5500", "9000"):
            if freq_mhz not in epoch_dict[ep]:
                continue
            lc = epoch_dict[ep][freq_mhz]
            st = FREQ_STYLES[freq_mhz]
            lbl = st["label"] if freq_mhz not in seen_labels else None
            seen_labels.add(freq_mhz)
            ax_top.errorbar(
                lc.datetimes,
                lc.flux_jy,
                yerr=lc.err_jy,
                fmt=st["marker"],
                color=st["color"],
                label=lbl,
                markersize=4.5,
                elinewidth=1.0,
                capsize=2.5,
                alpha=0.92,
            )

        # Subtle epoch guide + date label near top of timeline
        ep_dt = datetime.strptime(ep, "%Y%b%d")
        ep_mid = ep_dt + timedelta(hours=14)
        ax_top.axvline(ep_mid, color="0.75", linestyle="--", linewidth=0.8, zorder=0)
        # Offset Oct 01 / Oct 02 horizontally so adjacent day labels never overlap
        if ep == "2023OCT01":
            ha, x_lbl = "right", ep_mid - timedelta(hours=10)
        elif ep == "2023OCT02":
            ha, x_lbl = "left", ep_mid + timedelta(hours=10)
        else:
            ha, x_lbl = "center", ep_mid
        ax_top.text(
            x_lbl,
            ylim[1] - 0.03 * (ylim[1] - ylim[0]),
            ep_dt.strftime("%b %d"),
            ha=ha,
            va="top",
            fontsize=8.5,
            color="0.3",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
        )

    ax_top.set_ylim(ylim)
    ax_top.set_ylabel("Flux Density (Jy)", fontsize=10.5, fontweight="bold")
    ax_top.set_xlabel("Date (UTC)", fontsize=10)
    ax_top.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax_top.grid(True, linestyle=":", alpha=0.45)
    ax_top.legend(fontsize=9.5, frameon=True, loc="lower left")
    ax_top.set_title(
        f"{source} — Full Multi-Epoch Light Curve (2023 Oct–Dec)",
        fontsize=11.5,
        fontweight="bold",
    )

    # Bottom row: zoomed intra-epoch panels
    shared_ax: plt.Axes | None = None
    for idx, ep in enumerate(epochs):
        ax = fig.add_subplot(gs[1, idx], sharey=shared_ax)
        if shared_ax is None:
            shared_ax = ax
            ax.set_ylabel("Flux Density (Jy)", fontsize=10, fontweight="bold")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        plot_epoch_panel(ax, epoch_dict[ep], show_legend=False)
        ax.set_ylim(ylim)
        ax.set_title(format_epoch_label(ep), fontsize=9.5, fontweight="bold")
        ax.set_xlabel("UT (h)", fontsize=9)

    fig.suptitle(
        f"ATCA Light Curve: {source} (5500 MHz & 9000 MHz)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    grouped = load_dataset(DATA_DIR)
    make_overview_figure(grouped, DATA_DIR / "lightcurves_overview.png")
    for source, epoch_dict in sorted(grouped.items()):
        slug = source.lower()
        make_source_figure(source, epoch_dict, DATA_DIR / f"lightcurves_{slug}.png")
    print("Generated plots:")
    for name in ["lightcurves_overview.png"] + [
        f"lightcurves_{s.lower()}.png" for s in sorted(grouped.keys())
    ]:
        print(" -", DATA_DIR / name)


if __name__ == "__main__":
    main()
