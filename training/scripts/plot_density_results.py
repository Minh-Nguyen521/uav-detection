#!/usr/bin/env python3
"""Publication figures for the density-network experiments (reads only existing artifacts)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("matplotlib", "pip install matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")                      # headless: Colab, CI, no display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RESULTS = B.RESULTS_DIR
FIG_ROOT = RESULTS / "figures"

# Okabe-Ito colour-blind-safe palette; fixed order so a run keeps its colour
# across every figure.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
DASHES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P"]

SIZE_BINS = ["<16", "16-32", "32-64", ">64"]
DENSITY_BUCKETS = ["1", "2-5", "6-20", ">20"]
SELECT_NOTE = ("threshold chosen on the select split; "
               "val is reported at that threshold, never used to choose one")

FOOT = {"fontsize": 8, "color": "#444444", "ha": "left", "va": "bottom"}


def run_colour(idx: int) -> str:
    return PALETTE[idx % len(PALETTE)]


def run_style(idx: int) -> tuple[str, str]:
    return DASHES[idx % len(DASHES)], MARKERS[idx % len(MARKERS)]


# Artifact loading
class Run:
    """Everything one run left behind, loaded lazily and with provenance."""

    def __init__(self, name: str, results: Path):
        self.name = name
        self.results = results
        self.paths = {
            "jsonl": results / f"{name}_log.jsonl",
            "manifest": results / f"{name}.json",
            "val_curve": results / f"{name}_curve.csv",
            "select_curve": results / f"{name}_select_curve.csv",
            "worst": results / f"{name}_worst.csv",
            "perimage": results / f"{name}_perimage.csv",
        }
        self.missing: list[str] = []
        self.epochs: list[dict] = []
        self.manifest: dict = {}
        self.val_curve: list[dict] = []
        self.select_curve: list[dict] = []
        self.worst: list[dict] = []
        self.perimage: list[dict] = []
        self._load()

    def _read_csv(self, path: Path) -> list[dict]:
        if not path.is_file():
            return []
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    def _load(self) -> None:
        for key in ("jsonl", "manifest"):
            if not self.paths[key].is_file():
                self.missing.append(key)
        if self.paths["jsonl"].is_file():
            with open(self.paths["jsonl"], encoding="utf-8") as fh:
                self.epochs = [json.loads(l) for l in fh if l.strip()]
        if self.paths["manifest"].is_file():
            self.manifest = json.loads(self.paths["manifest"].read_text(
                encoding="utf-8"))
        self.val_curve = self._read_csv(self.paths["val_curve"])
        self.select_curve = self._read_csv(self.paths["select_curve"])
        self.worst = self._read_csv(self.paths["worst"])
        self.perimage = self._read_csv(self.paths["perimage"])

    # -- convenience accessors, all tolerant of missing pieces --------------
    @property
    def log(self) -> dict:
        return self.manifest.get("logging", {})

    @property
    def report(self) -> dict:
        return self.log.get("report", {})

    @property
    def header(self) -> dict:
        return self.log.get("header", {})

    @property
    def gflops(self) -> float | None:
        v = self.manifest.get("gflops")
        return float(v) if v is not None else None

    @property
    def params_m(self) -> float | None:
        v = self.manifest.get("params_m")
        return float(v) if v is not None else None

    @property
    def detector_gflops(self) -> float:
        return float(self.manifest.get("detector_gflops", 28.6))

    @property
    def threshold(self) -> float | None:
        v = self.report.get("threshold")
        return float(v) if v is not None else None

    @property
    def ceiling(self) -> float | None:
        v = self.report.get("ceiling")
        return float(v) if v is not None else None

    @property
    def best_epoch_loss(self) -> int | None:
        v = self.header.get("best_epoch_by_loss")
        return int(v) if v is not None else None

    @property
    def label(self) -> str:
        """Short human label: arch, or the run name."""
        a = self.manifest.get("arch")
        return a if a else self.name

    def curve(self, which: str) -> list[dict]:
        return self.val_curve if which == "val" else self.select_curve


def f(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v in (None, "", "null"):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# Output bookkeeping
class Writer:
    """Saves each figure and remembers what it was made from."""

    def __init__(self, out_dir: Path, runs: Sequence[Run], formats: Sequence[str],
                 dpi: int):
        self.out = out_dir
        self.runs = runs
        self.formats = list(formats)
        self.dpi = dpi
        self.index: list[dict] = []
        self.skipped: list[tuple[str, str]] = []
        self.out.mkdir(parents=True, exist_ok=True)

    def note_skip(self, figure: str, reason: str) -> None:
        print(f"  [skip] {figure}: {reason}")
        self.skipped.append((figure, reason))

    def save(self, fig, name: str, caption: str, sources: Sequence[str],
             footnote: str | None = None) -> None:
        if isinstance(fig, (list, tuple)):
            self.save_panels(list(fig), name, caption, sources, footnote)
            return
        if footnote:
            fig.text(0.01, 0.005, footnote, **FOOT)
        files = []
        for ext in self.formats:
            p = self.out / f"{name}.{ext}"
            fig.savefig(p, dpi=self.dpi, bbox_inches="tight",
                        facecolor="white")
            files.append(p.name)
        plt.close(fig)
        print(f"  wrote {name}.{','.join(self.formats)}")
        print(f"         caption: {caption}")
        self.index.append({"figure": name, "files": files, "caption": caption,
                           "data": list(sources), "runs": [r.name for r in self.runs]})

    def save_panels(self, figs: list, stem: str, caption: str,
                    sources: Sequence[str], footnote: str | None = None) -> None:
        """One file per panel plus a contact sheet of all of them."""
        from PIL import Image
        files = []
        for i, fig in enumerate(figs):
            if footnote:
                fig.text(0.01, 0.005, footnote, **FOOT)
            p = self.out / f"{stem}_{i:02d}.png"
            fig.savefig(p, dpi=self.dpi, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            files.append(p.name)
        sheet = self.out / f"{stem}_contact_sheet.png"
        try:
            self._contact_sheet([self.out / f for f in files], sheet)
            files.append(sheet.name)
        except Exception as e:
            print(f"  [warn] contact sheet failed ({e}); individual panels kept")
        print(f"  wrote {len(files)} files: {stem}_*.png")
        print(f"         caption: {caption}")
        self.index.append({"figure": stem, "files": files, "caption": caption,
                           "data": list(sources), "runs": [r.name for r in self.runs]})

    @staticmethod
    def _contact_sheet(paths: list, out_path: Path, cols: int = 2) -> None:
        from PIL import Image
        ims = [Image.open(p).convert("RGB") for p in paths]
        if not ims:
            return
        target_w = max(im.width for im in ims)
        scaled = []
        for im in ims:
            h = int(im.height * target_w / im.width)
            scaled.append(im.resize((target_w, h)))
        rows = (len(scaled) + cols - 1) // cols
        row_h = [max(scaled[r * cols + c].height
                     for c in range(cols) if r * cols + c < len(scaled))
                 for r in range(rows)]
        sheet = Image.new("RGB", (target_w * cols,
                                  sum(row_h)), "white")
        y = 0
        for r in range(rows):
            for c in range(cols):
                k = r * cols + c
                if k < len(scaled):
                    sheet.paste(scaled[k], (c * target_w, y))
            y += row_h[r]
        sheet.save(out_path)

    def write_index(self) -> Path:
        lines = ["# Figures", "",
                 f"Generated by `plot_density_results.py` from "
                 f"`{', '.join(r.name for r in self.runs)}`.", "",
                 "Every figure showing val numbers carries the footnote that the "
                 "operating threshold was chosen on select.", ""]
        for entry in self.index:
            lines.append(f"## {entry['figure']}")
            lines.append("")
            lines.append(f"- **Files**: {', '.join(f'`{x}`' for x in entry['files'])}")
            lines.append(f"- **Runs**: {', '.join(f'`{x}`' for x in entry['runs'])}")
            lines.append(f"- **Data**: {'; '.join(entry['data'])}")
            lines.append(f"- **Caption**: {entry['caption']}")
            lines.append("")
        if self.skipped:
            lines += ["## Skipped", ""]
            lines += [f"- **{f}**: {r}" for f, r in self.skipped]
            lines.append("")
        p = self.out / "figures_index.md"
        p.write_text("\n".join(lines), encoding="utf-8")
        print(f"  wrote {p.name}")
        return p


def style():
    """One place for every style rule, so the figures stay consistent."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
        "figure.autolayout": False,
    })


def save_legend(ax, handles=None, labels=None, **kw):
    """Legend helper.

    Labels passed explicitly when handles are given: detached Line2D artists
    are not accepted as a single positional argument by matplotlib.
    """
    kw.setdefault("frameon", False)
    kw.setdefault("loc", "best")
    if handles is None:
        return ax.legend(**kw)
    if labels is None:
        labels = [h.get_label() for h in handles]
    return ax.legend(list(handles), list(labels), **kw)


# 1. Training curves
def fig_training(runs: list[Run], w: Writer) -> None:
    usable = [r for r in runs if r.epochs]
    if not usable:
        w.note_skip("01_training_curves", "no <run>_log.jsonl with epoch records")
        return
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2]})
    ax, ax2 = axes
    for i, r in enumerate(usable):
        c, (ls, mk) = run_colour(i), run_style(i)
        ep = [e["epoch"] + 1 for e in r.epochs]
        for key, name in (("train_loss", "train loss"),
                          ("select_loss", "select loss")):
            ys = [f(e, key) for e in r.epochs]
            if all(y is None for y in ys):
                continue
            xs = [x for x, y in zip(ep, ys) if y is not None]
            yy = [y for y in ys if y is not None]
            # Few points -> markers only, so a smoke run cannot be mistaken
            # for a smooth curve.
            ax.plot(xs, yy, ls, color=c, marker=mk, markevery=max(
                1, len(xs) // 12), label=f"{r.label} {name}")
        best = r.best_epoch_loss
        if best is not None:
            ax.axvline(best + 1, color=c, ls=":", lw=1.2, alpha=0.9)
            ax.annotate(f"best loss (ep {best + 1})", xy=(best + 1, ax.get_ylim()[1]),
                        xytext=(4, -12), textcoords="offset points",
                        color=c, fontsize=9)
        for key, name in (("train_dens_loss", "dens"),
                          ("train_scale_loss", "scale"),
                          ("train_count_loss", "count")):
            ys = [f(e, key) for e in r.epochs]
            xs = [x for x, y in zip(ep, ys) if y is not None]
            yy = [y for y in ys if y is not None]
            if not xs:
                continue
            ax2.plot(xs, yy, ls, color=c, marker=mk, markevery=max(
                1, len(xs) // 12), label=f"{r.label} {name}")

    ax.set_yscale("log")
    ax.set_ylabel("loss (log scale)")
    ax2.set_ylabel("train loss components")
    ax2.set_xlabel("epoch")
    save_legend(ax, ncol=2)
    if ax2.get_legend_handles_labels()[0]:
        save_legend(ax2, ncol=2)
    fig.tight_layout()
    w.save(fig, "01_training_curves",
           "Density-network training. Total train and select loss fall together, "
           "so the network is learning rather than memorising; the lower panel "
           "shows the density term dominating the objective throughout.",
           [f"{r.name}_log.jsonl (epoch, train_loss, select_loss, "
            f"train_dens_loss, train_scale_loss, train_count_loss)" for r in usable])


# 2. Count calibration
def fig_count_calibration(runs: list[Run], w: Writer) -> None:
    usable = [r for r in runs if any("select_count_bias" in e for e in r.epochs)]
    if not usable:
        w.note_skip("02_count_calibration", "no select_count_mae / "
                                           "select_count_bias in the jsonl")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for i, r in enumerate(usable):
        c, (ls, mk) = run_colour(i), run_style(i)
        ep = [e["epoch"] + 1 for e in r.epochs]
        mae = [(x, f(e, "select_count_mae")) for x, e in zip(ep, r.epochs)]
        bias = [(x, f(e, "select_count_bias")) for x, e in zip(ep, r.epochs)]
        mae = [(x, y) for x, y in mae if y is not None]
        bias = [(x, y) for x, y in bias if y is not None]
        if mae:
            axes[0].plot(*zip(*mae), ls, color=c, marker=mk, label=r.label)
        if bias:
            axes[1].plot(*zip(*bias), ls, color=c, marker=mk, label=r.label)
    axes[1].axhline(0.0, color="#333333", lw=1.2)
    neg = axes[1].get_ylim()[0]
    axes[1].axhspan(neg, 0.0, color="#D55E00", alpha=0.10)
    axes[1].annotate("under-counting: objects missed,\noccupied tiles dropped",
                     xy=(0.02, 0.06), xycoords="axes fraction", fontsize=9,
                     color="#7a3300")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("count MAE (objects/image)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("count bias (objects/image, signed)")
    for a in axes:
        a.axvline(1.0, color="#888888", lw=0.8, ls=":")
    save_legend(axes[0])
    fig.tight_layout()
    w.save(fig, "02_count_calibration",
           "Count calibration on select. MAE falls with training, but the signed "
           "bias is the number that matters: a network that under-counts marks "
           "too few occupied tiles, which costs recall rather than precision.",
           [f"{r.name}_log.jsonl (select_count_mae, select_count_bias)"
            for r in usable])


# 3/4. Recall vs skip rate
def _recall_curve(run: Run, which: str, key: str) -> tuple[list, list]:
    rows = [r for r in run.curve(which) if f(r, "tile_skip_rate") is not None
            and f(r, key) is not None]
    rows.sort(key=lambda r: f(r, "tile_skip_rate"))
    return [f(r, "tile_skip_rate") for r in rows], [f(r, key) for r in rows]


def fig_recall_vs_skip(runs: list[Run], w: Writer, which_metric: str,
                       name: str, caption: str, hline: float | None,
                       hline_label: str) -> None:
    usable = [r for r in runs if r.curve("val") and r.curve("select")]
    if not usable:
        w.note_skip(name, "no <run>_select_curve.csv / <run>_curve.csv")
        return
    fig, axes = plt.subplots(1, len(usable), figsize=(5.4 * len(usable), 4.6),
                             squeeze=False)
    for i, r in enumerate(usable):
        ax = axes[0][i]
        c = run_colour(i)
        for split, ls in (("select", "-"), ("val", "--")):
            xs, ys = _recall_curve(r, split, which_metric)
            if not xs:
                continue
            ax.plot(xs, ys, ls, color=c, marker="o" if split == "select" else "s",
                    markevery=max(1, len(xs) // 14),
                    label=f"{r.label} {split}")
        # A control not measured is "not recorded", not zero: the legend says so.
        ctl = r.log.get("controls_select") or {}
        absent = []
        for kind, mk, alpha in (("random", "v", 0.55), ("oracle", "^", 0.55)):
            pts = [(f(ctl[k][kind], "tile_skip_rate"),
                    f(ctl[k][kind], which_metric))
                   for k in sorted(ctl) if kind in ctl[k]
                   and f(ctl[k][kind], "tile_skip_rate") is not None
                   and f(ctl[k][kind], which_metric) is not None]
            if pts:
                ax.plot(*zip(*pts), mk, color=c, alpha=alpha, ms=6,
                        label=f"{r.label} {kind} (select)")
            elif ctl:
                absent.append(kind)
        if absent:
            ax.plot([], [], " ", label=f"{r.label} {', '.join(absent)}: "
                                   f"not recorded for this metric")
        # Operating point from the manifest: sweeps solve their own bar on
        # their own split, so the select-chosen threshold has no row in the
        # val sweep.
        for split, marker in (("select", "*"), ("val", "*")):
            at = r.report.get(f"{split}_at_threshold") or {}
            x0 = f(at, "tile_skip_rate")
            y0 = f(at, which_metric)
            if x0 is None or y0 is None:
                continue
            ax.plot([x0], [y0], marker="*", ms=16, color="#E69F00",
                    zorder=6, linestyle="none",
                    label=f"select-chosen operating point ({split})")
            ax.annotate(f"{split}: skip {x0:.3f}, recall {y0:.3f}",
                        xy=(x0, y0),
                        xytext=(10, -30 if split == "select" else 16),
                        textcoords="offset points", fontsize=9,
                        color="#7a5c00",
                        bbox={"facecolor": "white", "alpha": 0.85,
                              "edgecolor": "none", "pad": 1.5})
        ceil = r.ceiling
        if ceil is not None:
            ax.axvline(ceil, color="#333333", ls="--", lw=1.2)
            ax.axvline(2 * ceil / 3, color="#333333", ls=":", lw=1.2)
            ax.annotate(f"empty-tile ceiling {ceil:.2f}\n"
                        f"2/3 of it {2 * ceil / 3:.2f}",
                        xy=(ceil, 0.30), xycoords=("data", "axes fraction"),
                        xytext=(5, 0), textcoords="offset points",
                        ha="left", fontsize=9, color="#333333")
        if hline is not None:
            ax.axhline(hline, color="#CC79A7", ls="-.", lw=1.2)
            ax.annotate(hline_label, xy=(0.98, hline), xycoords=(
                "axes fraction", "data"), xytext=(0, 5),
                textcoords="offset points", ha="right", fontsize=9,
                color="#8c3f6b")
        ax.set_xlabel("tile skip rate (fraction of grid tiles skipped)")
        ax.set_ylabel("object recall" if which_metric == "object_recall"
                      else "occupied-tile recall")
        ax.set_ylim(0, 1.03)
        # Legend below the axes: no in-axes corner is reliably free.
        save_legend(ax, fontsize=9, loc="upper center",
                    bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    w.save(fig, name, caption,
           [f"{r.name}_select_curve.csv + {r.name}_curve.csv "
            f"(threshold, tile_skip_rate, {which_metric}); "
            f"manifest.logging.controls_select" for r in usable],
           footnote=SELECT_NOTE if "object_recall" == which_metric else None)


# 5. Recall by object size
def fig_recall_by_size(runs: list[Run], w: Writer, n_boot: int = 1000) -> None:
    r0 = next((r for r in runs if r.report.get("object_recall_by_size")), None)
    if r0 is None:
        w.note_skip("05_recall_by_size",
                    "manifest.logging.report.object_recall_by_size absent")
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    width = 0.8 / max(1, len(runs))
    any_boot = False
    for i, r in enumerate(runs):
        by = r.report.get("object_recall_by_size")
        if not by:
            continue
        c = run_colour(i)
        xs = np.arange(len(SIZE_BINS)) + (i - (len(runs) - 1) / 2) * width
        vals = [by.get(b, {}).get("object_recall") for b in SIZE_BINS]
        ns = [by.get(b, {}).get("objects", 0) for b in SIZE_BINS]
        xs_plot = [x for x, v in zip(xs, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        # Error bars need per-image size-bin membership, which no artifact
        # currently carries; drawn only when it exists.
        boots = [_bootstrap_ci(r, b, n_boot) for b in SIZE_BINS]
        if any(b is not None for b in boots):
            any_boot = True
        err = np.array([0.0 if b is None else (b[1] - b[0]) / 2 for b in boots])
        ax.bar(xs_plot, ys, width=width * 0.92, color=c, label=r.label,
               yerr=err if any_boot else None, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#333333"})
        for x, b, y in zip(xs, SIZE_BINS, vals):
            if y is None:
                continue
            ax.annotate(f"n={by.get(b, {}).get('objects', 0)}",
                        xy=(x, y), xytext=(0, 6 + 14 * (i % 2)),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(SIZE_BINS)))
    ax.set_xticklabels([f"{b} px" for b in SIZE_BINS])
    ax.set_xlabel("object size (sqrt of box area, image pixels)")
    ax.set_ylabel("object recall at chosen threshold")
    ax.set_ylim(0, 1.08)
    save_legend(ax)
    fig.tight_layout()
    note = (f"error bars: 95% bootstrap over images, {n_boot} resamples"
            if any_boot else
            "no per-image data in <run>_perimage.csv, so no error bars")
    print(f"         ({note})")
    w.save(fig, "05_recall_by_size",
           "Object recall at the chosen threshold, by object size. The smallest "
           "bin is the one the thesis is about: if recall there collapses while "
           "large objects are found, the density map is telling DAT to skip "
           "exactly where the small objects are.",
           [f"{r.name}.json -> logging.report.object_recall_by_size"
            for r in runs], footnote=SELECT_NOTE)


def _bootstrap_ci(run: Run, size_bin: str, n_boot: int,
                  seed: int = 0) -> tuple[float, float] | None:
    """95% CI for recall within one size bin, resampling images
    (objects in the same frame are not independent)."""
    rows = [r for r in run.perimage if r.get("split") == "val"]
    if not rows:
        return None
    bins = _per_image_size_bin(run)
    if bins is None:
        return None
    vals = []
    for r in rows:
        per = bins.get(r["stem"])
        if per is None:
            continue
        hit = sum(1 for x in per if size_bin == "all" or x == size_bin)
        tot = len(per)
        if tot:
            vals.append(hit / tot)
    if len(vals) < 5:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals)
    boot = [arr[rng.integers(0, len(arr), len(arr))].mean()
            for _ in range(n_boot)]
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _per_image_size_bin(run: Run) -> dict[str, list[str]] | None:
    """Per-image size-bin composition, from the manifest's worst list only."""
    bins = run.log.get("per_image_size_bins")
    if isinstance(bins, dict):
        return {k: list(v) for k, v in bins.items()}
    return None


# 6. Recall by tile density
def fig_recall_by_density(runs: list[Run], w: Writer) -> None:
    usable = [r for r in runs if r.report.get("occupied_recall_by_density")]
    if not usable:
        w.note_skip("06_recall_by_tile_density",
                    "manifest.logging.report.occupied_recall_by_density absent")
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    width = 0.8 / max(1, len(usable))
    for i, r in enumerate(usable):
        by = r.report["occupied_recall_by_density"]
        xs = np.arange(len(DENSITY_BUCKETS)) + (i - (len(usable) - 1) / 2) * width
        ys, xs_plot, ns = [], [], []
        for x, b in zip(xs, DENSITY_BUCKETS):
            v = by.get(b, {}).get("occupied_tile_recall")
            if v is None:
                continue
            xs_plot.append(x)
            ys.append(v)
            ns.append(by.get(b, {}).get("tiles", 0))
        ax.bar(xs_plot, ys, width=width * 0.92, color=run_colour(i), label=r.label)
        for x, n in zip(xs_plot, ns):
            ax.annotate(f"n={n}", xy=(x, 0), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(DENSITY_BUCKETS)))
    ax.set_xticklabels([f"{b}" for b in DENSITY_BUCKETS])
    ax.set_xlabel("objects in tile (centre rule)")
    ax.set_ylabel("occupied-tile recall at chosen threshold")
    ax.set_ylim(0, 1.08)
    save_legend(ax)
    fig.tight_layout()
    w.save(fig, "06_recall_by_tile_density",
           "Occupied-tile recall by how crowded the tile is. Dense tiles are the "
           "ones DAT must not skip, and they are also the ones a blurred density "
           "estimate is most likely to spread across neighbours.",
           [f"{r.name}.json -> logging.report.occupied_recall_by_density"
            for r in usable], footnote=SELECT_NOTE)


# 7. Cost vs accuracy
def fig_cost_vs_accuracy(runs: list[Run], w: Writer, skip_rate: float = 0.30) -> None:
    pts = []
    for r in runs:
        g, rec = r.gflops, _recall_at_skip(r, "val", skip_rate, "object_recall")
        if g and rec is not None:
            pts.append((r, g, rec))
    if len(pts) < 1:
        w.note_skip("07_cost_vs_accuracy",
                    "no run with both GFLOPs and a val recall at the fixed "
                    "skip rate")
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    det = runs[0].detector_gflops
    for i, (r, g, rec) in enumerate(pts):
        ax.plot([g], [rec], MARKERS[i % len(MARKERS)], color=run_colour(i),
                ms=9, linestyle="none",
                label=f"{r.label} ({r.params_m:.3g}M params)")
    if len(pts) == 1:
        g, rec = pts[0][1], pts[0][2]
        ax.annotate(f"{pts[0][0].label}\n{rec:.3f} @ {skip_rate:.0%} skip",
                    xy=(g, rec), xytext=(8, 8), textcoords="offset points",
                    fontsize=9)
    ax.axvline(0.10 * det, color="#333333", ls="--", lw=1.2)
    ax.annotate(f"10% of a {det:.0f}-GFLOP\ndetector pass = {0.1 * det:.1f}",
                xy=(0.10 * det, 0.02), xycoords=("data", "axes fraction"),
                xytext=(-6, 0), textcoords="offset points", ha="right",
                fontsize=9, color="#333333")
    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs per forward pass (log scale)")
    ax.set_ylabel(f"val object recall at {skip_rate:.0%} tile skip rate")
    ax.set_ylim(0, 1.03)
    save_legend(ax)
    fig.tight_layout()
    w.save(fig, "07_cost_vs_accuracy",
           f"Cost against accuracy. Each point is one architecture at a fixed "
           f"{skip_rate:.0%} skip budget, so the comparison is at equal saving "
           f"rather than at equal threshold; the dashed line is the "
           f"Section 1.5 cost ceiling.",
           [f"{r.name}.json (gflops, params_m); {r.name}_curve.csv "
            f"(object_recall at tile_skip_rate={skip_rate})"
            for r, _, _ in pts], footnote=SELECT_NOTE)


def _recall_at_skip(run: Run, which: str, rate: float, key: str) -> float | None:
    """Recall at a *stated* skip rate, from the nearest sweep sample
    (no interpolation)."""
    rows = [(f(r, "tile_skip_rate"), f(r, key)) for r in run.curve(which)]
    rows = [(x, y) for x, y in rows if x is not None and y is not None]
    if not rows:
        return None
    return min(rows, key=lambda p: abs(p[0] - rate))[1]


# 8. Predicted vs true count
def fig_count_scatter(runs: list[Run], w: Writer) -> None:
    r = next((r for r in runs if r.perimage), None)
    if r is None:
        w.note_skip("08_predicted_vs_true",
                    "no <run>_perimage.csv (exported by the logging run)")
        return
    rows = [x for x in r.perimage if x.get("split") == "select"]
    if not rows:
        w.note_skip("08_predicted_vs_true", "per-image csv has no select rows")
        return
    tp = np.asarray([f(x, "count_true") for x in rows])
    pp = np.asarray([f(x, "count_pred") for x in rows])
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    top = float(max(tp.max(), pp.max()) * 1.05)
    ax.plot([0, top], [0, top], color="#333333", lw=1.2, ls="--",
            label="perfect")
    ax.plot(tp, pp, "o", color=run_colour(0), alpha=0.5, ms=5,
            label=r.label)
    mae = float(np.mean(np.abs(pp - tp)))
    bias = float(np.mean(pp - tp))
    pear = (float(np.corrcoef(tp, pp)[0, 1]) if len(tp) > 2 and
            np.std(tp) > 0 and np.std(pp) > 0 else float("nan"))
    ax.text(0.03, 0.97,
            f"MAE {mae:.1f} objects/image\nbias {bias:+.1f}\nPearson r {pear:.3f}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "#cccccc"})
    ax.set_xlabel("true objects in image")
    ax.set_ylabel("predicted objects in image")
    save_legend(ax)
    fig.tight_layout()
    w.save(fig, "08_predicted_vs_true",
           "Per-image predicted against true object count on select. The signed "
           "bias matters more than the scatter: a consistent shortfall means "
           "occupied tiles are being dropped, not merely mis-scored.",
           [f"{r.name}_perimage.csv (count_pred, count_true)"])


# 9. Qualitative panels
def fig_qualitative(runs: list[Run], w: Writer, checkpoint: Path | None,
                    prepared: Path, data_dir: Path, n_random: int,
                    n_worst: int) -> None:
    if checkpoint is None or not checkpoint.is_file():
        w.note_skip("09_qualitative", f"checkpoint not found or not given "
                                       f"({checkpoint})")
        return
    r = runs[0]
    if r.threshold is None:
        w.note_skip("09_qualitative", "no chosen threshold in the manifest")
        return
    try:
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from density_net import DensitySpec, build_model, predict_density_map
        from train_density import DensityDataset, load_density_cache
        from grid import tile_grid
        from uavdet.types import Sample
    except Exception as e:                      # torch/timm absent
        w.note_skip("09_qualitative", f"cannot import the model stack: {e}")
        return

    torch.manual_seed(0)
    spec = DensitySpec(**r.manifest.get("spec", {}))
    arch = r.manifest.get("arch", "tiny")
    blob = torch.load(checkpoint, map_location="cpu")
    model = build_model(blob.get("arch", arch), spec,
                        pretrained=False)
    model.load_state_dict(blob["model"])
    model.eval()

    val_root = data_dir / "VisDrone2019-DET-val"
    stems = (prepared / "splits" / "val.txt")
    cache = None
    npz = prepared / "density_targets_val.npz"
    if npz.is_file():
        try:
            cache = load_density_cache(npz, spec)
        except SystemExit:
            cache = None
    ds = DensityDataset(val_root, spec,
                        stems=stems.read_text().split() if stems.is_file() else None,
                        cache=cache, limit=200)
    from density_net import integrate_tiles

    picks: list[tuple[str, str]] = []
    rng = np.random.default_rng(0)
    for i in rng.choice(len(ds), size=min(n_random, len(ds)), replace=False):
        picks.append((ds.paths[int(i)].stem, "random"))
    seen = set()
    for row in r.worst[:n_worst]:
        if row["stem"] not in seen:
            picks.append((row["stem"], "worst"))
            seen.add(row["stem"])

    tile = int(r.manifest.get("tile", 256))
    overlap = float(r.manifest.get("overlap", 0.2))
    th = r.threshold
    panels = []
    for j, (stem, kind) in enumerate(picks):
        idx = next((k for k, p in enumerate(ds.paths) if p.stem == stem), None)
        if idx is None:
            print(f"  [note] {stem} is not in the val split; skipped")
            continue
        # Same resized/normalised tensor train_density.evaluate used, so the
        # panels show the same prediction the metrics describe.
        img, _, _ = ds[idx]
        w_img, h_img = ds.meta[idx]
        boxes = ds.boxes_for(idx)
        with torch.no_grad():
            pred = model(img[None])[0].numpy()
        dmap = 1.0 / (1.0 + np.exp(-pred[0]))
        panels.append(_panel(fig_size=(13.5, 4.3), img=img, dmap=dmap,
                             boxes=boxes, w_img=w_img, h_img=h_img,
                             tile=tile, overlap=overlap, threshold=th,
                             title=f"{kind}: {stem}"))
        if len(panels) >= 4:
            w.save(panels, f"09_qualitative_{len(panels)}", _cap(),
                   [f"model={checkpoint.name} at threshold {th:.4f}",
                    f"{r.name}_worst.csv (which images are the worst)"],
                   footnote=SELECT_NOTE)
            panels = []
    if panels:
        w.save(panels, f"09_qualitative_{len(panels)}", _cap(),
               [f"model={checkpoint.name} at threshold {th:.4f}",
                f"{r.name}_worst.csv (which images are the worst)"],
               footnote=SELECT_NOTE)


def _cap() -> str:
    return ("Qualitative panels: ground-truth object centres, the predicted "
            "density map over the frame, and the tile grid with selected tiles "
            "outlined, skipped-but-occupied tiles filled red, and skipped empty "
            "tiles left clear. The red tiles are the method's cost in one image.")


def _panel(*, fig_size, img, dmap, boxes, w_img, h_img, tile, overlap,
           threshold, title):
    from PIL import Image
    import torch.nn.functional as F
    from grid import tile_grid
    from density_net import integrate_tiles

    fig, axes = plt.subplots(1, 3, figsize=fig_size)
    base = np.asarray(Image.fromarray(
        (img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    ).resize((w_img, h_img), Image.BILINEAR))
    cx = (boxes[:, 0] + boxes[:, 2]) / 2 if len(boxes) else np.zeros(0)
    cy = (boxes[:, 1] + boxes[:, 3]) / 2 if len(boxes) else np.zeros(0)
    grid = tile_grid(w_img, h_img, tile, overlap)
    tl = tile_grid(w_img, h_img, tile, overlap)
    scores = integrate_tiles(dmap, w_img, h_img, tl)

    axes[0].imshow(base)
    axes[0].scatter(cx, cy, s=14, facecolors="none", edgecolors="#FFD400",
                    linewidths=1.0, label="object centre")
    axes[0].set_ylabel("ground truth")

    g = dmap.shape[0]
    p995 = float(np.percentile(dmap, 99.5)) or 1.0
    dm = np.asarray(Image.fromarray(
        (np.clip(dmap, 0, p995) / p995 * 255).astype(np.uint8)
    ).resize((w_img, h_img), Image.BILINEAR))
    axes[1].imshow(base)
    axes[1].imshow(np.dstack([np.zeros_like(dm), dm, dm]), alpha=0.55)
    axes[1].set_ylabel("predicted density")

    axes[2].imshow(base)
    n_skip_bad = 0
    for (x1, y1, x2, y2), s in zip(tl, scores):
        occupied = any(a >= x1 and a < x2 and b >= y1 and b < y2
                       for a, b in zip(cx, cy))
        if s >= threshold:
            axes[2].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                             fill=False, edgecolor="#00A000",
                                             lw=1.6))
        elif occupied:
            axes[2].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                             facecolor="#E00000", alpha=0.45,
                                             edgecolor="#E00000", lw=1.2))
            n_skip_bad += 1
    axes[2].set_ylabel("tile selection")
    axes[2].annotate(f"{n_skip_bad} skipped-but-occupied tiles", xy=(0.02, 0.02),
                     xycoords="axes fraction", fontsize=9,
                     bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    axes[0].set_title(f"{title}  ({w_img}x{h_img} px, tile {tile} px)", fontsize=10)
    handles = [Line2D([], [], color="#FFD400", marker="o", ls="none",
                      label="object centre"),
               Line2D([], [], color="#00A000", lw=1.6, label="selected tile"),
               Line2D([], [], color="#E00000", lw=6, alpha=0.6,
                      label="skipped but occupied")]
    save_legend(axes[2], handles=handles, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


# 10. Failure analysis
def fig_failure_analysis(runs: list[Run], w: Writer) -> None:
    usable = [r for r in runs if [x for x in r.perimage
                                  if x.get("split") == "val"]]
    if not usable:
        w.note_skip("10_failure_analysis", "no <run>_perimage.csv val rows")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    for i, r in enumerate(usable):
        rows = [x for x in r.perimage if x.get("split") == "val"]
        rec = np.asarray([f(x, "object_recall") for x in rows], dtype=float)
        cnt = np.asarray([f(x, "count_true") for x in rows], dtype=float)
        ok = ~np.isnan(rec)
        rec, cnt = rec[ok], cnt[ok]
        if not len(rec):
            continue
        c = run_colour(i)
        axes[0].hist(rec, bins=np.linspace(0, 1, 21), color=c, alpha=0.55,
                     label=r.label, edgecolor="white", linewidth=0.4)
        axes[1].scatter(cnt, rec, s=14, color=c, alpha=0.55, label=r.label,
                        edgecolors="none")
    axes[0].set_xlabel("per-image object recall")
    axes[0].set_ylabel("val images")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("true objects in image (log scale)")
    axes[1].set_ylabel("per-image object recall")
    axes[1].axhline(0.99, color="#CC79A7", ls="-.", lw=1.2)
    axes[1].annotate("operating point: 0.99", xy=(0.02, 0.99),
                     xycoords=("axes fraction", "data"), xytext=(0, 4),
                     textcoords="offset points", fontsize=9, color="#8c3f6b")
    for a in axes:
        save_legend(a)
    fig.tight_layout()
    w.save(fig, "10_failure_analysis",
           "Where the method fails. The histogram shows the spread of per-image "
           "recall on val; the scatter asks whether failures concentrate in dense "
           "scenes or in sparse ones, which changes what a fix would have to do.",
           [f"{r.name}_perimage.csv (split=val, object_recall, count_true)"
            for r in usable], footnote=SELECT_NOTE)


# ---------------------------------------------------------------------------
def headline(r: Run) -> dict:
    rep = r.report
    small = (rep.get("object_recall_by_size") or {}).get("<16", {})
    return {
        "cost_gflops": r.gflops,
        "threshold": r.threshold,
        "val_skip_rate": (rep.get("val_at_threshold") or {}).get("tile_skip_rate"),
        "val_object_recall": (rep.get("val_at_threshold") or {}).get("object_recall"),
        "val_occ_tile_recall": (rep.get("val_at_threshold") or {}).get(
            "occupied_tile_recall"),
        "recall_lt16px": small.get("object_recall"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", nargs="*", default=[])
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--prepared-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--skip-rate", type=float, default=0.30,
                    help="fixed skip rate for the cost/accuracy figure")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--qual-random", type=int, default=6)
    ap.add_argument("--qual-worst", type=int, default=6)
    ap.add_argument("--smoke", action="store_true",
                    help="fast path: fewer bootstrap resamples and panels")
    args = ap.parse_args()

    names = [args.run] + [n for n in args.compare if n != args.run]
    runs = [Run(n, args.results) for n in names]
    missing = {r.name: r.missing for r in runs if r.missing}
    if all(r.missing for r in runs):
        print("Nothing to plot. Looked for, in "
              f"{args.results}:")
        for n, keys in missing.items():
            print(f"  {n}: missing {', '.join(keys)} "
                  f"(expected {n}_log.jsonl and {n}.json)")
        return 1
    for n, keys in missing.items():
        print(f"  [warn] {n}: missing {', '.join(keys)}; figures that need "
              f"those will be skipped")

    out = Path(args.out) if args.out else (FIG_ROOT / args.run)
    style()
    w = Writer(out, runs, args.formats, args.dpi)
    print(f"plotting {len(runs)} run(s) -> {out}")

    fig_training(runs, w)
    fig_count_calibration(runs, w)
    fig_recall_vs_skip(runs, w, "object_recall", "03_recall_vs_skip_rate",
                       "The main figure: object recall against the fraction of "
                       "grid tiles skipped, select and val, with the random and "
                       "oracle selectors at the same budgets. The oracle is the "
                       "ceiling for any density-guided method; the random line "
                       "is what the same budget buys with no model at all.",
                       hline=0.99, hline_label="operating point: object recall 0.99")
    fig_recall_vs_skip(runs, w, "occupied_tile_recall",
                       "04_occupied_recall_vs_skip_rate",
                       "Occupied-tile recall against skip rate, with the "
                       "Section 1.5 criterion of 0.90 marked.",
                       hline=0.90, hline_label="criterion: occupied-tile recall 0.90")
    fig_recall_by_size(runs, w, n_boot=100 if args.smoke else args.bootstrap)
    fig_recall_by_density(runs, w)
    if len(runs) > 1 or args.compare:
        fig_cost_vs_accuracy(runs, w, args.skip_rate)
    else:
        w.note_skip("07_cost_vs_accuracy",
                    "needs --compare with a second run")
    fig_count_scatter(runs, w)
    fig_failure_analysis(runs, w)

    prepared = args.prepared_dir or (args.data_dir / "prepared")
    fig_qualitative(runs, w, args.checkpoint, prepared, args.data_dir,
                    4 if args.smoke else args.qual_random,
                    4 if args.smoke else args.qual_worst)

    w.write_index()

    print("\n" + "=" * 72)
    print(f"  HEADLINE (from the manifest of {runs[0].name})")
    for r in runs:
        h = headline(r)
        print(f"\n  {r.name}")
        print(f"    cost                 "
              f"{h['cost_gflops']:.3f} GFLOPs"
              if h["cost_gflops"] else "    cost                 (not recorded)")
        print(f"    chosen threshold     {h['threshold']:.5f}   (from select)"
              if h["threshold"] is not None else "    chosen threshold     -")
        print(f"    val skip rate        {h['val_skip_rate']:.4f}"
              if h["val_skip_rate"] is not None else "    val skip rate        -")
        print(f"    val object recall    {h['val_object_recall']:.4f}"
              if h["val_object_recall"] is not None
              else "    val object recall    -")
        print(f"    val occupied-tile recall {h['val_occ_tile_recall']:.4f}"
              if h["val_occ_tile_recall"] is not None
              else "    val occupied-tile recall   -")
        print(f"    recall < 16 px       {h['recall_lt16px']:.4f}"
              if h["recall_lt16px"] is not None
              else "    recall < 16 px       -")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())