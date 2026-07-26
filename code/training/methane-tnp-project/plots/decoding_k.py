
import argparse
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "figures" / "decoding_k.pdf"

K_VALUES = np.array([1, 2, 4, 8])

temporal_r2 = [0.5099, 0.4456, 0.3921, 0.3841]
temporal_rmse = [1.1051, 1.1752, 1.2306, 1.2387]

spatial_r2 = [0.16, 0.1253, 0.1562, 0.1583]
spatial_rmse = [1.62, 1.6483, 1.618, 1.6179]

R2_COLOR = "#4C78A8"
RMSE_COLOR = "#F58518"


def register_times_new_roman():
    family = "Times New Roman"
    for path in (
        Path.home() / ".local/share/fonts/times.ttf",
        Path.home() / ".local/share/fonts/timesbd.ttf",
        Path.home() / ".local/share/fonts/timesi.ttf",
        Path.home() / ".local/share/fonts/timesbi.ttf",
    ):
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            family = font_manager.FontProperties(fname=str(path)).get_name()
    return family


TIMES_NEW_ROMAN = register_times_new_roman()
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [TIMES_NEW_ROMAN],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "mathtext.fontset": "stix",
        "mathtext.default": "bf",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def font_sizes(base):
    return {
        "title": base + 1,
        "label": base,
        "tick": max(base - 1, 1),
        "legend": max(base - 1, 1),
        "annotation": max(base - 2, 1),
    }


def plot_panel(ax, r2_values, rmse_values, title, sizes):
    positions = np.arange(len(K_VALUES))
    width = 0.34
    rmse_ax = ax.twinx()

    r2_bars = ax.bar(
        positions - width / 2,
        r2_values,
        width,
        color=R2_COLOR,
        label=r"$R^2$",
        zorder=3,
    )
    rmse_bars = rmse_ax.bar(
        positions + width / 2,
        rmse_values,
        width,
        color=RMSE_COLOR,
        label="RMSE",
        zorder=3,
    )

    ax.set_title(title, fontsize=sizes["title"], pad=8)
    ax.set_ylabel(r"$R^2$", color=R2_COLOR, fontsize=sizes["label"])
    rmse_ax.set_ylabel("RMSE", color=RMSE_COLOR, fontsize=sizes["label"])
    ax.set_xticks(positions, K_VALUES)
    ax.set_ylim(0, max(r2_values) * 1.25)
    rmse_ax.set_ylim(0, max(rmse_values) * 1.14)

    ax.tick_params(axis="x", labelsize=sizes["tick"])
    ax.tick_params(axis="y", colors=R2_COLOR, labelsize=sizes["tick"])
    rmse_ax.tick_params(axis="y", colors=RMSE_COLOR, labelsize=sizes["tick"])
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    rmse_ax.spines["top"].set_visible(False)

    ax.bar_label(
        r2_bars,
        fmt="%.2f",
        padding=3,
        fontsize=sizes["annotation"],
        fontweight="bold",
        color=R2_COLOR,
    )
    rmse_ax.bar_label(
        rmse_bars,
        fmt="%.2f",
        padding=3,
        fontsize=sizes["annotation"],
        fontweight="bold",
        color=RMSE_COLOR,
    )
    return r2_bars, rmse_bars


def make_figure(output_path, font_size):
    sizes = font_sizes(font_size)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    handles = plot_panel(
        axes[0],
        temporal_r2,
        temporal_rmse,
        "Temporal Extrapolation",
        sizes,
    )
    plot_panel(
        axes[1],
        spatial_r2,
        spatial_rmse,
        "Spatial Extrapolation",
        sizes,
    )
    axes[1].set_xlabel("Number of  neighbors in decoding", fontsize=sizes["label"])

    fig.legend(
        [handles[0], handles[1]],
        [r"$R^2$", "RMSE"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=sizes["legend"],
    )
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=2.0, rect=(0, 0, 1, 0.96))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.08,
    )
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the decoder neighbor-k ablation results."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--font_size", type=float, default=18.0)
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = args.output.expanduser().resolve()
    make_figure(output_path, args.font_size)
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
