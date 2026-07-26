"""Compare chamber observations with same-grid TEM output for one-year cases.

The TEM series is obtained through the same helper used by ``--tem_y_input`` in
training.py.  Candidate chamber site-years must contain more than four observed
months by default.  The script selects one high-R2 case and one densely observed,
near-zero-R2 case, then plots both against all 12 monthly TEM values.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import (  # noqa: E402
    get_chamber_tem_y_feature,
    map_chamber_sites_to_tem_raw_indices,
    time_feature_to_year_month,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "chambers"
DEFAULT_CHAMBER_DIR = REPO_ROOT / "data_processed" / "chamber" / "all"
DEFAULT_TEM_DIR = REPO_ROOT / "data_processed" / "TEM" / "full"
# MONTH_LABELS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MONTH_LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)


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
        "panel": base + 3,
        "annotation": max(base - 0.5, 1),
    }


def coordinate_label(lat, lon):
    lat_suffix = "N" if lat >= 0 else "S"
    lon_suffix = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}\N{DEGREE SIGN}{lat_suffix}, {abs(lon):.2f}\N{DEGREE SIGN}{lon_suffix}"


def available_tem_year_range(tem_dir):
    years = sorted(int(path.stem.split("_")[-1]) for path in tem_dir.glob("output_*.npy"))
    if not years:
        raise FileNotFoundError(f"No output_YEAR.npy files found in {tem_dir}")
    return years[0], years[-1] + 1


def load_chamber_arrays(chamber_dir):
    arrays = {}
    for split in ("train", "test"):
        x_path = chamber_dir / f"{split}_data_x.npy"
        y_path = chamber_dir / f"{split}_data_y.npy"
        if not x_path.exists() or not y_path.exists():
            raise FileNotFoundError(f"Missing chamber arrays for the {split} split in {chamber_dir}")
        arrays[split] = (np.load(x_path), np.load(y_path))

    train_x, train_y = arrays["train"]
    test_x, test_y = arrays["test"]
    chamber_x = np.concatenate((train_x, test_x), axis=0)
    chamber_y = np.concatenate((train_y, test_y), axis=0)
    if chamber_x.shape[:2] != chamber_y.shape or chamber_y.shape[1] != 12:
        raise ValueError(
            f"Expected chamber shapes (N, 12, V) and (N, 12), got {chamber_x.shape} and {chamber_y.shape}."
        )
    split_names = np.asarray(["train"] * len(train_x) + ["test"] * len(test_x), dtype=object)
    split_rows = np.concatenate((np.arange(len(train_x)), np.arange(len(test_x))))
    return chamber_x, chamber_y, split_names, split_rows


def coefficient_of_determination(observation, simulation):
    residual_sum = np.sum((simulation - observation) ** 2)
    total_sum = np.sum((observation - np.mean(observation)) ** 2)
    if total_sum <= 1e-12:
        return float("nan")
    return float(1.0 - residual_sum / total_sum)


def pattern_correlation(observation, simulation):
    if np.std(observation) <= 1e-12 or np.std(simulation) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(observation, simulation)[0, 1])


def build_candidates(
    chamber_x,
    chamber_y,
    tem_y,
    tem_coordinates,
    split_names,
    split_rows,
    min_observed_months,
):
    years, _ = time_feature_to_year_month(chamber_x[:, :, 0])
    candidates = []
    for row_index in range(len(chamber_x)):
        valid = np.isfinite(chamber_y[row_index]) & np.isfinite(tem_y[row_index])
        n_observations = int(np.sum(valid))
        if n_observations < min_observed_months:
            continue

        observed_years = np.unique(years[row_index, valid])
        if len(observed_years) != 1:
            raise ValueError(f"Chamber row {row_index} spans multiple years: {observed_years.tolist()}")
        observation = chamber_y[row_index, valid].astype(float)
        simulation = tem_y[row_index, valid].astype(float)
        r2 = coefficient_of_determination(observation, simulation)
        if not np.isfinite(r2):
            continue

        candidates.append(
            {
                "row_index": row_index,
                "split": str(split_names[row_index]),
                "split_row": int(split_rows[row_index]),
                "year": int(observed_years[0]),
                "latitude": float(chamber_x[row_index, 0, 1]),
                "longitude": float(chamber_x[row_index, 0, 2]),
                "tem_latitude": float(tem_coordinates[row_index, 0]),
                "tem_longitude": float(tem_coordinates[row_index, 1]),
                "n_observations": n_observations,
                "r2": r2,
                "correlation": pattern_correlation(observation, simulation),
                "valid": valid,
                "observation": chamber_y[row_index].astype(float),
                "tem": tem_y[row_index].astype(float),
            }
        )
    if len(candidates) < 2:
        raise ValueError(
            f"Fewer than two site-years have at least {min_observed_months} valid observed months."
        )
    return candidates


def select_cases(candidates, poor_r2_threshold):
    good = max(candidates, key=lambda row: (row["r2"], row["n_observations"]))

    # Give the poor-transfer example as much temporal coverage as possible.  Within
    # that dense subset, require near-zero R2 when available and choose the weakest
    # month-to-month pattern correlation.
    poor_candidates = [row for row in candidates if row is not good]
    max_observations = max(row["n_observations"] for row in poor_candidates)
    dense = [row for row in poor_candidates if row["n_observations"] == max_observations]
    near_zero = [row for row in dense if abs(row["r2"]) <= poor_r2_threshold]
    pool = near_zero if near_zero else dense
    poor = min(
        pool,
        key=lambda row: (
            abs(row["correlation"]) if np.isfinite(row["correlation"]) else float("inf"),
            abs(row["r2"]),
        ),
    )
    return good, poor


def panel_label(ax, label, sizes):
    ax.text(
        -0.065,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=sizes["panel"],
        fontweight="bold",
        va="bottom",
    )


def plot_case(ax, row, panel, heading, sizes):
    months = np.arange(1, 13)
    valid = row["valid"]
    ax.plot(
        months,
        row["tem"],
        color="#D62728",
        linewidth=2.35,
        marker="o",
        markersize=3.8,
        label="Gridded Simulations",
        zorder=2,
    )
    ax.plot(
        months[valid],
        row["observation"][valid],
        color="#1F77B4",
        linewidth=2.35,
        marker="o",
        markersize=4.6,
        label="Chamber Observations",
        zorder=3,
    )
    ax.set_xlim(0.65, 12.35)
    ax.set_xticks(months, MONTH_LABELS)
    ax.set_ylabel(r"CH4 uptake (mg m$^{-2}$ day$^{-1}$)", fontsize=sizes["label"])
    ax.set_title(
        f"{row['year']}: Grid: "
        f"({row['tem_latitude']:.2f}, {row['tem_longitude']:.2f}); "
        f"Chamber: ({row['latitude']:.2f}, {row['longitude']:.2f})",
        fontsize=sizes["title"],
        pad=8,
    )
    # ax.text(
    #     0.985,
    #     0.94,
    #     rf"{row['n_observations']} observed months",
    #     transform=ax.transAxes,
    #     ha="right",
    #     va="top",
    #     fontsize=sizes["annotation"],
    # )
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=sizes["legend"], loc="lower left", handlelength=2.7)
    # panel_label(ax, panel, sizes)
    ax.set_xlabel(panel, fontsize=sizes["label"])


def save_candidate_metrics(candidates, output_dir):
    path = output_dir / "chamber_tem_y_candidates.csv"
    fieldnames = (
        "row_index",
        "split",
        "split_row",
        "year",
        "latitude",
        "longitude",
        "tem_latitude",
        "tem_longitude",
        "n_observations",
        "r2",
        "correlation",
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(candidates, key=lambda item: item["r2"], reverse=True):
            writer.writerow({key: row[key] for key in fieldnames})
    return path


def case_summary(row):
    return {
        key: row[key]
        for key in (
            "row_index",
            "split",
            "split_row",
            "year",
            "latitude",
            "longitude",
            "tem_latitude",
            "tem_longitude",
            "n_observations",
            "r2",
            "correlation",
        )
    }


def run(args):
    chamber_dir = Path(args.chamber_dir).expanduser().resolve()
    tem_dir = Path(args.tem_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    chamber_x, chamber_y, split_names, split_rows = load_chamber_arrays(chamber_dir)
    year_range = available_tem_year_range(tem_dir)
    tem_y = get_chamber_tem_y_feature(
        chamber_x,
        str(tem_dir),
        year_range=year_range,
        reference_year=args.reference_year,
    )[..., 0]

    raw_indices = map_chamber_sites_to_tem_raw_indices(chamber_x, str(tem_dir), args.reference_year)
    reference_x = np.load(tem_dir / f"input_{args.reference_year}.npy")
    tem_coordinates = reference_x[raw_indices, 0, 1:3]
    candidates = build_candidates(
        chamber_x,
        chamber_y,
        tem_y,
        tem_coordinates,
        split_names,
        split_rows,
        args.min_observed_months,
    )
    good, poor = select_cases(candidates, args.poor_r2_threshold)

    sizes = font_sizes(args.font_size)
    fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    plot_case(axes[0], good, "(a)", "High TEM-chamber agreement", sizes)
    plot_case(axes[1], poor, "(b)", "Poor TEM-to-chamber transfer", sizes)
    # axes[1].set_xlabel("Month", fontsize=sizes["label"])
    fig.tight_layout(h_pad=2.0)
    figure_path = output_dir / f"{args.output_stem}.pdf"
    fig.savefig(figure_path, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)

    metrics_path = save_candidate_metrics(candidates, output_dir)
    summary = {
        "selection_rule": {
            "minimum_observed_months": args.min_observed_months,
            "good_case": "largest raw-value R2 among eligible site-years",
            "poor_case": (
                "maximum observation coverage, abs(R2) within threshold when available, "
                "then weakest absolute pattern correlation"
            ),
            "poor_r2_threshold": args.poor_r2_threshold,
            "r2_definition": "1 - sum((TEM - chamber)^2) / sum((chamber - mean(chamber))^2), observed months only",
        },
        "good_case": case_summary(good),
        "poor_case": case_summary(poor),
        "figure": str(figure_path),
        "candidate_metrics": str(metrics_path),
    }
    summary_path = output_dir / "chamber_tem_y_comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"High agreement: {good['year']} at {coordinate_label(good['latitude'], good['longitude'])}, "
        f"n={good['n_observations']}, R2={good['r2']:.4f}"
    )
    print(
        f"Poor transfer: {poor['year']} at {coordinate_label(poor['latitude'], poor['longitude'])}, "
        f"n={poor['n_observations']}, R2={poor['r2']:.4f}"
    )
    print(f"Figure: {figure_path}")
    print(f"Candidate metrics: {metrics_path}")
    print(f"Summary: {summary_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Plot high- and low-agreement one-year chamber versus same-grid TEM Y series."
    )
    parser.add_argument("--chamber_dir", default=str(DEFAULT_CHAMBER_DIR))
    parser.add_argument("--tem_dir", default=str(DEFAULT_TEM_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--output_stem", default="chamber_tem_y_pattern_comparison")
    parser.add_argument(
        "--min_observed_months",
        type=int,
        default=5,
        help="Minimum chamber months required per site-year; default 5 enforces more than four months.",
    )
    parser.add_argument(
        "--poor_r2_threshold",
        type=float,
        default=0.1,
        help="Maximum absolute R2 preferred for the densely observed poor-transfer example.",
    )
    parser.add_argument("--reference_year", type=int, default=1979)
    parser.add_argument("--font_size", type=float, default=18.0)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
