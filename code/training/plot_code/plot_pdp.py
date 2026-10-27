"""Redraw the existing PDP curve cache; no model loading, fitting or sweeps."""
import json
import math

import matplotlib.pyplot as plt
import numpy as np

from common import FLUX_LABEL, signature, save_figure, require_selected_checkpoints, selected_checkpoints


def plot_figure(config):
    # Keep the original line/rug/categorical-axis drawing logic.
    from partial_depen_analysis import draw_pdp, DRIVER_NAMES, DRIVER_LABELS
    path = config["pdp_curves"]
    metadata_path = path.with_name("pdp_metadata.json")
    metadata = json.loads(metadata_path.read_text())
    require_selected_checkpoints(metadata)
    if metadata["units"] != "mg CH4 m-2 day-1":
        raise ValueError("Unexpected PDP units; inspect the curve cache")
    with np.load(path, allow_pickle=False) as saved:
        curves = {key: saved[key] for key in saved.files}
    indices = curves["feature_indices"].astype(int)
    expected = [DRIVER_NAMES.index(name) for name in metadata["drivers"]]
    if not np.array_equal(indices, expected):
        raise ValueError("PDP cache is incomplete or disagrees with its metadata")
    cols = 4
    rows = math.ceil(len(indices) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 3.15 * rows), squeeze=False)
    paths = []
    audit = {"source": signature([path, metadata_path]), "source_metadata": metadata,
             "checkpoints": selected_checkpoints(),
             "note": "Curves redrawn exactly as cached; conditional station-cell PDP, without upland multiplication. This is a model response plot, not a postprocessed area-mean map."}
    for panel, index in enumerate(indices):
        name, label = DRIVER_NAMES[index], DRIVER_LABELS[index]
        keys = [f"{name}_{suffix}" for suffix in ("grid", "base", "unet", "raw")]
        if any(key not in curves for key in keys):
            raise ValueError(f"Incomplete cached Base/U-Net PDP: {name}")
        values = [curves[key] for key in keys]
        axis = axes.flat[panel]
        draw_pdp(axis, *values, label, panel=panel, models="both", feature_name=name)

        axis.set_xlabel("")
        axis.tick_params(axis="both", labelsize=16)
        axis.title.set_fontsize(18)
        axis.xaxis.label.set_size(16)
        axis.yaxis.label.set_size(16)
        if config.get("pdp_individual", True):
            individual, axis = plt.subplots(figsize=(4.5, 4.5), layout="constrained")
            draw_pdp(axis, *values, label, models="both", feature_name=name)
            axis.set_ylabel(FLUX_LABEL)
            axis.legend(frameon=False)
            paths.extend(save_figure(individual, f"pdp_{name.replace(' ', '_')}", config, audit))
    for axis in axes.flat[len(indices):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.999), fontsize=18)
    fig.supylabel(
        r"CH$_4$ flux (mg CH$_4$ m$^{-2}$ day$^{-1}$; negative = uptake)",
        fontsize=15,
        fontfamily="Times New Roman",
        x=0.007
    )
    fig.tight_layout(rect=(0.035, 0, 1, 0.965), h_pad=2.0, w_pad=2.0)
    paths.extend(save_figure(fig, "pdp_all_drivers", config, audit))
    return paths


if __name__ == "__main__":
    from plot_figures import single_main
    single_main("pdp")
