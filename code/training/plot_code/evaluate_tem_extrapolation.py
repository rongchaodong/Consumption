"""Match native monthly TEM to the actual ChamberAllDataset held-out samples.

No training or model inference. Spatial folds are obtained from the dataset
class itself; TEM is sampled once per chamber-month at its supplied coordinates.
"""
import argparse
import hashlib
import os
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

from common import ROOT, TRAINING, UNITS, load_config, signature, write_json
from dataset import ChamberAllDataset, time_feature_to_year_month


def load_observations(seed, task):
    """Retain original coordinates and the training dataset's float32 labels."""
    directory = ROOT / "data_processed/chamber/all"
    paths = [directory / f"{split}_data_{kind}.npy"
             for split in ("train", "test") for kind in ("x", "y")]
    train_x, train_y, test_x, test_y = [np.load(path) for path in paths]
    x = np.concatenate([train_x, test_x])
    y = np.concatenate([train_y, test_y]).astype(np.float32)
    if x.shape[:2] != y.shape or y.shape[1] != 12 or np.isinf(y).any():
        raise ValueError("Expected 12-month chamber sequences and finite-or-NaN labels")
    time = x[:, :, 0]
    if (not np.isfinite(time).all() or not np.array_equal(time, np.rint(time))
            or not np.all(np.diff(time, axis=1) == 1)
            or not np.all((time[:, 0] - 1) % 12 == 0)):
        raise ValueError("Chamber chronology is not consecutive January–December")
    locations = x[:, 0, 1:3]
    if (not np.isfinite(locations).all()
            or not np.all(x[:, :, 1:3] == locations[:, None, :])
            or np.any(np.abs(locations[:, 0]) > 90)
            or np.any(np.abs(locations[:, 1]) > 180)):
        raise ValueError("Invalid or changing site coordinates within a sequence")
    sites = np.array([f"{lat:.4f}_{lon:.4f}" for lat, lon in locations])
    years = np.array([time_feature_to_year_month(t)[0] for t in time[:, 0]])
    temporal_test = np.arange(len(x)) >= len(train_x)
    folds = np.zeros(len(x), dtype=int)
    checks = []

    # The class uses paths relative to training/, and loads embeddings even for
    # model='lstm'. Instantiating it ensures future split changes fail visibly.
    cwd = Path.cwd()
    try:
        os.chdir(TRAINING)
        tasks = ["temporal", "spatial"] if task == "both" else [task]
        for kind in tasks:
            for fold in (range(1, 6) if kind == "spatial" else [0]):
                dataset = ChamberAllDataset(
                    None, mode="test", task_type=kind, random_seed=seed,
                    fold=max(fold - 1, 0), model="lstm", alphaearth="005deg")
                selected = (np.isin(sites, list(dataset.spatial_sites))
                            if kind == "spatial" else temporal_test)
                np.testing.assert_array_equal(dataset.x_data.numpy(), x[selected].astype(np.float32))
                np.testing.assert_array_equal(dataset.y_data.numpy(), y[selected])
                if kind == "spatial":
                    if np.any(folds[selected] != 0):
                        raise ValueError("Spatial folds overlap")
                    folds[selected] = fold
                checks.append({"task": kind, "fold": fold,
                               "site_years": int(selected.sum()),
                               "sites": len(set(sites[selected])),
                               "observed_months": int(np.isfinite(y[selected]).sum()),
                               "exact_dataset_array_match": True})
                del dataset
    finally:
        os.chdir(cwd)
    if task != "temporal" and np.any(folds == 0):
        raise ValueError("Spatial test folds do not partition all sequences")

    # This index matches build_residual_005deg_data.write_chamber and saved
    # model predictions, including sequences with no observation in a month.
    site_year_index = np.empty(len(x), dtype=int)
    for year in np.unique(years):
        site_year_index[years == year] = np.arange((years == year).sum())
    sequence, month0 = np.where(np.isfinite(y))
    decoded = np.array([time_feature_to_year_month(t) for t in time[sequence, month0]])
    np.testing.assert_array_equal(decoded[:, 0], years[sequence])
    np.testing.assert_array_equal(decoded[:, 1], month0)
    frame = pd.DataFrame({
        "sequence_index": sequence, "site_year_index": site_year_index[sequence],
        "source_split": np.where(temporal_test[sequence], "test", "train"),
        "source_index": np.where(temporal_test[sequence], sequence - len(train_x), sequence),
        "spatial_fold": folds[sequence], "site": sites[sequence],
        "year": decoded[:, 0], "month": decoded[:, 1] + 1,
        "time_feature": time[sequence, month0].astype(int),
        "latitude": locations[sequence, 0], "longitude": locations[sequence, 1],
        "observed": y[sequence, month0].astype(np.float64),
    })
    if task == "temporal":
        frame = frame[frame.source_split == "test"].reset_index(drop=True)
    audit = {"sources": signature(paths), "split_checks": checks,
             "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [*paths, TRAINING / "dataset.py"]},
             "temporal_split": "Original test_data_x/y.npy; per-site held-out years, not a new global year cutoff",
             "spatial_split": "Actual ChamberAllDataset test instances; five site folds, four-decimal coordinate IDs",
             "spatial_seed": seed,
             "labels": "Existing physical-unit y_data cast to float32 exactly as ChamberAllDataset; no normalization or new clipping",
             "label_preprocessing": "chamber.ipynb builds monthly labels from FCH4_daily_mean and clips positive observations to zero before saving the source arrays"}
    return frame, audit


def nearest_coordinate(values, centers, longitude=False):
    """Nearest supplied grid point, with explicit tie rule and distance limit."""
    values, centers = np.asarray(values, dtype=float), np.asarray(centers, dtype=float)
    step = np.diff(centers)
    if (centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all()
            or not np.allclose(step, step[0]) or not np.isclose(abs(step[0]), 0.5)):
        raise ValueError("Expected native regular 0.5-degree TEM coordinates")
    delta = values[:, None] - centers[None, :]
    if longitude:
        delta = (delta + 180) % 360 - 180
    distance = np.abs(delta)
    index = distance.argmin(axis=1)
    offset = delta[np.arange(len(values)), index]
    ties = np.sum(np.isclose(distance, np.abs(offset[:, None]), atol=1e-10, rtol=0), axis=1) > 1
    inside = np.isfinite(values) & (np.abs(offset) <= abs(step[0]) / 2 + 1e-10)
    return index, offset, ties, inside


def sample_tem(observations, path):
    frame = observations.copy()
    with netCDF4.Dataset(path) as source:
        var = source["ch4_oxidation"]
        if (var.dimensions != ("month", "year", "longitude", "latitude")
                or var.getncattr("unit") != "mg/m2/day"
                or var.getncattr("description") != "CH4 oxidation from soil sink"):
            raise ValueError("Unexpected TEM axes, units or variable definition; inspect source")
        years, months = np.asarray(source["year"][:]), np.asarray(source["month"][:])
        if (not np.array_equal(years, np.rint(years)) or len(np.unique(years)) != len(years)
                or not np.array_equal(months, np.arange(1, 13))):
            raise ValueError("Invalid TEM year/month coordinate")
        lat, lon = np.asarray(source["latitude"][:]), np.asarray(source["longitude"][:])
        for name, centers in (("latitude", lat), ("longitude", lon)):
            index, offset, ties, inside = nearest_coordinate(frame[name], centers, name == "longitude")
            frame[f"tem_{name}_index"] = index
            frame[f"tem_{name}"] = centers[index]
            frame[f"{name}_offset_deg"] = offset
            frame[f"{name}_tie"] = ties
            frame[f"{name}_in_grid"] = inside
        frame["tem_year_index"] = frame.year.map({int(y): i for i, y in enumerate(years)}).fillna(-1).astype(int)
        frame["tem_month_index"] = frame.month - 1
        frame["tem"] = np.nan
        frame["status"] = "matched"
        frame.loc[~(frame.latitude_in_grid & frame.longitude_in_grid), "status"] = "outside_tem_grid"
        frame.loc[frame.tem_year_index < 0, "status"] = "year_unavailable"
        eligible = frame.status == "matched"
        # Read one native monthly plane (~2 MB), then paired [lon, lat] points.
        # NetCDF4 fancy indexing is Cartesian: never pass two point arrays to it.
        for (year, month), group in frame[eligible].groupby(["year", "month"], sort=True):
            yi, mi = int(group.tem_year_index.iloc[0]), int(group.tem_month_index.iloc[0])
            plane = np.asarray(np.ma.filled(var[mi, yi, :, :], np.nan), dtype=np.float64)
            frame.loc[group.index, "tem"] = plane[group.tem_longitude_index, group.tem_latitude_index]
        frame.loc[eligible & ~np.isfinite(frame.tem), "status"] = "native_tem_missing"
        frame["used"] = frame.status == "matched"
        # Independently check random matched/missing cells against scalar native
        # indexing, including axis order and exact month/year lookup.
        check = frame[eligible].sample(n=min(40, int(eligible.sum())), random_state=42)
        if "observed" in frame:
            squared_error = (frame.loc[frame.used, "tem"] - frame.loc[frame.used, "observed"])**2
            extreme = frame.loc[squared_error.nlargest(20).index]
            check = pd.concat([check, extreme]).loc[lambda d: ~d.index.duplicated()]
        for row in check.itertuples():
            scalar = np.ma.filled(var[row.tem_month_index, row.tem_year_index,
                                      row.tem_longitude_index, row.tem_latitude_index], np.nan)
            np.testing.assert_equal(row.tem, float(scalar))
        audit = {"source": signature([path]), "variable": "ch4_oxidation",
                 "dimensions": list(var.dimensions), "attributes": var.__dict__,
                 "source_years": [int(years.min()), int(years.max())],
                 "latitude_endpoints": [float(lat[0]), float(lat[-1])],
                 "longitude_endpoints": [float(lon[0]), float(lon[-1])],
                 "matching": "Exact year and month; nearest supplied 0.5-degree coordinates within 0.25 degree per axis; periodic longitude; no resampling or coordinate shift",
                 "tie_rule": "First coordinate in source order on exact ties (north latitude / west longitude except periodic seam)",
                 "coordinates": "Original float64 chamber positions, also used by the saved model evaluation; site-ID rounding is only for split membership",
                 "sign_and_units": "Native signed mg CH4 m-2 day-1, negative uptake; no sign reversal, monthly-total conversion, clipping or additional upland factor",
                 "missing_policy": "No time extrapolation, zero filling or nearest-valid-land search; native missing values excluded and zero retained",
                 "scalar_index_checks": len(check),
                 "matched_positive_values_retained": int((frame.loc[frame.used, "tem"] > 0).sum())}
    return frame, audit


def scores(frame, task, fold, models=("tem",)):
    from evaluate_residual_005deg import metric_rows
    used = frame[frame.used]
    if len(used) < 2 or used.observed.var() == 0:
        raise ValueError(f"Insufficient nonconstant observations for {task} fold {fold}")
    rows = metric_rows(used, "heldout", "chamber_month", models=models)
    for row in rows:
        row.update(task=task, fold=fold, n_test=len(frame), n_excluded=len(frame) - len(used),
                   n_year_unavailable=int((frame.status == "year_unavailable").sum()),
                   n_native_tem_missing=int((frame.status == "native_tem_missing").sum()),
                   n_outside_tem_grid=int((frame.status == "outside_tem_grid").sum()),
                   year_min=int(used.year.min()), year_max=int(used.year.max()))
    return rows


def paired_reference(frame, path):
    """Use existing held-out predictions only, and assert identical observations."""
    reference = pd.read_csv(path)
    keys = ["year", "site_year_index", "month"]
    if len(reference) != len(frame):
        raise ValueError(f"Reference test count disagrees: {path}")
    merged = frame.merge(reference[keys + ["latitude", "longitude", "observed", "base", "unet", "used"]],
                         on=keys, how="outer", validate="one_to_one", indicator=True,
                         suffixes=("", "_reference"))
    if not (merged._merge == "both").all():
        raise ValueError(f"Reference test membership disagrees: {path}")
    for name in ("latitude", "longitude"):
        np.testing.assert_allclose(merged[name], merged[f"{name}_reference"], rtol=0, atol=1e-10)
    # Saved CSVs format float32 observations with limited decimal digits.
    np.testing.assert_array_equal(merged.observed.to_numpy().astype(np.float32),
                                  merged.observed_reference.to_numpy().astype(np.float32))
    merged["used"] &= merged.used_reference & np.isfinite(merged[["base", "unet"]]).all(axis=1)
    return merged


def evaluate(args):
    config = load_config(args.config)
    path = (args.tem_path or config["tem_path"]).resolve()
    output = (args.output_dir or config["output_dir"] / "tem_extrapolation").resolve()
    output.mkdir(parents=True, exist_ok=True)
    observations, split_audit = load_observations(args.seed, args.task)
    observations, tem_audit = sample_tem(observations, path)
    # Later standalone TEM-MDM files are not the historical product. Their
    # quarter-degree coordinates and the notebook's manual roll/coordinate
    # replacement do not establish an authoritative inter-product alignment.
    later_sources = []
    for year in sorted(observations.loc[observations.status == "year_unavailable", "year"].unique()):
        later = path.parent / f"TEM-MDM_ERA5_WAD2Mv2_ch4con_{year}.nc"
        if later.exists():
            with netCDF4.Dataset(later) as source:
                later_sources.append({
                    "source": signature([later]), "year": int(year),
                    "description": getattr(source, "description", ""),
                    "variable": "ch4con", "units": getattr(source["ch4con"], "units", ""),
                    "latitude_endpoints": [float(source["latitude"][0]), float(source["latitude"][-1])],
                    "longitude_endpoints": [float(source["longitude"][0]), float(source["longitude"][-1])],
                    "not_merged_reason": "Separate ERA5-WAD2Mv2 output with different coordinate origins and sign convention. TEM-MDM.ipynb experiments use manual array rolls, coordinate replacement and sign reversal; no authoritative cross-product registration is supplied. This comparison uses the same historical TEM source as the global figure."})
    tem_audit["additional_sources_not_merged"] = later_sources
    largest = observations[observations.used].copy()
    largest["squared_error"] = (largest.tem - largest.observed)**2
    largest.nlargest(20, "squared_error").to_csv(output / "largest_errors.csv", index=False)
    tem_audit["matched_value_range"] = [float(largest.tem.min()), float(largest.tem.max())]
    tem_audit["extreme_value_policy"] = "Twenty largest-error records checked against scalar native NetCDF values; retained unchanged in all metrics"
    subsets = []
    if args.task != "spatial":
        subsets.append(("temporal", 0, observations[observations.source_split == "test"].copy()))
    if args.task != "temporal":
        subsets.extend(("spatial", fold, observations[observations.spatial_fold == fold].copy())
                       for fold in range(1, 6))
    rows, paired_rows, paired_frames, reference_audit = [], [], [], []
    for task, fold, frame in subsets:
        stem = f"{task}_fold_{fold}" if task == "spatial" else task
        frame.to_csv(output / f"{stem}_matches.csv", index=False)
        rows.extend(scores(frame, task, fold))
        reference = args.reference_root / f"{task}_005deg"
        if task == "spatial":
            reference /= f"fold_{fold}"
        reference /= "predictions.csv"
        if reference.exists():
            paired = paired_reference(frame, reference)
            paired["task"], paired["fold"] = task, fold
            paired_frames.append(paired)
            paired_rows.extend(scores(paired, task, fold, ("tem", "base", "unet")))
            reference_audit.append({"source": signature([reference]), "exact_test_membership": True,
                                    "n_common": int(paired.used.sum())})
        else:
            reference_audit.append({"unavailable": str(reference)})
    if args.task != "temporal":
        if observations.duplicated(["sequence_index", "month"]).any():
            raise ValueError("Duplicated spatial out-of-fold observations")
        observations.to_csv(output / "spatial_oof_matches.csv", index=False)
        rows.extend(scores(observations, "spatial", "OOF"))
        spatial_pairs = [f for f in paired_frames if f.task.iloc[0] == "spatial"]
        if len(spatial_pairs) == 5:
            paired_rows.extend(scores(pd.concat(spatial_pairs), "spatial", "OOF", ("tem", "base", "unet")))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "tem_metrics.csv", index=False)
    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(output / "common_support_comparison.csv", index=False)
        pd.concat(paired_frames).to_csv(output / "common_support_predictions.csv", index=False)
    fold_metrics = metrics[(metrics.task == "spatial") & (metrics.fold != "OOF")]
    fold_summary = None
    if len(fold_metrics):
        fold_summary = {"model": "tem", "folds": len(fold_metrics),
                        "r2_mean": float(fold_metrics.r2.mean()), "r2_std": float(fold_metrics.r2.std(ddof=1)),
                        "rmse_mean": float(fold_metrics.rmse.mean()), "rmse_std": float(fold_metrics.rmse.std(ddof=1))}
        pd.DataFrame([fold_summary]).to_csv(output / "spatial_five_fold_mean.csv", index=False)
    audit = {"units": UNITS, "split": split_audit, "tem": tem_audit,
             "metrics_definition": "RMSE=sqrt(mean((TEM-observed)^2)); R2=1-SSE/SST using observed mean; one equal-weight sample per finite chamber-month, no day weighting, annual averaging or grid-cell averaging",
             "spatial_summary": "Equal-weight five-fold mean and sample SD (ddof=1); pooled OOF reported separately",
             "reference_checks": reference_audit, "metrics": rows, "five_fold_summary": fold_summary}
    write_json(output / "tem_evaluation_audit.json", audit)
    coverage = observations.groupby(["source_split", "spatial_fold", "year", "status"]).size().rename("n").reset_index()
    coverage.to_csv(output / "coverage_by_year.csv", index=False)
    lines = ["# TEM held-out comparison", "", f"Units: {UNITS}; negative values denote uptake.", "",
             "| Task | Fold | Matched / test | RMSE | R² |", "|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['task']} | {row['fold']} | {row['n']} / {row['n_test']} | {row['rmse']:.6f} | {row['r2']:.6f} |")
    if fold_summary:
        lines += ["", f"Spatial equal-weight five-fold mean ± sample SD: RMSE {fold_summary['rmse_mean']:.6f} ± {fold_summary['rmse_std']:.6f}; R² {fold_summary['r2_mean']:.6f} ± {fold_summary['r2_std']:.6f}."]
    lines += ["", "Temporal uses the saved per-site test split. Spatial uses the actual five ChamberAllDataset test instances (seed 42 by default).",
              "The selected historical TEM file ends in 2020. Later years and native missing grid values are excluded with explicit status in every match table; no replacement years or nearby valid land cells are used.",
              "Nearest supplied native coordinate is selected separately on each axis (maximum 0.25°); exact ties use the first source index. Original coordinate values are retained, without a 0.25° shift.",
              "Observations retain the existing preprocessing (positive observations already clipped to zero); native TEM values are unchanged.",
              "R² is 1 − SSE/SST, not squared correlation. Chamber-months have equal weight, consistent with the existing model evaluation.",
              "For a direct comparison, common_support_comparison.csv recalculates TEM/Base/U-Net scores on the same matched observations using saved holdout predictions; original all-test model scores have broader coverage.",
              "The twenty largest-error records are in largest_errors.csv and are checked directly against native NetCDF scalar values, without clipping. Large negative R² can be driven by extreme TEM values."]
    if later_sources:
        lines += ["", "Later standalone TEM-MDM ERA5-WAD2Mv2 files exist, but use different native coordinate origins and sign conventions. The old notebook applies manual array rolls and coordinate replacement; these files have not been silently merged into the historical TEM benchmark. Their metadata are recorded in tem_evaluation_audit.json."]
    (output / "README.md").write_text("\n".join(lines) + "\n")
    print(metrics.to_string(index=False), flush=True)
    if fold_summary:
        print("Five-fold mean:", fold_summary, flush=True)
    print(f"Results: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("both", "temporal", "spatial"), default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tem-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-root", type=Path, default=ROOT / "code/model_save/residual_unet")
    args = parser.parse_args()
    args.reference_root = args.reference_root.resolve()
    evaluate(args)


if __name__ == "__main__":
    main()
