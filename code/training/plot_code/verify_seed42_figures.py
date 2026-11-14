"""Verify the completed figure artifacts and their seed42 model provenance."""
import json
from pathlib import Path
import subprocess

import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window

from common import load_config, product_metadata, selected_checkpoints
from plot_regional_comparison import paired_rmse


def verify():
    config = load_config()
    output = config["output_dir"]
    expected = selected_checkpoints()
    with np.load(config["driver_dir"] / "normalization_all.npz") as canonical, np.load(
            Path(expected["base_checkpoint"]).with_suffix(".normalization.npz")) as snapshot:
        for key in ("x_mean", "x_std", "y_mean", "y_std"):
            np.testing.assert_array_equal(canonical[key], snapshot[key])
    run = json.loads((output / "figure_run_all.json").read_text())
    assert len(run) == 5 and all(v["status"] == "complete" for v in run.values())
    required_years = sorted({*range(config["years"][0], config["years"][1] + 1), 2022})
    for year in required_years:
        product_metadata(config, year, "base")
        product_metadata(config, year)
    global_data = json.loads((output / "global_comparison_1990_2009.json").read_text())
    regional = json.loads((output / "regional_comparison_japan_2004_norway_2022.json").read_text())
    high = json.loads((output / "high_resolution_10m_kilpisjarvi_2018_pallas_2019.json").read_text())
    for record in (global_data, regional):
        assert record["checkpoints"] == expected
    ale_names = ('ale_all_drivers.pdf',
                 'ale_all_drivers_flux_scale.pdf',
                 'precip_observed_vs_predicted_response.pdf',
                 'precip_observed_vs_predicted_by_soil_moisture.pdf')
    for name in ale_names:
        info = subprocess.check_output(['pdfinfo', str(output / name)], text=True)
        subject = next(line.split(':', 1)[1].strip() for line in info.splitlines()
                       if line.startswith('Subject:'))
        record = json.loads(subject)
        assert record['checkpoints'] == {key: value for key, value in expected.items()
                                         if key.startswith('base_')}
        assert len(record['drivers']) == 15 and record['sequence_length'] == 12
        assert record['bidirectional'] and record['epoch'] == 80 and record['seed'] == 42
    for case in high["cases"]:
        assert case["inference"]["identity"]["checkpoints"] == expected
        stats = case["inference"]["prediction_statistics"]["final"]
        assert stats["unique_values"] > 1 and stats["std"] > 0
        assert case["inference"]["ae_median_band_spatial_std"] > 0
        prefix = f"{case['case']}_{case['year']}_july_native_10m"
        with rasterio.open(config["native_10m_dir"] / f"{prefix}_final.tif") as src:
            raw, grid = src.read(1), (src.shape, src.crs, src.transform)
        with rasterio.open(config["cache_dir"] / f"{prefix}_upland_fraction.tif") as src:
            fraction = src.read(1)
            assert grid == (src.shape, src.crs, src.transform)
        with rasterio.open(config["cache_dir"] / f"{prefix}_postprocessed.tif") as src:
            processed = src.read(1)
            for key, value in expected.items():
                assert src.tags()[key] == value
        np.testing.assert_array_equal(processed, raw * fraction)
        np.testing.assert_array_equal(np.isfinite(processed), np.isfinite(raw) & np.isfinite(fraction))
    for case in regional["cases"]:
        samples = case["postprocessed_values_at_chambers"]
        n, rmses = paired_rmse(samples["observed"], samples["base"], samples["final"])
        assert n == case["rmse"]["n_used"]
        np.testing.assert_allclose(rmses, [case["rmse"]["base"], case["rmse"]["final"]])

    # Compare independently evaluated 0.5° Base with native product cells having
    # the same driver/soil-moisture centers and the recorded upland multiplier.
    year = config["years"][0]
    with np.load(config["cache_dir"] / f"lstm_baseline_05deg_{year}.npz") as cached:
        lat, lon, flux = cached["lat"], cached["lon"], cached["flux"]
    indices = np.argwhere(np.isfinite(flux).all(axis=0))[::3000]
    errors = []
    path, tags = product_metadata(config, year, "base")
    with netCDF4.Dataset(config["upland_path"]) as mask, rasterio.open(path) as source:
        mask_index = int(np.flatnonzero(mask["year"][:] == int(tags["upland_mask_year"]))[0])
        for row, col in indices:
            r, c = source.index(float(lon[col]) + 0.001, float(lat[row]) - 0.001)
            if not (0 <= r < source.height and 0 <= c < source.width):
                continue
            uf = mask["upland_fraction"][mask_index, r, c]
            if np.ma.is_masked(uf) or not np.isfinite(uf) or uf <= 0:
                continue
            stored = source.read(window=Window(c, r, 1, 1))[:, 0, 0]
            if np.isfinite(stored).all():
                errors.append(float(np.max(np.abs(stored - flux[:, row, col] * float(uf)))))
    assert errors and max(errors) < 2e-6, errors

    pdfs = [Path(p) for v in run.values() for p in v["outputs"] if p.endswith(".pdf")]
    assert all(output / name in pdfs for name in ale_names)
    for path in pdfs:
        fonts = subprocess.check_output(["pdffonts", str(path)], text=True)
        names = [line.split()[0] for line in fonts.splitlines()[2:] if line.strip()]
        assert names and all("TimesNewRoman" in name for name in names), (path, names)
        assert subprocess.check_output(["pdftotext", str(path), "-"], text=True).strip()
    summary = {"checkpoints": expected, "monthly_product_years_checked": required_years,
               "figure_families": len(run), "pdf_count": len(pdfs),
               "all_fonts_times_new_roman": True, "all_pdfs_have_extractable_vector_text": True,
               "native_10m_exact_multiplication_verified": True,
               "native_10m_spatial_variation_verified": True,
               "baseline_comparison_samples": len(errors), "baseline_max_absolute_difference": max(errors),
               "regional_rmse": {v["name"]: v["rmse"] for v in regional["cases"]},
               "annual_net_uptake_tg_ch4_year": {name: v["annual_budget"]["net_uptake_tg_ch4_year"]
                                                for name, v in global_data["datasets"].items()}}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    verify()
