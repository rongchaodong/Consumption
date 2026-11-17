"""Verify the completed figure artifacts and their seed42 model provenance."""
import argparse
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
                 'ale_all_drivers_flux_scale.pdf')
    for name in ale_names:
        info = subprocess.check_output(['pdfinfo', str(output / name)], text=True)
        subject = next(line.split(':', 1)[1].strip() for line in info.splitlines()
                       if line.startswith('Subject:'))
        record = json.loads(subject)
        assert record['checkpoints'] == expected
        assert len(record['drivers']) == 15 and record['sequence_length'] == 12
        assert len(record['plotted_drivers']) == 12 and record['plotted_models'] == ['base', 'unet']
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
        with rasterio.open(config["cache_dir"] / f"{prefix}_aridity_fraction.tif") as src:
            aridity = src.read(1)
            assert grid == (src.shape, src.crs, src.transform)
        with rasterio.open(config["cache_dir"] / f"{prefix}_postprocessed.tif") as src:
            processed = src.read(1)
            for key, value in expected.items():
                assert src.tags()[key] == value
        np.testing.assert_array_equal(processed, raw * fraction * aridity)
        np.testing.assert_array_equal(np.isfinite(processed),
                                      np.isfinite(raw) & np.isfinite(fraction) & np.isfinite(aridity))
    for case in regional["cases"]:
        assert case["metadata"]["base"]["postprocessing_formula"] == "none"
        assert case["metadata"]["residual"]["postprocessing_formula"].endswith(" * static_aridity_fraction")
        samples = case["values_at_chambers"]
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


def verify_yearly(years=None, yearly_dir=None, output_dir=None):
    """Check final annual PDFs, visible totals, masks, units and model sources."""
    from plot_yearly_maps import MAPS, read_yearly, annual_uptake

    training = Path(__file__).resolve().parent.parent
    yearly_dir = Path(yearly_dir) if yearly_dir is not None else training / 'figure/cache/yearly'
    output = Path(output_dir) if output_dir is not None else training / 'figure/yearly_maps'
    checkpoints = selected_checkpoints()
    checked = 0
    for year in range(1979, 2026) if years is None else years:
        for name, stem, _, unet, processed in MAPS:
            source = yearly_dir / name.format(year=year)
            values, _, _, tags = read_yearly(source, year, checkpoints, unet, processed)
            total = annual_uptake(year, source, values, tags)
            pdf = output / f'{stem.format(year=year)}.pdf'
            text = ' '.join(subprocess.check_output(['pdftotext', str(pdf), '-'], text=True).split())
            assert f'Annual net uptake: {total:.2f} Tg' in text, pdf
            info = subprocess.check_output(['pdfinfo', str(pdf)], text=True)
            subject = next(line.split(':', 1)[1].strip() for line in info.splitlines()
                           if line.startswith('Subject:'))
            metadata = json.loads(subject)
            assert metadata['checkpoints'] == checkpoints, pdf
            assert metadata['net_uptake_tg_ch4_year'] == total, pdf
            assert not pdf.with_suffix('.png').exists() and not pdf.with_suffix('.json').exists(), pdf
            print(f'PASS {pdf.name}: annual net uptake = {total:.9f} Tg CH4/yr', flush=True)
            checked += 1
    print(f'PASS all {checked} annual PDFs: visible mandatory uptake, latest models, no PNG/JSON sidecars.', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yearly-only', action='store_true')
    parser.add_argument('--years', type=int, nargs='+')
    parser.add_argument('--yearly-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    verify_yearly(args.years, args.yearly_dir, args.output_dir) if args.yearly_only else verify()
