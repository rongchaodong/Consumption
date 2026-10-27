"""Summarize checked annual methane postprocessing products."""

import csv
import json

from upland_postprocessing import PROCESSED_DIR, RAW_DIR, UPLAND_PATH


def main():
    rows = []
    for year in range(1979, 2026):
        report = json.loads((PROCESSED_DIR / f"upland_postprocessing_{year}.json").read_text())
        if not report["passed_numerical_checks"]:
            raise RuntimeError(f"Failed numerical checks: {year}")
        for filename, product in report["products"].items():
            if not product["raw_sha256_verified_unchanged"] or not all(product["checks"].values()):
                raise RuntimeError(f"Failed product checks: {filename}")
            if (PROCESSED_DIR / filename).stat().st_size != product["output_bytes"]:
                raise RuntimeError(f"Output file size changed: {filename}")
            full, common, processed = (product[k] for k in ("raw_full", "raw_common_valid", "processed"))
            counts = product["counts"]
            fraction = product["upland_fraction_all_valid"]
            rows.append(dict(
                year=year, upland_mask_year=report["upland_mask_year"], filename=filename,
                raw_valid_cells=full["count"], common_valid_cells=common["count"],
                processed_valid_cells=processed["count"],
                raw_full_net_tg_year=full["net_flux_tg_year"],
                raw_common_net_tg_year=common["net_flux_tg_year"],
                processed_net_tg_year=processed["net_flux_tg_year"],
                raw_common_uptake_tg_year=common["uptake_tg_year"],
                processed_uptake_tg_year=processed["uptake_tg_year"],
                uptake_reduction_percent_common_valid=product["uptake_reduction_percent_common_valid"],
                coverage_loss_percent_raw_cells=product["coverage_loss_percent_raw_cells"],
                raw_valid_without_source=counts["raw_valid_without_source"],
                raw_valid_excluded_with_source=counts["raw_valid_excluded_with_source"],
                uptake_in_cells_lacking_fraction_tg_year=product["uptake_in_cells_lacking_fraction_tg_year"],
                fraction_min=fraction["min"], fraction_max=fraction["max"], fraction_mean=fraction["mean"],
                fraction_lt1_cells=counts["fraction_lt1_cells"], fraction_lt05_cells=counts["fraction_lt05_cells"],
                output_bytes=product["output_bytes"], processing_seconds=report["processing_seconds"],
            ))
    csv_path = PROCESSED_DIR / "upland_postprocessing_1979_2025_summary.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    total_bytes = sum(row["output_bytes"] for row in rows)
    lines = [
        f"Raw predictions: `{RAW_DIR}`; preserved and SHA256 verified unchanged.",
        f"Fraction source: `{UPLAND_PATH}`.",
        f"Processed predictions: `{PROCESSED_DIR}`; {len(rows)} flux GeoTIFFs, 1979-2025.",
        f"GeoTIFF total: {total_bytes:,} bytes ({total_bytes / 1024**3:.3f} GiB).",
        "Formula: raw flux times continuous upland_fraction. valid_fraction is diagnostic only; no thresholds.",
        "Masks: pre-2000 uses2000;2000-2022 uses corresponding year;post-2022 uses2022; no interpolation.",
        "Grid:3600x7200, EPSG:4326, exact native methane centers and bounds, lat89.975 to-89.975, lon-179.975 to179.975. No reprojection or resampling.",
        "Classes:0 upland;180-187 non-upland;188 and255 excluded. Fraction is conditioned on valid non-ocean/known source pixels, so partial coastal ocean coverage does not itself reduce UF. Pure ocean, uncovered regions and any other all-invalid fraction cells remain NaN.",
        "NaNs: preserved, without filling0 or1. Raw-valid cells without fraction are removed from processed support and reported separately from attenuation on common valid cells.",
        "Units:mg CH4 m-2 day-1, negative=uptake. Budget uses the original spherical-area method, radius6371000m and365days. Uptake totals integrate negative flux magnitudes; net flux includes positive emissions. Reduction compares matched valid support; it excludes coverage loss.",
        "Numerical checks: exact grid, lossless output equals direct multiplication for every cell, no increased pixel absolute flux, raw invalid preserved and raw SHA256 unchanged. 2020 global/native regional visual review retained. Gate/residual diagnostics are preserved in the raw directory.",
    ]
    overview = "\n\n".join(lines)
    review2020 = json.loads((PROCESSED_DIR / "upland_postprocessing_2020.json").read_text())
    product2020 = review2020["products"]["Global_CH4_Map_lstm_alphaearth_unet_2020_005deg_ynorm.tif"]
    lines = [
        "2020 final UNet global statistics (flux in mg CH4 m-2 day-1):",
        "",
        "| Product/support | Finite cells | Min | Max | Mean | Std | Net Tg/yr |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in [("Raw/full", "raw_full"), ("Raw/common valid", "raw_common_valid"), ("Processed", "processed")]:
        stats = product2020[key]
        lines.append(f"| {label} | {stats['count']:,} | {stats['min']:.6f} | {stats['max']:.6f} | "
                     f"{stats['mean']:.6f} | {stats['std']:.6f} | {stats['net_flux_tg_year']:.6f} |")
    fraction = product2020["upland_fraction_all_valid"]
    counts = product2020["counts"]
    lines.extend([
        "",
        f"2020 UF: min={fraction['min']}, max={fraction['max']}, mean={fraction['mean']:.8f} on {fraction['count']:,} finite cells; "
        f"{counts['fraction_lt1_cells']:,} cells below 1 and {counts['fraction_lt05_cells']:,} below 0.5; {counts['fraction_nan_cells']:,} NaNs globally.",
        f"2020 common-valid negative uptake reduction: {product2020['uptake_reduction_percent_common_valid']:.6f}%. "
        f"Raw-valid coverage loss: {product2020['coverage_loss_percent_raw_cells']:.6f}% ({counts['raw_valid_without_fraction']:,} cells): "
        f"{counts['raw_valid_without_source']:,} without source and {counts['raw_valid_excluded_with_source']:,} excluded within source. "
        f"Uptake in those missing-fraction cells: {product2020['uptake_in_cells_lacking_fraction_tg_year']:.6f} Tg/yr, reported separately.",
        "",
        "| Year | GWL year | Common cells | Missing fraction | Raw common net Tg/yr | Processed net Tg/yr | Uptake reduction % | Processing seconds (base+UNet) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        if "alphaearth_unet" in row["filename"]:
            lines.append(f"| {row['year']} | {row['upland_mask_year']} | {row['common_valid_cells']:,} | "
                         f"{row['raw_valid_cells'] - row['common_valid_cells']:,} | "
                         f"{row['raw_common_net_tg_year']:.6f} | {row['processed_net_tg_year']:.6f} | "
                         f"{row['uptake_reduction_percent_common_valid']:.4f} | {row['processing_seconds']:.2f} |")
    (PROCESSED_DIR / "upland_postprocessing_report.md").write_text(overview + "\n\n" + "\n".join(lines) + "\n")
    print(f"Full range passed: {len(rows)} files, {total_bytes:,} bytes; {csv_path}", flush=True)


if __name__ == "__main__":
    main()
