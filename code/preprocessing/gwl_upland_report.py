"""Validate the combined output in chunks and report annual timings/classes."""

import json

import netCDF4
import numpy as np

from gwl_upland_005deg import DATA, REFERENCE, grid


def main():
    base = DATA / "upland_005deg"
    output = base / "GWL_FCS30D_upland_fraction_2000_2022_005deg.nc"
    g = grid(REFERENCE)
    rows = []
    for year in range(2000, 2023):
        timing = json.loads((base / f"timing_{year}.json").read_text())
        qa = json.loads((base / f"qa_{year}.json").read_text())
        if not qa["passed_automatic_checks"]:
            raise RuntimeError(f"Failed QA: {year}")
        stamp = json.loads((DATA / f"raw/GWL_FCS30_{year}.zip.verified.json").read_text())
        download_seconds = stamp.get("download_verification_seconds_this_run", timing["download_or_wait_seconds"])
        rows.append((year, timing, qa, download_seconds))

    with netCDF4.Dataset(output) as combined:
        combined.set_auto_mask(False)
        if (not np.array_equal(combined["lat"][:], g["lat"])
                or not np.array_equal(combined["lon"][:], g["lon"])
                or not np.array_equal(combined["year"][:], np.arange(2000, 2023))):
            raise RuntimeError("Combined-file coordinates differ from reference")
        for axis in ("lat", "lon"):
            expected = np.column_stack([g[axis + "_edges"][:-1], g[axis + "_edges"][1:]])
            if not np.array_equal(combined[axis + "_bounds"][:], expected):
                raise RuntimeError(f"Combined-file {axis} bounds differ from reference")
        shape = (23, g["height"], g["width"])
        for name in ("upland_fraction", "valid_fraction", "unknown_count", "source_count"):
            if combined[name].shape != shape:
                raise RuntimeError(f"Unexpected combined-file shape: {name}")
        for i, (year, timing, _, _) in enumerate(rows):
            unknown_total = 0
            with netCDF4.Dataset(base / f"GWL_FCS30D_upland_fraction_{year}_005deg.nc") as annual:
                annual.set_auto_mask(False)
                if (not np.array_equal(annual["lat"][:], g["lat"])
                        or not np.array_equal(annual["lon"][:], g["lon"])):
                    raise RuntimeError(f"Annual-file coordinates differ from reference: {year}")
                for r in range(0, g["height"], 100):
                    sl = np.s_[0, r:r + 100, :]
                    u = annual["upland_count"][sl]
                    v = annual["valid_count"][sl]
                    s = annual["source_count"][sl]
                    for name, numerator, denominator in [("upland_fraction", u, v), ("valid_fraction", v, s)]:
                        a = combined[name][i, r:r + 100, :]
                        finite = np.isfinite(a)
                        if np.any((a[finite] < 0) | (a[finite] > 1)):
                            raise RuntimeError(f"Invalid {name} range in combined file: {year}")
                        expected = np.full(a.shape, np.nan, dtype=np.float32)
                        np.divide(numerator, denominator, out=expected, where=denominator > 0)
                        if (not np.array_equal(a, annual[name][sl], equal_nan=True)
                                or not np.array_equal(a, expected, equal_nan=True)):
                            raise RuntimeError(f"Combined/annual/count mismatch for {name}: {year}")
                    unknown = combined["unknown_count"][i, r:r + 100, :]
                    if not np.array_equal(unknown, annual["unknown_count"][sl]):
                        raise RuntimeError(f"Combined/annual unknown_count mismatch: {year}")
                    if not np.array_equal(combined['source_count'][i,r:r+100,:],s):
                        raise RuntimeError(f'Combined/annual source_count mismatch: {year}')
                    ocean = annual["ocean_count"][sl]
                    if (np.any(u > v) or np.any(v > s)
                            or np.any(v.astype(np.uint64) + ocean + unknown > s)):
                        raise RuntimeError(f"Inconsistent annual counts: {year}")
                    unknown_total += int(unknown.sum(dtype=np.uint64))
            if unknown_total != timing["unknown_pixel_count"] or unknown_total != timing["classes"].get("188", 0):
                raise RuntimeError(f"188 histogram/count mismatch: {year}")

    lines = [
        f"Final file: `{output}`",
        f"Size: {output.stat().st_size:,} bytes ({output.stat().st_size / 1024**2:.2f} MiB)",
        f"Shape: year x lat x lon = 23 x {g['height']} x {g['width']}; years 2000-2022.",
        "Combined variables: upland_fraction, valid_fraction, source_count and unknown_count (raw class-188 native pixel count). Annual files also retain upland_count, valid_count and ocean_count.",
        "Reference coordinates and cell bounds come directly from the existing methane GeoTIFF; exact latitude/longitude/bounds equality and combined/annual/count consistency verified in 100-row chunks.",
        "Source classes: 0 non-wetland; 180 permanent water; 181 swamp; 182 marsh; 183 flooded flat; 184 saline; 185 mangrove; 186 salt marsh; 187 tidal flat; 255 ocean. Class 188 is undocumented and is treated as unknown, not assigned a wetland meaning.",
        "User-approved mapping: 0 contributes to upland_count and valid_count; 180-187 contribute only to valid_count; 188 and 255 are excluded from both counts. Source invalid masks/nodata are also excluded. Other undefined source-valid classes stop processing.",
        "upland_fraction = upland_count / valid_count; valid_count == 0 gives NaN. valid_fraction = valid_count / source_count, where source_count includes every observed native pixel position, including 188, 255 and source-masked/nodata pixels; source_count == 0 gives NaN. Pure-ocean cells therefore have NaN upland_fraction and zero valid_fraction.",
        "Aggregation assigns native pixel centers to reference cell boundaries and clips nominal tile overhang. Counts use equal native pixel weight. Both grids are EPSG:4326; no reprojection, interpolation or categorical resampling occurs. Original geographic spacing is 0.00026949458523585647 degrees, nominally 30 m.",
        "Each year's ZIP inventory retains actual tile count, CRS, native resolution, shape and nodata/mask metadata. Raw class histograms retain all observed source positions, so annual 188 presence remains visible even if masked.",
        "2020 numerical QA, global and regional maps, coverage diagnostics and independent native-pixel sample checks are retained alongside the data.",
        "",
        "| Year | Tiles | Download/verify min | Processing wall min | Count wall min | Annual MiB | 188 pixels | Cells with 188 | Max 188/source % | Methane cells without source | Methane cells excluded within source | Total methane cells lacking valid GWL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for year, t, q, seconds in rows:
        lines.append(f"| {year} | {t['tile_count']} | {seconds / 60:.2f} | {t['wall_seconds_this_run'] / 60:.2f} | {t['aggregation_wall_seconds'] / 60:.2f} | {t['output_bytes'] / 1024**2:.2f} | {t['unknown_pixel_count']:,} | {t['unknown_target_cells']:,} | {100 * t['unknown_max_fraction']:.6f} | {q['methane_valid_without_source']:,} | {q['methane_valid_excluded_only_cells']:,} | {q['methane_valid_without_gwl']:,} |")
    lines.extend([
        "",
        "Download/verify timing is the recorded archive-verification execution, including bytes downloaded in that execution. Interrupted earlier attempts are not reconstructed. Processing wall time is the recorded process invocation and includes its own download/check phase; concurrent download/processing times should not be added as elapsed campaign time. Resumed caches retain original tile compute timings.",
        "Coverage limitation: absent tiles and areas beyond source coverage remain NaN. valid_fraction quantifies excluded pixels within observed source coverage; it does not fill missing tiles or estimate missing source area. Report methane cells outside source coverage separately from cells losing all valid pixels to ocean/unknown/nodata exclusions.",
        "The operational class-0 non-wetland definition includes urban land, rock, snow and ice. Coastal cells may have high upland_fraction with low valid_fraction because ocean pixels are excluded under the approved policy.",
    ])
    qa2020=rows[20][2]
    if qa2020.get('source_artifacts_outside_methane_support'):
        lines.append('2020 visual review found original source class-0 offshore blocks at105-110 E/10-15 S and a southern strip at75-65 W/59-60 S. These were verified to overlap zero finite methane predictions in every2000-2022 year. The requested class mapping is preserved; these source artifacts are documented, rather than silently relabeled.')
    if qa2020.get('Mukhrino_neighborhood_upland_fraction') is not None:
        lines.append(f"Mukhrino illustrates source heterogeneity: the published northeast-edge station cell has about0.694 upland fraction, the western neighboring cell about0.090, and the inspected peatland neighborhood {qa2020['Mukhrino_neighborhood_upland_fraction']:.6f}. Output counts match original pixels; a wetland station point does not establish that its entire0.05-degree cell is wetland.")
    report = base / "processing_report.md"
    report.write_text("\n\n".join(lines[:11]) + "\n\n" + "\n".join(lines[11:]) + "\n")
    print(f"Final combined-file validation passed; report: {report}")


if __name__ == "__main__":
    main()
