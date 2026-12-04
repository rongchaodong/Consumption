"""Shared publication style, configuration and small I/O helpers (no inference)."""
from pathlib import Path
import hashlib
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
ROOT = TRAINING.parents[1]
if str(TRAINING) not in sys.path:
    sys.path.insert(0, str(TRAINING))

from plot_chamber_site_distribution import configure_font, cached_coastline

FLUX_LABEL = "CH₄ flux (mg CH₄ m⁻² day⁻¹; negative = uptake)"
UNITS = "mg CH4 m-2 day-1"


def selected_checkpoints():
    """Identify the accepted seed42 model pair by path AND file contents."""
    from config import BASE_CHECKPOINT, UNET_CHECKPOINT
    result = {}
    for name, path in (("base", BASE_CHECKPOINT), ("unet", UNET_CHECKPOINT)):
        path = Path(path).resolve()
        result[f"{name}_checkpoint"] = str(path)
        result[f"{name}_checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def require_selected_checkpoints(tags, final=True):
    from config import BASE_CHECKPOINT, UNET_CHECKPOINT
    expected = {"base_checkpoint": str(BASE_CHECKPOINT.resolve())}
    if final:
        expected["unet_checkpoint"] = str(UNET_CHECKPOINT.resolve())
    for key, value in expected.items():
        if tags.get(key) != value:
            raise ValueError(f"Refusing a different model version: {key}={tags.get(key)!r}; expected {value!r}")
    # A retrained model keeps its filename, so the TIFF must match its contents too.
    for key, value in expected.items():
        digest = hashlib.sha256(Path(value).read_bytes()).hexdigest()
        if tags.get(f"{key}_sha256") != digest:
            raise ValueError(f"Product uses different checkpoint contents: {key}; regenerate the monthly products")


def load_config(path=None, output_dir=None):
    path = Path(path or HERE / "figure_config.json").resolve()
    config = json.loads(path.read_text())
    for key in list(config):
        if key.endswith(("_dir", "_path", "_cache", "_tiles", "_curves")):
            value = Path(config[key]).expanduser()
            config[key] = value if value.is_absolute() else (path.parent / value).resolve()
    if output_dir:
        config["output_dir"] = Path(output_dir).resolve()
        config["cache_dir"] = config["output_dir"] / "cache"
    for key in ("output_dir", "cache_dir"):
        config[key].mkdir(parents=True, exist_ok=True)
    config["config_path"] = path
    return config


def configure_style(font_dir=None):
    font = configure_font(font_dir)
    plt.rcParams.update({
        "axes.titlesize": 11, "legend.fontsize": 9,
        "font.cursive": ["Times New Roman"],
        "figure.titlesize": 12, "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold", "mathtext.cal": "Times New Roman",
        "mathtext.sf": "Times New Roman", "mathtext.tt": "Times New Roman",
        "mathtext.fallback": None,
    })
    return font


def signature(paths):
    return [{"path": str(Path(p).resolve()), "size": Path(p).stat().st_size,
             "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths]


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x: str(x) if isinstance(x, Path) else x.item()) + "\n")
    temp.replace(path)


def save_figure(fig, stem, config, metadata):
    """PDF text stays vector; raster layers opt into rasterization individually."""
    paths = [config["output_dir"] / f"{stem}.{ext}" for ext in ("pdf", "png")]
    for path in paths:
        temporary = path.with_name(f"{path.stem}.part{path.suffix}")
        dpi = config.get("pdf_dpi", 600) if path.suffix == ".pdf" else config["dpi"]
        fig.savefig(temporary, dpi=dpi, bbox_inches="tight", pad_inches=0.05)
        temporary.replace(path)
    plt.close(fig)
    write_json(config["output_dir"] / f"{stem}.json", {**metadata, "outputs": paths})
    print("Saved " + str(paths[0]), flush=True)
    return paths


def flux_cmap():
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad("0.92")
    return cmap


def nonlinear_flux_scale(limits):
    lower, upper = limits
    cmap = flux_cmap()
    cmap.set_over(cmap(1.0))
    norm = PowerNorm(gamma=2, vmin=lower, vmax=upper)
    ticks = lower + (upper - lower) * np.array([0, .5, .75, 1])
    return cmap, norm, ticks


def read_chambers(config, year, month):
    """Use the same yearly NPZ and physical labels as both original local scripts."""
    with np.load(config["driver_dir"] / f"chamber_{year}.npz") as data:
        keep = np.isfinite(data["labels"][:, month - 1])
        return {key: data[key][keep].copy() for key in ("row", "col", "longitude", "latitude")} | {
            "flux": data["labels"][keep, month - 1].copy()}


def cached_basemap(axis, cache_dir, zoom):
    """Read existing OSM tiles only; never download tiles on a compute node."""
    from cartopy.io.img_tiles import OSM
    from shapely.geometry import box

    class CachedOSM(OSM):
        def get_image(self, tile):
            path = Path(cache_dir) / "OpenStreetMap" / ("_".join(map(str, tile)) + ".npy")
            return np.load(path, allow_pickle=False), self.tileextent(tile), "lower"

    provider = CachedOSM(cache=False)
    west, east, south, north = axis.get_extent(provider.crs)
    domain = box(west, south, east, north)
    tiles = list(provider.find_images(domain, zoom))
    missing = [tile for tile in tiles if not (Path(cache_dir) / "OpenStreetMap" /
               ("_".join(map(str, tile)) + ".npy")).exists()]
    if missing:
        raise FileNotFoundError(f"OSM cache missing {len(missing)} tiles at zoom {zoom}: {cache_dir}")
    axis.add_image(provider, zoom)
    axis.text(0.01, 0.01, "© OpenStreetMap contributors", transform=axis.transAxes,
              fontsize=10, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1})


def add_sites(axis, samples, annotate=None):
    import cartopy.crs as ccrs
    crs = ccrs.PlateCarree()
    axis.scatter(samples["longitude"], samples["latitude"], s=14, color="#c62828",
                 edgecolor="white", linewidth=0.25, transform=crs, zorder=8)
    if annotate is not None and len(annotate) <= 10:
        offsets = [(7, 22), (7, 7), (7, -9), (7, -24)]
        for i, (lon, lat, value) in enumerate(zip(samples["longitude"], samples["latitude"], annotate)):
            if not np.isfinite(value):
                continue
            axis.annotate(f"{value:.2f}", (lon, lat), xytext=offsets[i % 4],
                          textcoords="offset points", xycoords=crs._as_mpl_transform(axis),
                          color="#9b1c1c", fontsize=10, zorder=9,
                          bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1},
                          arrowprops={"arrowstyle": "-", "color": "#c62828", "lw": 0.5})


def product_metadata(config, year, model="residual"):
    import rasterio
    from upland_postprocessing import GWL_FORMULA, ARIDITY_FORMULA
    prefix = "005deg_residual" if model == "residual" else "05deg_base"
    path = config["product_dir"] / f"{prefix}_{year}.tif"
    with rasterio.open(path) as src:
        tags = src.tags()
        if (src.count != 12 or src.crs.to_epsg() != 4326 or src.res != (0.05, 0.05)
                or tags.get("year") != str(year) or tags.get("units") != UNITS
                or tags.get("postprocessing_formula") not in (GWL_FORMULA, ARIDITY_FORMULA)
                or tags.get("sign_convention") != "negative denotes uptake; positive denotes emission"):
            raise ValueError(f"Expected the documented monthly upland-adjusted product: {path}")
        for month in range(1, 13):
            if src.tags(month).get("time") != f"{year}-{month:02d}-01":
                raise ValueError(f"Incorrect monthly chronology: {path}, band {month}")
        require_selected_checkpoints(tags, final=model == "residual")
        return path, tags


def postprocess_product(values, source, config, window=None):
    """Complete GWL-only products with static aridity; never apply it twice."""
    import rasterio
    from upland_postprocessing import (GWL_FORMULA, ARIDITY_FORMULA, aridity_metadata,
                                       assert_aridity_alignment, multiply_upland)

    tags = source.tags()
    metadata = aridity_metadata(config["aridity_path"])
    with rasterio.open(config["aridity_path"]) as aridity:
        assert_aridity_alignment(source, aridity)
        if tags["postprocessing_formula"] == ARIDITY_FORMULA:
            for key in ("aridity_fraction_source", "aridity_fraction_sha256"):
                if tags.get(key) != metadata[key]:
                    raise ValueError(f"Monthly product uses a different aridity mask: {key}")
            return values, tags
        if (tags["postprocessing_formula"] != GWL_FORMULA
                or tags.get("aridity_fraction_source", "none") != "none"):
            raise ValueError("Expected a GWL-only product before appending aridity")
        fraction = aridity.read(1, window=window, masked=True).filled(np.nan)
    return multiply_upland(values, fraction), {
        **tags, **metadata, "postprocessing_formula": ARIDITY_FORMULA,
        "aridity_applied_during_plotting": True,
        "nan_policy": "Preserve invalid predictions; missing aridity support gives NaN",
    }
