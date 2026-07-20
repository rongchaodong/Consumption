import argparse
import csv
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "matplotlib"))

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

TIMES_NEW_ROMAN_FILES = (
    Path.home() / ".local" / "share" / "fonts" / "times.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesbd.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesi.ttf",
    Path.home() / ".local" / "share" / "fonts" / "timesbi.ttf",
)


def register_times_new_roman():
    family_name = "Times New Roman"
    for font_path in TIMES_NEW_ROMAN_FILES:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            family_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    return family_name


TIMES_NEW_ROMAN = register_times_new_roman()
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": [TIMES_NEW_ROMAN],
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
REPO_ROOT = PROJECT_ROOT.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import MethaneTNPDataGenerator  # noqa: E402
from PseudoTokenTNP import PseudoTokenTNP, flatten_grid  # noqa: E402


DRIVER_NAMES = [
    "clelev",
    "Clay",
    "Sand",
    "Silt",
    "cltveg",
    "Ph",
    "Bd",
    "vegetation_type_11",
    "climatetype",
    "SOC",
    "ch4_concentration",
    "ko2_concentration",
    "precipitation",
    "solar_radiation",
    "temperature",
    "vapor_pressure",
    "soil_moisture",
]


DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "TNP_all_base_grid32x64_topk50_q10_target_rep1_6675553_1_.desched1" / "TNP_model_all_with_vars_temporal.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "figures" / "PDPs"
DEFAULT_CHAMBER_DIR = REPO_ROOT / "data_processed" / "chamber" / "all"
DEFAULT_TEM_DIR = REPO_ROOT / "data_processed" / "TEM" / "full"


def parse_grid_size(grid_size: str):
    normalized = grid_size.strip().lower()
    if normalized == "full":
        return None
    if "x" in normalized:
        parts = normalized.split("x")
    elif "," in normalized:
        parts = normalized.split(",")
    else:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    if len(parts) != 2:
        raise ValueError(f"Invalid grid size '{grid_size}'. Use HxW, H,W, or full.")
    h, w = (int(part) for part in parts)
    if h <= 0 or w <= 0:
        raise ValueError(f"Grid size must be positive, got '{grid_size}'.")
    return (h, w)


def time_feature_to_year_month(time_val):
    month_total = int(round(float(time_val)))
    year = 1950 + (month_total - 1) // 12
    month = (month_total - 1) % 12
    return year, month


def safe_name(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def font_sizes(base_size):
    return {
        "title": base_size + 1,
        "label": base_size,
        "tick": max(base_size - 1, 1),
        "small_title": base_size,
        "small_label": max(base_size - 2, 1),
        "small_tick": max(base_size - 3, 1),
    }


def parse_feature_selection(selection: str):
    if selection.lower() == "all":
        return list(range(len(DRIVER_NAMES)))

    selected = []
    name_to_idx = {name.lower(): idx for idx, name in enumerate(DRIVER_NAMES)}
    for item in selection.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            idx = int(item)
            if idx < 0 or idx >= len(DRIVER_NAMES):
                raise ValueError(f"Feature index {idx} is outside 0-{len(DRIVER_NAMES) - 1}.")
            selected.append(idx)
        else:
            key = item.lower()
            if key not in name_to_idx:
                raise ValueError(f"Unknown feature '{item}'. Valid names: {', '.join(DRIVER_NAMES)}")
            selected.append(name_to_idx[key])

    if not selected:
        raise ValueError("No PDP features selected.")
    return selected


def build_model(args, device):
    d_x = 17 if args.driver_only else (20 if args.with_env else 3)
    if d_x < 17:
        raise ValueError("PDP over environmental drivers requires --with_env.")

    model = PseudoTokenTNP(
        d_x=d_x,
        d_y=1,
        d_model=args.d_model,
        use_temporal=args.use_temporal,
        driver_aware_search=args.driver,
        top_k=args.topk,
        top_k_neighbor=args.neighbor_k,
        q10_constraint=args.q10,
        target_q10_contraint=args.q10_target,
        enable_ode=args.temporal_update == "ode",
        grid_shape=parse_grid_size(args.grid_size),
        use_spatiotemporal_embedding=not args.driver_only,
    ).to(device)

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the all-data model first, for example:\n"
            "python training.py --model TNP --task all --with_env --use_temporal"
        )
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, d_x, checkpoint_path


def selected_tem_input_vars(args, d_x):
    if args.driver_only:
        return slice(3, 20)
    return slice(0, d_x)


def driver_feature_input_idx(args, feature_idx):
    return feature_idx if args.driver_only else feature_idx + 3


def build_all_data_generator(args, d_x):
    return MethaneTNPDataGenerator(
        samples_per_epoch=max(args.batch_size, 1),
        batch_size=max(args.batch_size, 1),
        chamber_dir=str(Path(args.chamber_dir).expanduser()),
        tem_dir=str(Path(args.tem_dir).expanduser()),
        tem_input_vars=selected_tem_input_vars(args, d_x),
        temporal_task="all",
        year_range=(args.start_year, args.end_year + 1),
    )


def collect_records(gen, max_records, seed):
    valid_mask = (~np.isnan(gen.chamber_x).any(axis=2)) & (~np.isnan(gen.chamber_y))
    chamber_x_for_time = getattr(gen, "chamber_x_raw", gen.chamber_x)
    sids, months = np.where(valid_mask)

    rows = []
    for sid, month in zip(sids, months):
        year, month_from_time = time_feature_to_year_month(chamber_x_for_time[sid, month, 0])
        if month_from_time != month:
            continue
        if gen.year_start <= year < gen.year_end:
            rows.append((int(sid), int(month), int(year)))

    if not rows:
        raise ValueError("No valid chamber records found for PDP.")

    if max_records is not None and max_records > 0 and len(rows) > max_records:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(rows), size=max_records, replace=False))
        rows = [rows[i] for i in keep]

    groups = defaultdict(list)
    for row_idx, (_, month, year) in enumerate(rows):
        groups[(year, month)].append(row_idx)

    record_sids = torch.as_tensor([row[0] for row in rows], dtype=torch.long)
    record_months = torch.as_tensor([row[1] for row in rows], dtype=torch.long)
    return rows, record_sids, record_months, groups, valid_mask


def make_context_cache(gen, valid_mask, use_temporal, device):
    cache = {}
    chamber_x_for_time = getattr(gen, "chamber_x_raw", gen.chamber_x)

    def get_context(year, month):
        key = (year, month) if use_temporal else ("all_years", month)
        if key in cache:
            return cache[key]

        if use_temporal:
            target_time = (year - 1950) * 12 + month + 1
            mask = valid_mask[:, month] & np.isclose(chamber_x_for_time[:, month, 0], target_time)
        else:
            mask = valid_mask[:, month]

        if np.any(mask):
            mask_t = torch.as_tensor(mask, dtype=torch.bool)
            xc_off = gen.chamber_x_normed[mask_t, month, :].unsqueeze(0).to(device)
            yc_off = gen.chamber_y_normed[mask_t, month].unsqueeze(-1).unsqueeze(0).to(device)
        else:
            d_x = gen.chamber_x_normed.shape[-1]
            xc_off = torch.zeros(1, 0, d_x, dtype=torch.float32, device=device)
            yc_off = torch.zeros(1, 0, 1, dtype=torch.float32, device=device)

        cache[key] = (xc_off, yc_off)
        return cache[key]

    return get_context


def make_tem_cache(gen, device):
    cache = {}

    def get_tem(year, month):
        key = (year, month)
        if key in cache:
            return cache[key]
        year_idx = year - gen.year_start
        xc_grid = gen.tem_x_normed[year_idx, :, :, month, :].unsqueeze(0).to(device)
        yc_grid = gen.tem_y_normed[year_idx, :, :, month].unsqueeze(-1).unsqueeze(0).to(device)
        cache[key] = (xc_grid, yc_grid)
        return cache[key]

    return get_tem


def encode_model_x(model, x):
    if hasattr(model, "encode_x"):
        return model.encode_x(x)

    x_encoded = model.x_encoder(x)
    if model.use_spatiotemporal_embedding:
        x_encoded = model.x_encoder_dropout(x_encoded)
    return x_encoded


def encode_context(model, xc_grid, yc_grid, xc_off, yc_off):
    yc_off_aug = torch.cat(
        (yc_off, torch.zeros(yc_off.shape[:-1] + (1,), dtype=yc_off.dtype, device=yc_off.device)),
        dim=-1,
    )

    xc_encoded = encode_model_x(model, xc_off)
    yc_encoded = model.y_encoder(yc_off_aug)

    zc = torch.cat((xc_encoded, yc_encoded), dim=-1)
    zc = model.xy_encoder(zc)

    xc_grid_encoded = encode_model_x(model, xc_grid)
    yc_grid_encoded = model.y_grid_encoder(yc_grid)

    zc_grid = torch.cat((xc_grid_encoded, yc_grid_encoded), dim=-1)
    zc_grid = model.xy_grid_encoder(zc_grid)
    xc_grid_coarse, zc_grid = model.grid_encoder(xc_off, zc, xc_grid, zc_grid)

    zc_grid_flat, unflatten_fn = flatten_grid(zc_grid)
    for layer in model.MHSA_encoder:
        zc_grid_flat = layer(zc_grid_flat)
    zc_grid = unflatten_fn(zc_grid_flat)
    return xc_grid_coarse, zc_grid


def decode_targets(model, xc_grid, zc_grid, xt):
    yt = torch.zeros(xt.shape[:-1] + (1,), dtype=xt.dtype, device=xt.device)
    yt_aug = torch.cat((yt, torch.ones_like(yt)), dim=-1)

    xt_encoded = encode_model_x(model, xt)
    yt_encoded = model.y_encoder(yt_aug)

    zt = torch.cat((xt_encoded, yt_encoded), dim=-1)
    zt = model.xy_encoder(zt)
    if xt.shape[1] > 0:
        zt = model.decoder(xc_grid, zc_grid, xt, zt)
    return model.likehood(model.output_head(zt))


def predict_feature_curve(
    model,
    gen,
    groups,
    base_x,
    feature_input_idx,
    grid_values,
    get_context,
    get_tem,
    batch_size,
    device,
):
    grid_values = np.asarray(grid_values, dtype=np.float32)
    norm_values = (grid_values - gen.chamber_x_mean[feature_input_idx]) / gen.chamber_x_std[feature_input_idx]
    pred_sums = np.zeros(grid_values.shape[0], dtype=np.float64)
    pred_counts = np.zeros(grid_values.shape[0], dtype=np.int64)

    with torch.inference_mode():
        for (year, month), row_indices in groups.items():
            xc_grid, yc_grid = get_tem(year, month)
            xc_off, yc_off = get_context(year, month)
            xc_grid_encoded, zc_grid = encode_context(model, xc_grid, yc_grid, xc_off, yc_off)

            row_indices_t = torch.as_tensor(row_indices, dtype=torch.long)
            xt_base = base_x[row_indices_t]

            for start in range(0, xt_base.shape[0], batch_size):
                xt_chunk = xt_base[start:start + batch_size].to(device)
                chunk_n = xt_chunk.shape[0]
                if chunk_n == 0:
                    continue

                xt = xt_chunk.unsqueeze(0).repeat(grid_values.shape[0], 1, 1)
                xt = xt.reshape(grid_values.shape[0] * chunk_n, xt_chunk.shape[-1])
                value_column = torch.as_tensor(norm_values, dtype=xt.dtype, device=device).repeat_interleave(chunk_n)
                xt[:, feature_input_idx] = value_column
                xt = xt.unsqueeze(0)

                dist = decode_targets(model, xc_grid_encoded, zc_grid, xt)
                pred = dist.loc.squeeze(0).squeeze(-1).detach().cpu().numpy()
                pred = pred.reshape(grid_values.shape[0], chunk_n)
                pred_sums += np.nansum(pred, axis=1)
                pred_counts += np.sum(np.isfinite(pred), axis=1)

    pred_mean_norm = np.divide(
        pred_sums,
        pred_counts,
        out=np.full_like(pred_sums, np.nan, dtype=np.float64),
        where=pred_counts > 0,
    )
    return pred_mean_norm * gen.chamber_y_std + gen.chamber_y_mean


def plot_single_pdp(feature_name, grid_values, mean_predictions, raw_data, output_dir, font_size):
    sizes = font_sizes(font_size)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot(grid_values, mean_predictions, color="#1f77b4", linewidth=2.2)
    finite_raw = raw_data[np.isfinite(raw_data)]
    if finite_raw.size:
        rng = np.random.default_rng(42)
        rug = rng.choice(finite_raw, size=min(600, finite_raw.size), replace=False)
        rug_y = np.nanmin(mean_predictions)
        ax.plot(rug, np.full_like(rug, rug_y), "|", color="black", alpha=0.18, markersize=10)

    ax.set_title(feature_name, fontsize=sizes["title"])
    ax.set_xlabel(feature_name, fontsize=sizes["label"])
    ax.set_ylabel("Predicted CH4 flux (mg m-2 day-1)", fontsize=sizes["label"])
    ax.tick_params(axis="both", labelsize=sizes["tick"])
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.7)
    fig.tight_layout()

    path = output_dir / f"pdp_{safe_name(feature_name)}.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def plot_summary(curves, output_dir, font_size):
    sizes = font_sizes(font_size)
    n_features = len(curves)
    ncols = 5
    nrows = math.ceil(n_features / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)

    for ax, (feature_name, grid_values, mean_predictions, _) in zip(axes, curves):
        ax.plot(grid_values, mean_predictions, color="#1f77b4", linewidth=1.9)
        ax.set_title(feature_name, fontsize=sizes["small_title"])
        ax.set_xlabel(feature_name, fontsize=sizes["small_label"])
        ax.set_ylabel("Predicted CH4", fontsize=sizes["small_label"])
        ax.tick_params(axis="both", labelsize=sizes["small_tick"])
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.65)

    for ax in axes[n_features:]:
        ax.axis("off")

    fig.tight_layout()
    path = output_dir / "pdp_summary.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return path


def write_curves_csv(curves, output_dir):
    path = output_dir / "pdp_curves.csv"
    with path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["feature", "raw_value", "mean_prediction_mg_m2_day"])
        for feature_name, grid_values, mean_predictions, _ in curves:
            for x_val, y_val in zip(grid_values, mean_predictions):
                writer.writerow([feature_name, x_val, y_val])
    return path


def run(args):
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, d_x, checkpoint_path = build_model(args, device)
    gen = build_all_data_generator(args, d_x)

    rows, record_sids, record_months, groups, valid_mask = collect_records(
        gen, args.max_records, args.seed
    )
    base_x = gen.chamber_x_normed[record_sids, record_months, :]
    get_context = make_context_cache(gen, valid_mask, args.use_temporal, device)
    get_tem = make_tem_cache(gen, device)

    feature_indices = parse_feature_selection(args.features)
    curves = []
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"PDP records: {len(rows)} valid station-month samples")
    print(f"Output directory: {output_dir}")
    if args.use_temporal:
        print("PDP uses single-month context encoding; temporal state rollout is used in extrapolation.py.")

    for feature_idx in feature_indices:
        feature_name = DRIVER_NAMES[feature_idx]
        feature_input_idx = driver_feature_input_idx(args, feature_idx)
        raw_data = gen.chamber_x[record_sids.numpy(), record_months.numpy(), feature_input_idx]
        finite_raw = raw_data[np.isfinite(raw_data)]
        if finite_raw.size == 0:
            print(f"Skipping {feature_name}: no finite raw values.")
            continue

        lower, upper = np.nanpercentile(finite_raw, [args.lower_percentile, args.upper_percentile])
        if np.isclose(lower, upper):
            grid_values = np.array([lower], dtype=float)
        else:
            grid_values = np.linspace(lower, upper, args.num_grid_points)

        print(f"Generating PDP for {feature_name} ({len(grid_values)} grid values)...")
        mean_predictions = predict_feature_curve(
            model=model,
            gen=gen,
            groups=groups,
            base_x=base_x,
            feature_input_idx=feature_input_idx,
            grid_values=grid_values,
            get_context=get_context,
            get_tem=get_tem,
            batch_size=args.batch_size,
            device=device,
        )
        mean_predictions = np.asarray(mean_predictions, dtype=float)
        plot_single_pdp(feature_name, grid_values, mean_predictions, raw_data, output_dir, args.font_size)
        curves.append((feature_name, grid_values, mean_predictions, raw_data))

    if not curves:
        raise ValueError("No PDP curves were generated.")

    summary_path = plot_summary(curves, output_dir, args.font_size)
    csv_path = write_curves_csv(curves, output_dir)
    print(f"Saved PDP summary: {summary_path}")
    print(f"Saved PDP curves: {csv_path}")


def build_parser():
    parser = argparse.ArgumentParser(description="Partial dependence plots for all-data PseudoTokenTNP.")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--chamber_dir", type=str, default=str(DEFAULT_CHAMBER_DIR))
    parser.add_argument("--tem_dir", type=str, default=str(DEFAULT_TEM_DIR))
    parser.add_argument("--start_year", type=int, default=1979)
    parser.add_argument("--end_year", type=int, default=2025)
    parser.add_argument("--features", type=str, default="all", help="Comma-separated driver names/indices, or 'all'.")
    parser.add_argument("--num_grid_points", type=int, default=41)
    parser.add_argument("--lower_percentile", type=float, default=0.0)
    parser.add_argument("--upper_percentile", type=float, default=100.0)
    parser.add_argument("--max_records", type=int, default=2000, help="Subsample valid station-month records for speed; <=0 uses all.")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--font_size", type=float, default=11.0, help="Base font size for PDF figures.")

    parser.add_argument("--with_env", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--driver_only", action="store_true", help="Use only the 17 environmental drivers as model inputs.")
    parser.add_argument("--use_temporal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--q10", "--q10_grid", dest="q10", action="store_true")
    parser.add_argument("--q10_target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--neighbor_k", type=int, default=1)
    parser.add_argument("--grid_size", type=str, default="32x64")
    parser.add_argument("--temporal_update", choices=("ode", "gru"), default="ode")
    parser.add_argument("--d_model", type=int, default=128)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
