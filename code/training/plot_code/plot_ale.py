"""ALE for the selected 15-driver, 12-month BiLSTM and its residual U-Net.

Only the 12 continuous drivers are plotted; the three categorical inputs remain
unchanged. Each finite chamber month has equal weight. Monthly interventions
change the target month only; static interventions change all twelve months.

For a paired comparison, the target 0.5-degree parent receives that chamber's
annual input sequence (including observed TAIR). Other parents retain cached
ERA5 inputs. Both endpoints recompute the Base sequence and update BOTH the Base
map and U-Net driver map inside the valid target parent. The full 256x256 training
window, its padding/ownership and AlphaEarth background are retained: GroupNorm
makes cropping or changing the entire window a different experiment. Outputs
are sampled at the original chamber pixels, in raw physical flux before upland
multiplication. Duplicate input contexts reuse inference, not observation weights.

ALE uses observed quantile bins, local endpoint differences and empirical
interpolation centering. The flux-scale version adds each model's own mean
unmodified prediction; it is not a conditional mean or complete prediction.
Only the two final PDFs are written; no response arrays or spatial caches.
"""
import hashlib
import json
from pathlib import Path

from common import ROOT, UNITS as FLUX_UNITS, configure_style
from config import BASE_CHECKPOINT, UNET_CHECKPOINT, Config, DRIVER_NAMES
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

CATEGORICAL_DRIVERS = {'cltveg', 'vegetation_type_11', 'climatetype'}
PLOTTED_FEATURES = [j for j, name in enumerate(DRIVER_NAMES) if name not in CATEGORICAL_DRIVERS]
DRIVER_LABELS = [
    'Elevation', 'Clay', 'Sand', 'Silt', 'cltveg', 'pH', 'Bulk density',
    'Vegetation type 11', 'Climate type', 'Soil organic carbon', 'Precipitation',
    'Solar radiation', 'Temperature', 'Vapor pressure', 'Soil moisture',
]
SCALES = {5: .1, 6: .01, 9: .1}
UNITS = {
    0: 'm', 1: r'g kg$^{-1}$', 2: r'g kg$^{-1}$', 3: r'g kg$^{-1}$',
    5: 'pH', 6: r'g cm$^{-3}$', 9: r'g kg$^{-1}$',
    10: r'mm month$^{-1}$', 11: r'W m$^{-2}$', 12: '°C',
    13: 'hPa', 14: r'm$^3$ m$^{-3}$',
}
MODEL_LABELS = {'base': 'Base BiLSTM', 'unet': 'Base + U-Net'}
MODEL_COLORS = {'base': '#2166ac', 'unet': '#b2182b'}


def quantile_bins(values, bins=20, min_count=40):
    """Observed quantile edges; merge sparse/empty intervals without dropping data."""
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1),
                                  method='inverted_cdf')).astype(np.float64)
    if len(edges) == 1:
        return edges, np.zeros(len(values), dtype=int), np.array([len(values)])
    while True:
        membership = np.searchsorted(edges[1:-1], values, side='left')
        counts = np.bincount(membership, minlength=len(edges) - 1)
        if counts.min() >= min_count or len(edges) == 2:
            return edges, membership, counts
        sparse = int(np.argmin(counts))
        edges = np.delete(edges, min(sparse + 1, len(edges) - 2))


def center_ale(values, difference, edges, membership, counts):
    if len(edges) == 1:
        effect = np.zeros(1)
    else:
        local = np.bincount(membership, weights=difference) / counts
        accumulated = np.r_[0., np.cumsum(local)]
        effect = accumulated - np.interp(values, edges, accumulated).mean()
        np.testing.assert_allclose(np.interp(values, edges, effect).mean(), 0, atol=1e-11)
    return dict(grid=edges, effect=effect, counts=counts, membership=membership)


@torch.inference_mode()
def predict_targets(model, inputs, rows, months, stats, device, batch_size,
                    feature=None, values=None, static=False):
    """Physical Base flux for paired sequences/months; used before U-Net training."""
    predictions = []
    for start in range(0, len(rows), batch_size):
        stop = start + batch_size
        target_months = torch.as_tensor(months[start:stop], device=device)
        batch = inputs[rows[start:stop]].to(device).clone()
        positions = torch.arange(len(batch), device=device)
        if feature is not None:
            changed = (values[start:stop] - stats['x_mean'][feature]) / stats['x_std'][feature]
            changed = torch.as_tensor(changed, dtype=batch.dtype, device=device)
            if static:
                batch[:, :, feature] = changed[:, None]
            else:
                batch[positions, target_months, feature] = changed
        normalized = model(batch)[1][positions, target_months]
        std = torch.as_tensor(stats['y_std'], device=device)[target_months]
        mean = torch.as_tensor(stats['y_mean'], device=device)[target_months]
        predictions.append((normalized * std + mean).cpu().numpy())
    result = np.concatenate(predictions).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model prediction')
    return result


def continuous_ale(values, predict, bins):
    edges, membership, counts = quantile_bins(values, bins)
    difference = (np.zeros(len(values)) if len(edges) == 1 else
                  predict(edges[membership + 1]) - predict(edges[membership]))
    return center_ale(values, difference, edges, membership, counts)


@torch.inference_mode()
def predict_parent_targets(model, unet, drivers, background_base, alphaearth,
                           parent, sequence, changes, rows, cols):
    """Normalized [endpoint, site, Base/final] flux, with untouched spatial context.

    Changes contain (feature or None, target month, normalized endpoint value).
    Input tensors stay unchanged. The sequence replaces the target parent for
    both models, including the unmodified prediction used for the flux baseline.
    """
    months = torch.tensor([month for _, month, _ in changes], device=sequence.device)
    sequences = sequence[None].expand(len(changes), -1, -1).clone()
    for i, (feature, month, value) in enumerate(changes):
        if feature is not None:
            if feature < 10:
                sequences[i, :, feature] = value
            else:
                sequences[i, month, feature] = value
    positions = torch.arange(len(changes), device=sequence.device)
    base_values = model(sequences)[1][positions, months]
    base_maps = background_base[months].clone()
    driver_maps = drivers[months].clone()
    base_maps[:, 0, parent] = base_values[:, None]
    driver_maps[:, :, parent] = sequences[positions, months, :, None]
    final = unet(base_maps, driver_maps,
                 alphaearth[None].expand(len(changes), -1, -1, -1))[0]
    base_at_sites = base_values[:, None].expand(-1, len(rows))
    return torch.stack([base_at_sites, final[:, 0, rows, cols]], dim=-1)


@torch.inference_mode()
def paired_ale(model, unet, dataset, stats, config, device, inputs, raw, rows, months):
    """Stream original annual tiles; accumulate endpoints without saving arrays."""
    from train_residual_downscaler import ResidualTileDataset, base_lstm_for_tiles

    bins = config.get('ale_bins', 20)
    plans = {j: quantile_bins(raw[:, j], bins) for j in PLOTTED_FEATURES}
    differences = {j: np.zeros((len(rows), 2), dtype=np.float64) for j in PLOTTED_FEATURES}
    predictions = np.full((len(rows), 2), np.nan, dtype=np.float64)
    targets = np.full((len(dataset), 12), -1, dtype=int)
    targets[rows, months] = np.arange(len(rows))
    years = np.array([year for _, year in dataset.samples])
    original = dataset.x_data[:, :, 3:].numpy()
    batch_size = config.get('ale_unet_batch_size', 4)
    for year in np.unique(years):
        indices = np.flatnonzero(years == year)
        tiles = ResidualTileDataset(int(year), normalization=stats, data_dir=config['driver_dir'])
        with np.load(tiles.data_dir / f'chamber_{year}.npz') as source:
            # The cache preserves the same train-then-test order within each year.
            np.testing.assert_array_equal(source['latitude'].astype(np.float32),
                                          dataset.x_data[indices, 0, 1].numpy())
            np.testing.assert_array_equal(source['longitude'].astype(np.float32),
                                          dataset.x_data[indices, 0, 2].numpy())
            np.testing.assert_array_equal(source['labels'], dataset.y_data[indices].numpy())
        for tile_index, (row0, col0) in enumerate(tiles.origins):
            item = tiles[tile_index]
            drivers = item['drivers'].to(device)
            valid = item['valid'].to(device)
            alphaearth = item['alphaearth'].to(device)
            parent_ids = item['parent_id'].numpy()
            background_base = base_lstm_for_tiles(model, drivers[None])[0]
            background_base = background_base.masked_fill(~valid[None, None], 0)
            inside = np.flatnonzero(tiles.site_mask(row0, col0))
            groups = {}
            for site in inside:
                sequence_index = indices[site]
                r, c = tiles.site_rows[site] - row0, tiles.site_cols[site] - col0
                if not bool(valid[r, c]):
                    raise ValueError(f'ALE chamber pixel lacks valid drivers/AE: {year}, site {site}')
                key = (int(parent_ids[r, c]), original[sequence_index].tobytes())
                groups.setdefault(key, []).append(site)
            for (parent_id, _), sites in groups.items():
                source_rows = indices[sites]
                pixel_rows = torch.as_tensor(tiles.site_rows[sites] - row0, dtype=torch.long, device=device)
                pixel_cols = torch.as_tensor(tiles.site_cols[sites] - col0, dtype=torch.long, device=device)
                parent = (item['parent_id'].to(device) == parent_id) & valid
                observed_months = np.flatnonzero((targets[source_rows] >= 0).any(axis=0))
                representative = source_rows[0]
                sequence = inputs[representative].to(device)
                # Each specification is (feature, sign, month, physical endpoint).
                specifications = [(None, 0, int(m), None) for m in observed_months]
                for feature, (edges, _, _) in plans.items():
                    if len(edges) == 1:
                        continue
                    for month in observed_months:
                        value = original[representative, month, feature]
                        membership = np.searchsorted(edges[1:-1], value, side='left')
                        specifications.extend([(feature, -1, int(month), edges[membership]),
                                               (feature, 1, int(month), edges[membership + 1])])
                for start in range(0, len(specifications), batch_size):
                    part = specifications[start:start + batch_size]
                    changes = [(feature, month, None if feature is None else
                                float((value - stats['x_mean'][feature]) / stats['x_std'][feature]))
                               for feature, _, month, value in part]
                    result = predict_parent_targets(
                        model, unet, drivers, background_base, alphaearth, parent,
                        sequence, changes, pixel_rows, pixel_cols).cpu().numpy().astype(np.float64)
                    for i, (feature, sign, month, _) in enumerate(part):
                        selected = targets[source_rows, month] >= 0
                        target = targets[source_rows[selected], month]
                        # Convert endpoint differences with the TARGET month's scale.
                        physical = result[i, selected] * stats['y_std'][month] + stats['y_mean'][month]
                        if feature is None:
                            predictions[target] = physical
                        else:
                            differences[feature][target] += sign * physical
            print(f'ALE {year}: tile {tile_index + 1}/{len(tiles)}; '
                  f'{len(groups)} input contexts; {np.isfinite(predictions[:, 0]).sum()}/{len(rows)} months',
                  flush=True)
    if not np.isfinite(predictions).all():
        raise ValueError('Paired ALE did not cover every finite chamber observation')
    curves = {j: {name: center_ale(raw[:, j], differences[j][:, k], *plans[j])
                  for k, name in enumerate(('base', 'unet'))} for j in PLOTTED_FEATURES}
    return curves, dict(zip(('base', 'unet'), predictions.mean(axis=0)))


def save_pdf(fig, name, metadata, output):
    fig.savefig(output / name, bbox_inches='tight', pad_inches=0.12,
                metadata={'Title': name.removesuffix('.pdf'), 'Subject': json.dumps(metadata, ensure_ascii=False)})
    plt.close(fig)
    print(f'Saved {output / name}', flush=True)
    return output / name


def overview(curves, raw, label, metadata, output, baselines=None):
    models = list(curves[PLOTTED_FEATURES[0]])
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 10.3))
    for panel, feature in enumerate(PLOTTED_FEATURES):
        ax = axes.flat[panel]
        if baselines is None:
            ax.axhline(0, color='0.5', linewidth=0.8, linestyle='--')
        for model in models:
            curve = curves[feature][model]
            reference = 0. if baselines is None else baselines[model]
            if baselines is not None:
                ax.axhline(reference, color=MODEL_COLORS[model], linewidth=0.8, linestyle=':', alpha=.6)
            ax.plot(curve['grid'] * SCALES.get(feature, 1.), curve['effect'] + reference,
                    color=MODEL_COLORS[model], linewidth=1.8,
                    linestyle='-' if model == 'base' else '--',
                    marker='o' if model == 'base' else 's', markersize=2.5)
        rug = np.random.default_rng(42).choice(raw[:, feature], min(700, len(raw)), replace=False)
        ax.plot(rug * SCALES.get(feature, 1.), np.full(len(rug), 0.035), '|',
                color='black', alpha=0.12, transform=ax.get_xaxis_transform(),
                markersize=7, markeredgewidth=0.5)
        ax.set_xlabel(f'{DRIVER_LABELS[feature]} ({UNITS[feature]})', fontsize=10)
        ax.set_title(f'({chr(97 + panel)}) {DRIVER_NAMES[feature]}', fontsize=15)
        ax.tick_params(labelsize=10)
        ax.ticklabel_format(style='sci', axis='x', scilimits=(-3, 4), useMathText=True)
        ax.grid(axis='y', linestyle=':', alpha=0.3)
    centered = baselines is None
    title = 'Accumulated local effects of 12 continuous drivers'
    ylabel = r'Centered ALE (mg CH$_4$ m$^{-2}$ day$^{-1}$)'
    footnote = 'Curves centered over the same observed months; grey marks show sample distribution.'
    name = 'ale_all_drivers.pdf'
    if not centered:
        title = 'ALE responses on the CH$_4$ flux scale: 12 continuous drivers'
        ylabel = r'Baseline-shifted ALE flux (mg CH$_4$ m$^{-2}$ day$^{-1}$)'
        footnote = 'Centered ALE + each model\'s mean prediction; dotted lines show those means. '
        footnote += '; '.join(f'{MODEL_LABELS[m]}: {baselines[m]:.3f}' for m in models)
        name = 'ale_all_drivers_flux_scale.pdf'
        metadata = {**metadata, 'flux_scale_baselines': baselines,
                    'flux_scale_definition': 'Each centered curve + that model mean; not a conditional mean or full prediction'}
    paired_note = ('AE and full spatial context fixed; target 0.5° parent perturbed. '
                   if 'unet' in models else '')
    footnote += '\n' + paired_note + 'Monthly: target month only; static: all 12 months. '
    footnote += ('\nNegative centered effects = stronger uptake relative to the mean. '
                 if centered else '\nShifted effects are not conditional means or full predictions; negative = uptake. ')
    footnote += 'Categorical inputs retained. No causal interpretation.'
    fig.suptitle(title, fontsize=20, y=.995)
    fig.legend(handles=[Line2D([], [], color=MODEL_COLORS[m], lw=2,
                               linestyle='-' if m == 'base' else '--',
                               marker='o' if m == 'base' else 's', label=MODEL_LABELS[m])
                        for m in models], loc='upper center', bbox_to_anchor=(.52, .95),
               ncol=len(models), frameon=False, fontsize=12)
    fig.text(.52, .898, f'{label} | {len(raw):,} observed months', ha='center', fontsize=11)
    fig.supylabel(ylabel, x=.008, fontsize=13)
    fig.text(.52, .005, footnote, ha='center', fontsize=10)
    fig.tight_layout(rect=(.035, .07, 1, .89), h_pad=1.8, w_pad=1.5)
    return save_pdf(fig, name, metadata, output)


def checkpoint_identity(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    training = json.loads(checkpoint.with_suffix('.json').read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if training['status'] != 'complete' or training['checkpoint_sha256'] != digest:
        raise ValueError('ALE requires a completed checkpoint with matching training metadata')
    if (training['input_size'] != 15 or training['driver_names'] != DRIVER_NAMES
            or training['sequence_length'] != 12 or not training['bidirectional']):
        raise ValueError('ALE requires the selected 15-driver, 12-month BiLSTM')
    return training, digest


def unet_identity(checkpoint, base_digest):
    metadata = json.loads(Path(checkpoint).with_suffix('.json').read_text())
    if metadata['base_checkpoint_sha256'] != base_digest:
        raise ValueError('U-Net was trained with a different Base checkpoint')
    return metadata, hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()


@torch.inference_mode()
def generate_figures(model, dataset, stats, device, config, checkpoint, unet=None):
    """Base-only after Base training; paired final plots after U-Net training."""
    checkpoint = Path(checkpoint).resolve()
    training, digest = checkpoint_identity(checkpoint)
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.unicode_minus': False})
    original = dataset.x_data[:, :, 3:].numpy()
    np.testing.assert_array_equal(original[:, :, :10], np.repeat(original[:, :1, :10], 12, axis=1))
    rows, months = np.nonzero(np.isfinite(dataset.y_data.numpy()))
    raw = original[rows, months].astype(np.float64)
    inputs = torch.stack([dataset[index][0] for index in range(len(dataset))])
    model.eval().requires_grad_(False)
    checkpoints = dict(base_checkpoint=str(checkpoint), base_checkpoint_sha256=digest)
    if unet is None:
        batch_size = config.get('ale_batch_size', 64)
        def predict(values=None, feature=None):
            return predict_targets(model, inputs, rows, months, stats, device, batch_size,
                                   feature, values, static=feature is not None and feature < 10)
        curves = {j: {'base': continuous_ale(raw[:, j], lambda v, j=j: predict(v, j),
                                            config.get('ale_bins', 20))}
                  for j in PLOTTED_FEATURES}
        baselines = {'base': float(predict().mean())}
    else:
        unet.eval().requires_grad_(False)
        unet_checkpoint = Path(config.get('ale_unet_checkpoint', UNET_CHECKPOINT)).resolve()
        unet_metadata, unet_digest = unet_identity(unet_checkpoint, digest)
        checkpoints.update(unet_checkpoint=str(unet_checkpoint), unet_checkpoint_sha256=unet_digest)
        curves, baselines = paired_ale(model, unet, dataset, stats, config, device, inputs, raw, rows, months)
    models = list(baselines)
    label = f'Seed {training["seed"]}, Base epoch {training["epochs"]}, 12-month BiLSTM'
    if unet is not None:
        label += f', U-Net epoch {unet_metadata["best_epoch"]}'
    metadata = dict(checkpoints=checkpoints, seed=training['seed'], epoch=training['epochs'],
                    sequence_length=12, bidirectional=True, drivers=DRIVER_NAMES,
                    plotted_drivers=[DRIVER_NAMES[j] for j in PLOTTED_FEATURES],
                    plotted_models=models, site_years=len(dataset), observed_months=len(rows),
                    units=FLUX_UNITS, ale_bins=config.get('ale_bins', 20),
                    intervention='Monthly: target month only; static: all 12 months',
                    spatial_intervention='Valid target 0.5-degree parent only, full 256x256 training window; AE and other parents fixed',
                    target_parent_inputs='Chamber annual sequence, including observed TAIR; other parents use cached ERA5',
                    centering='Empirical interpolation mean, separately for each model',
                    postprocessing='none; raw model flux before upland fraction',
                    evaluation='All-data chamber response; not held-out validation or causal effects')
    paths = [overview(curves, raw, label, metadata, output),
             overview(curves, raw, label, metadata, output, baselines)]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    if unet is not None:
        assert hashlib.sha256(unet_checkpoint.read_bytes()).hexdigest() == unet_digest
    return paths


def plot_figure(config):
    from alpha_earth import Base_LSTM
    from train_base_ale import load_dataset
    from train_residual_downscaler import ResidualUNetDownscaler

    settings = Config()
    torch.set_num_threads(settings.num_threads)
    device = config.get('device', 'auto')
    settings.device = settings.device if device == 'auto' else torch.device(device)
    checkpoint = Path(config.get('ale_base_checkpoint', BASE_CHECKPOINT)).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    _, digest = checkpoint_identity(checkpoint)
    dataset, stats = load_dataset(settings, checkpoint.with_suffix('.normalization.npz'))
    model = Base_LSTM(settings).to(settings.device)
    model.load_state_dict(torch.load(checkpoint, map_location=settings.device, weights_only=True))
    unet_checkpoint = Path(config.get('ale_unet_checkpoint', UNET_CHECKPOINT)).resolve()
    _, unet_digest = unet_identity(unet_checkpoint, digest)
    unet = ResidualUNetDownscaler(settings.input_size, settings.alphaearth_channels,
                                settings.residual_hidden, settings.residual_depth).to(settings.device)
    unet.load_state_dict(torch.load(unet_checkpoint, map_location=settings.device, weights_only=True))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    assert hashlib.sha256(unet_checkpoint.read_bytes()).hexdigest() == unet_digest
    configure_style(config.get('font_dir'))
    return generate_figures(model, dataset, stats, settings.device, config, checkpoint, unet)


if __name__ == '__main__':
    from plot_figures import single_main
    single_main('ale')
