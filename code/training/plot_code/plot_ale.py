"""Explain the selected 15-driver, 12-month BiLSTM with first-order ALE.

Each finite chamber monthly label is one equally weighted target. A monthly
feature changes only at the target month; static features change in all 12
months. Predictions are read at the target month and converted with that month's
normalization. Continuous ALE uses empirical quantile bins and local endpoint
differences, centered over actual sample values. Nominal categories use 1-D MDS
of other drivers' conditional distributions and pool both endpoint populations
for adjacent transitions (ALEPlot: https://github.com/cran/ALEPlot).
The flux-scale version adds the same mean unmodified prediction to each curve;
it is a first-order response plus a baseline, not a conditional mean or full
prediction. Precipitation associations use shared quantile bins of observed and
unmodified predicted flux. All arrays remain in memory; only PDFs are written.
"""
import hashlib
import json
from pathlib import Path

from common import ROOT, UNITS as FLUX_UNITS, configure_style
from config import BASE_CHECKPOINT, Config, DRIVER_NAMES
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

CATEGORICAL_DRIVERS = {'cltveg', 'vegetation_type_11', 'climatetype'}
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
FLUX = r'CH$_4$ flux (mg CH$_4$ m$^{-2}$ day$^{-1}$; negative = uptake)'
PRECIP = r'Precipitation (mm month$^{-1}$)'
OBS_COLOR, PRED_COLOR = '#2166ac', '#b2182b'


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


@torch.inference_mode()
def predict_targets(model, inputs, rows, months, stats, device, batch_size,
                    feature=None, values=None, static=False):
    """Return physical flux for each paired sequence/target month, without mutation."""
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
        # y normalization is month-specific, exactly as during training.
        std = torch.as_tensor(stats['y_std'], device=device)[target_months]
        mean = torch.as_tensor(stats['y_mean'], device=device)[target_months]
        predictions.append((normalized * std + mean).cpu().numpy())
    result = np.concatenate(predictions).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model prediction')
    return result


def continuous_ale(values, predict, bins):
    edges, membership, counts = quantile_bins(values, bins)
    if len(edges) == 1:
        return dict(grid=edges, effect=np.zeros(1), counts=counts, membership=membership)
    difference = predict(edges[membership + 1]) - predict(edges[membership])
    local = np.bincount(membership, weights=difference) / counts
    accumulated = np.r_[0., np.cumsum(local)]
    effect = accumulated - np.interp(values, edges, accumulated).mean()
    np.testing.assert_allclose(np.interp(values, edges, effect).mean(), 0, atol=1e-12)
    return dict(grid=edges, effect=effect, counts=counts, membership=membership)


def category_order(raw, feature, keep):
    """ALEPlot similarity ordering: conditional ECDF/relative-frequency distances."""
    codes = np.unique(raw[:, feature])
    groups = [raw[:, feature] == code for code in codes]
    distance = np.zeros((len(codes), len(codes)))
    for other in keep:
        if other == feature:
            continue
        values = raw[:, other]
        if DRIVER_NAMES[other] in CATEGORICAL_DRIVERS:
            levels = np.unique(values)
            distributions = np.array([[(values[group] == level).mean()
                                       for level in levels] for group in groups])
            distance += np.abs(distributions[:, None] - distributions[None, :]).sum(axis=2) / 2
        else:
            grid = np.unique(np.quantile(values, np.linspace(0, 1, 100)))
            distributions = np.array([np.searchsorted(np.sort(values[group]), grid,
                                                       side='right') / group.sum()
                                      for group in groups])
            distance += np.abs(distributions[:, None] - distributions[None, :]).max(axis=2)
    center = np.eye(len(codes)) - np.ones((len(codes), len(codes))) / len(codes)
    eigenvalues, eigenvectors = np.linalg.eigh(-0.5 * center @ distance ** 2 @ center)
    coordinates = eigenvectors[:, -1] * np.sqrt(max(eigenvalues[-1], 0))
    if coordinates[np.argmax(np.abs(coordinates))] < 0:
        coordinates = -coordinates
    return codes[np.argsort(coordinates, kind='stable')]


def categorical_ale(raw, feature, keep, predict):
    codes = category_order(raw, feature, keep)
    values = raw[:, feature]
    counts = np.array([(values == code).sum() for code in codes])
    local = []
    for lower, upper in zip(codes[:-1], codes[1:]):
        selected = np.flatnonzero((values == lower) | (values == upper))
        # Each transition averages both endpoint populations, as in ALEPlot.
        local.append((predict(np.full(len(selected), upper), selected)
                      - predict(np.full(len(selected), lower), selected)).mean())
    effect = np.r_[0., np.cumsum(local)]
    effect -= np.average(effect, weights=counts)
    np.testing.assert_allclose(np.average(effect, weights=counts), 0, atol=1e-12)
    return dict(grid=codes, effect=effect, counts=counts)


def association(precipitation, observed, predicted, edges, selected=None):
    if selected is None:
        selected = np.ones(len(precipitation), dtype=bool)
    membership = np.searchsorted(edges[1:-1], precipitation[selected], side='left')
    counts = np.bincount(membership, minlength=len(edges) - 1)
    means = []
    for values in (precipitation, observed, predicted):
        total = np.bincount(membership, weights=values[selected], minlength=len(counts))
        means.append(np.divide(total, counts, out=np.full(len(counts), np.nan), where=counts > 0))
    assert counts.sum() == selected.sum()
    return dict(x=means[0], observed=means[1], predicted=means[2], counts=counts, edges=edges)


def save_pdf(fig, name, metadata, output):
    fig.savefig(output / name, bbox_inches='tight', pad_inches=0.12,
                metadata={'Title': name.removesuffix('.pdf'), 'Subject': json.dumps(metadata, ensure_ascii=False)})
    plt.close(fig)
    print(f'Saved {output / name}', flush=True)
    return output / name


def overview(curves, raw, keep, names, label, metadata, output, baseline=None):
    reference = 0. if baseline is None else baseline
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 13.0))
    for panel, feature in enumerate(keep):
        ax = axes.flat[panel]
        curve = curves[feature]
        categorical = DRIVER_NAMES[feature] in CATEGORICAL_DRIVERS
        ax.axhline(reference, color='0.45', linewidth=0.8, linestyle='--')
        if categorical:
            positions = np.arange(len(curve['grid']))
            bars = ax.bar(positions, curve['effect'], bottom=reference,
                          color=OBS_COLOR, width=0.72, alpha=0.85)
            for bar, count in zip(bars, curve['counts']):
                if count < 30:
                    bar.set_hatch('///')
                    bar.set_edgecolor('0.25')
                    bar.set_facecolor('0.82')
            ax.set_xticks(positions, labels=[f'{int(code)}' for code in curve['grid']],
                          rotation=90 if len(positions) > 8 else 0, fontsize=9)
            ax.vlines(positions, 0.025, 0.025 + 0.1 * curve['counts'] / curve['counts'].max(),
                      transform=ax.get_xaxis_transform(), color='0.45', linewidth=2)
            ax.set_xlabel('Category code (similarity order)', fontsize=10)
        else:
            scale = SCALES.get(feature, 1.)
            ax.plot(curve['grid'] * scale, curve['effect'] + reference, color=OBS_COLOR,
                    linewidth=1.8, marker='o', markersize=2.5)
            rug = np.random.default_rng(42).choice(raw[:, feature],
                                                   min(700, len(raw)), replace=False)
            ax.plot(rug * scale, np.full(len(rug), 0.035), '|', color='black', alpha=0.12,
                    transform=ax.get_xaxis_transform(), markersize=7, markeredgewidth=0.5)
            ax.set_xlabel(f'{DRIVER_LABELS[feature]} ({UNITS[feature]})', fontsize=10)
            ax.ticklabel_format(style='sci', axis='x', scilimits=(-3, 4), useMathText=True)
        ax.set_title(f'({chr(97 + panel)}) {names[panel]}', fontsize=15)
        ax.tick_params(axis='y', labelsize=10)
        ax.grid(axis='y', linestyle=':', alpha=0.3)
        ax.set_box_aspect(1)
    ax = axes.flat[-1]
    ax.axis('off')
    bin_count = max(len(curves[j]['counts']) for j in keep
                    if DRIVER_NAMES[j] not in CATEGORICAL_DRIVERS)
    baseline_note = ('' if baseline is None else
                     f'\n\nMean prediction: {baseline:.3f}\nDashed line: shared baseline')
    ax.text(0.03, 0.88, f'{label}\n\n{len(raw):,} observed months\nUp to {bin_count} quantile bins'
            + baseline_note +
            '\n\nMonthly: target month only\nStatic: all 12 months'
            '\n\nGrey marks: sample distribution\nCategories: data similarity order'
            '\nOriginal class codes retained\nHatched categories: n < 30',
            va='top', fontsize=11, linespacing=1.5 if baseline is None else 1.25)
    if baseline is None:
        title = 'Accumulated local effects of all 15 drivers'
        ylabel = r'Centered ALE (mg CH$_4$ m$^{-2}$ day$^{-1}$; negative = more uptake)'
        footnote = ('First-order model responses on chamber observations; no causal interpretation. '
                    'Ph, Bd and SOC displayed in physical units.')
        name = 'ale_all_drivers.pdf'
    else:
        title = 'ALE responses on the CH$_4$ flux scale: all 15 drivers'
        ylabel = r'Baseline-shifted ALE flux (mg CH$_4$ m$^{-2}$ day$^{-1}$; negative = uptake)'
        footnote = (f'Flux-scale ALE = centered ALE + mean predicted flux ({baseline:.3f} mg CH₄ m⁻² day⁻¹). '
                    'Dashed line: shared baseline.\nFirst-order ALE response with a baseline; '
                    'not a conditional mean or a full model prediction. No causal interpretation.')
        name = 'ale_all_drivers_flux_scale.pdf'
        metadata = {**metadata, 'flux_scale_baseline': baseline,
                    'flux_scale_definition': 'Centered ALE + mean prediction over finite chamber labels; not a conditional mean or full model prediction'}
    fig.suptitle(title, fontsize=20, y=0.995)
    fig.supylabel(ylabel, x=0.008, fontsize=14)
    fig.text(0.52, 0.009, footnote, ha='center', fontsize=11)
    fig.tight_layout(rect=(0.035, 0.03, 1, 0.97), h_pad=2, w_pad=1.5)
    return save_pdf(fig, name, metadata, output)


def association_panel(ax, count_ax, curve, title, limits):
    ax.plot(curve['x'], curve['observed'], 'o-', color=OBS_COLOR, linewidth=1.9,
            markersize=4, markerfacecolor='white', label='Observed mean flux')
    ax.plot(curve['x'], curve['predicted'], 's-', color=PRED_COLOR, linewidth=1.9,
            markersize=3.5, markerfacecolor='white', label='Predicted mean flux')
    dense = curve['counts'] >= 30
    ax.scatter(curve['x'][dense], curve['observed'][dense], s=16, color=OBS_COLOR, zorder=3)
    ax.scatter(curve['x'][dense], curve['predicted'][dense], s=12, color=PRED_COLOR, marker='s', zorder=3)
    ax.axhline(0, color='0.6', linestyle='--', linewidth=0.8)
    ax.set_title(title, fontsize=14)
    ax.grid(alpha=0.25, linestyle=':')
    present = curve['counts'] > 0
    x = curve['x'][present]
    gaps = np.diff(x)
    widths = (0.8 * np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
              if len(gaps) else np.array([max(abs(x[0]) * .05, 1.)]))
    if len(gaps):
        widths = np.minimum(widths, 2 * np.median(gaps))
    count_ax.bar(x, curve['counts'][present], width=widths,
                 color='0.68', edgecolor='white', linewidth=0.3)
    count_ax.set_ylabel('Count', fontsize=10)
    count_ax.set_xlabel(PRECIP, fontsize=12)
    count_ax.set_xlim(*limits)
    count_ax.grid(axis='y', alpha=0.2, linestyle=':')
    ax.tick_params(labelbottom=False)


def plot_associations(overall, grouped, label, metadata, output):
    # Curves and count bars share bin-mean coordinates; the full tail is retained.
    maximum = max(np.nanmax(curve['x']) for _, curve in grouped + [('Overall', overall)])
    limits = (0, maximum * 1.08)
    fig, (ax, count_ax) = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True,
                                      gridspec_kw={'height_ratios': [3.4, 1], 'hspace': 0.08})
    association_panel(ax, count_ax, overall, 'Observed vs. predicted precipitation association', limits)
    ax.set_ylabel(FLUX, fontsize=12)
    ax.legend(frameon=False, loc='best')
    ax.text(0.98, 0.04, f'{label}\nAll {overall["counts"].sum():,} observed months; '
            f'{len(overall["counts"])} quantile bins', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=10)
    fig.text(0.5, 0.015, 'Observed association vs. model fitted association; not an independent causal effect.\n'
             'Points and count bars are at bin mean precipitation; all observations retained.\n'
             f'Full precipitation range: {overall["edges"][0]:.2f}–{overall["edges"][-1]:.1f} mm/month; all-data training fit.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.16)
    paths = [save_pdf(fig, 'precip_observed_vs_predicted_response.pdf', metadata, output)]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), sharex=True, sharey='row',
                             gridspec_kw={'height_ratios': [3.4, 1], 'hspace': 0.08})
    for column, (title, curve) in enumerate(grouped):
        association_panel(axes[0, column], axes[1, column], curve, title, limits)
    axes[0, 0].set_ylabel(FLUX, fontsize=11)
    for ax in axes[1, 1:]:
        ax.set_ylabel('')
    handles = [Line2D([], [], color=OBS_COLOR, marker='o', label='Observed mean flux'),
               Line2D([], [], color=PRED_COLOR, marker='s', label='Predicted mean flux')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(f'Precipitation association by soil moisture tertile | {label}', fontsize=17, y=1.0)
    fig.text(0.5, 0.015, 'Global soil moisture tertiles; shared precipitation bins; points are bin means. '
             'Grey bars: counts at bin mean precipitation.\nOpen symbols: n < 30. '
             'All observations retained. Observed vs. fitted association; all-data training fit, '
             'not an independent causal effect.', ha='center', fontsize=10)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.82, bottom=0.17, wspace=0.17)
    paths.append(save_pdf(fig, 'precip_observed_vs_predicted_by_soil_moisture.pdf', metadata, output))
    return paths


def checkpoint_identity(checkpoint):
    """Reject incomplete retraining or metadata from a different checkpoint."""
    checkpoint = Path(checkpoint).resolve()
    training = json.loads(checkpoint.with_suffix('.json').read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if training['status'] != 'complete' or training['checkpoint_sha256'] != digest:
        raise ValueError('ALE requires a completed checkpoint with matching training metadata')
    if (training['input_size'] != 15 or training['driver_names'] != DRIVER_NAMES
            or training['sequence_length'] != 12 or not training['bidirectional']):
        raise ValueError('ALE requires the selected 15-driver, 12-month BiLSTM')
    return training, digest


@torch.inference_mode()
def generate_figures(model, dataset, stats, device, config, checkpoint):
    """Compute first-order ALE and observed/predicted associations on valid labels."""
    checkpoint = Path(checkpoint).resolve()
    training, digest = checkpoint_identity(checkpoint)
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.unicode_minus': False})
    output = Path(config['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    bins = config.get('ale_bins', 20)
    batch_size = config.get('ale_batch_size', 64)
    original = dataset.x_data[:, :, 3:].numpy()
    if original.shape[1:] != (12, len(DRIVER_NAMES)) or not np.isfinite(original).all():
        raise ValueError('ALE requires finite 12-month, 15-driver inputs')
    np.testing.assert_array_equal(original[:, :, :10], np.repeat(original[:, :1, :10], 12, axis=1))
    rows, months = np.nonzero(np.isfinite(dataset.y_data.numpy()))
    raw = original[rows, months].astype(np.float64)
    observed = dataset.y_data.numpy()[rows, months].astype(np.float64)
    inputs = torch.stack([dataset[index][0] for index in range(len(dataset))])
    model.eval().requires_grad_(False)

    def predict(values=None, selected=None, feature=None):
        selected = np.arange(len(rows)) if selected is None else selected
        return predict_targets(model, inputs, rows[selected], months[selected], stats,
                               device, batch_size, feature, values,
                               static=feature is not None and feature < 10)

    predicted = predict()
    keep = list(range(len(DRIVER_NAMES)))
    curves = {}
    for feature, name in enumerate(DRIVER_NAMES):
        def changed(values, selected=None):
            return predict(values, selected, feature)
        curve = (categorical_ale(raw, feature, keep, changed)
                 if name in CATEGORICAL_DRIVERS else continuous_ale(raw[:, feature], changed, bins))
        curves[feature] = curve
        print(f'ALE {name}: {len(curve["counts"])} bins/categories; n={len(rows)}', flush=True)
    label = f'Seed {training["seed"]}, epoch {training["epochs"]}, 12-month BiLSTM'
    metadata = dict(
        checkpoints=dict(base_checkpoint=str(checkpoint), base_checkpoint_sha256=digest),
        seed=training['seed'], epoch=training['epochs'], sequence_length=12,
        bidirectional=True, drivers=DRIVER_NAMES, site_years=len(dataset), observed_months=len(rows),
        units=FLUX_UNITS, ale_bins=bins, label_mask=True,
        intervention='Monthly: target month only; static: all 12 months; target-month prediction',
        centering='Empirical mean of linearly interpolated effects; category-count weighted for nominal features',
        categorical_order='1D MDS of other target-month drivers: KS / total variation',
        evaluation='All-data training fit; not independent validation or causal effects',
    )
    baseline = float(predicted.mean())
    paths = [overview(curves, raw, keep, DRIVER_NAMES, label, metadata, output),
             overview(curves, raw, keep, DRIVER_NAMES, label, metadata, output, baseline=baseline)]
    precipitation = DRIVER_NAMES.index('PREC')
    moisture = DRIVER_NAMES.index('SM')
    edges, _, _ = quantile_bins(raw[:, precipitation], bins)
    overall = association(raw[:, precipitation], observed, predicted, edges)
    tertiles = np.quantile(raw[:, moisture], [1/3, 2/3])
    moisture_groups = np.searchsorted(tertiles, raw[:, moisture], side='left')
    grouped = []
    for group, name in enumerate(('Low', 'Medium', 'High')):
        selected = moisture_groups == group
        curve = association(raw[:, precipitation], observed, predicted, edges, selected)
        interval = (f'SM ≤ {tertiles[0]:.3f}' if group == 0 else
                    f'{tertiles[0]:.3f} < SM ≤ {tertiles[1]:.3f}' if group == 1 else
                    f'SM > {tertiles[1]:.3f}')
        grouped.append((f'{name} soil moisture (n = {selected.sum():,})\n{interval} m³ m⁻³', curve))
    paths.extend(plot_associations(overall, grouped, label, metadata, output))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    return paths


def plot_figure(config):
    """Plot directly from the selected checkpoint and current chamber NPYs."""
    from alpha_earth import Base_LSTM
    from train_base_ale import load_dataset

    defaults = Config()
    torch.set_num_threads(defaults.num_threads)
    device = config.get('device', 'auto')
    defaults.device = (defaults.device if device == 'auto' else torch.device(device))
    checkpoint = Path(config.get('ale_base_checkpoint', BASE_CHECKPOINT)).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    _, digest = checkpoint_identity(checkpoint)
    dataset, stats = load_dataset(defaults, checkpoint.with_suffix('.normalization.npz'))
    model = Base_LSTM(defaults).to(defaults.device)
    model.load_state_dict(torch.load(checkpoint, map_location=defaults.device, weights_only=True))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    configure_style(config.get('font_dir'))
    plt.rcParams.update({'pdf.fonttype': 42, 'axes.unicode_minus': False})
    return generate_figures(model, dataset, stats, defaults.device, config, checkpoint)


if __name__ == '__main__':
    from plot_figures import single_main
    single_main('ale')
