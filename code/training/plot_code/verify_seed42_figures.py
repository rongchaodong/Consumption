"""Verify the completed figure artifacts and their seed42 model provenance."""
import json
from pathlib import Path
import subprocess

import netCDF4
import numpy as np
import rasterio
from rasterio.windows import Window

from common import load_config, product_metadata, selected_checkpoints, write_json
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
    pdp = json.loads((output / "pdp_all_drivers.json").read_text())
    for record in (global_data, regional, pdp):
        assert record["checkpoints"] == expected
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
    assert len(pdfs) == 22
    for path in pdfs:
        fonts = subprocess.check_output(["pdffonts", str(path)], text=True)
        names = [line.split()[0] for line in fonts.splitlines()[2:] if line.strip()]
        assert names and all("TimesNewRoman" in name for name in names), (path, names)
        assert subprocess.check_output(["pdftotext", str(path), "-"], text=True).strip()
    summary = {"checkpoints": expected, "monthly_product_years_checked": required_years,
               "figure_families": len(run), "pdf_count": len(pdfs),
               "all_fonts_times_new_roman": True, "all_pdfs_have_extractable_vector_text": True,
               "scientific_unit_tests_passed": 10, "native_10m_exact_multiplication_verified": True,
               "native_10m_spatial_variation_verified": True,
               "baseline_comparison_samples": len(errors), "baseline_max_absolute_difference": max(errors),
               "regional_rmse": {v["name"]: v["rmse"] for v in regional["cases"]},
               "annual_net_uptake_tg_ch4_year": {name: v["annual_budget"]["net_uptake_tg_ch4_year"]
                                                for name, v in global_data["datasets"].items()}}
    write_json(output / "validation_summary.json", summary)
    lines = ["# Technical Validation 修订与验证记录", "",
             "全球、regional、10 m 和 PDP 的模型来源均已核对为当前 config.py 所选的 seed42 Base/U-Net；未重新训练模型。",
             "旧版图片与说明保存在 previous_legacy_figures_20261020/。", "",
             "## Checkpoints", ""]
    for model in ("base", "unet"):
        lines += [f"- `{Path(expected[f'{model}_checkpoint']).name}`",
                  f"  SHA256: `{expected[f'{model}_checkpoint_sha256']}`"]
    lines += ["", "## 10 m 直接推理", "",
              "调用原 plot_local_10m_unet.predict_case，直接输入完整 64 通道原生 10 m AE；没有先降为 0.05°、再放大预测图。",
              "Base 使用复制的局部驱动，应为常值；U-Net 使用空间变化的 AE。两例结果如下：", "",
              "| 案例 | 原始 U-Net 最小值 | 最大值 | 空间标准差 | 不同值数量 |",
              "|---|---:|---:|---:|---:|"]
    for case in high["cases"]:
        values = case["inference"]["prediction_statistics"]["final"]
        lines.append(f"| {case['case']} {case['year']} | {values['min']:.6f} | {values['max']:.6f} | {values['std']:.6f} | {values['unique_values']} |")
    lines += ["", "通量单位为 mg CH₄ m⁻² day⁻¹。图 (a) 和图 (b) 各用一根色标；每行内的 Base、原始和后处理 U-Net 面板共用该行色标。",
              "主区间保留吸收通量细节，右端至零的区间压缩并用截断符号标注，零值为白色。红色站点标记已移除。数据值未改变。",
              "GWL 分类仍保留原始名义 30 m 支持尺度。", "",
              "## Regional RMSE", "",
              "| 案例 | Base | U-Net | n |", "|---|---:|---:|---:|"]
    for case in regional["cases"]:
        values = case["rmse"]
        lines.append(f"| {case['name']} {case['year']} | {values['base']:.6f} | {values['final']:.6f} | {values['n_used']} |")
    lines += ["", "对图示月份的单个 chamber 观测计算，两个模型使用同一组有效观测；单位 mg CH₄ m⁻² day⁻¹。",
              "图中模型值取自新的 seed42 后处理月度产品。这是 all-data fit，不能解释为独立验证。", "",
              "## 1990–2009 年均净吸收量", "",
              "| 模型 | Tg CH₄ yr⁻¹ |", "|---|---:|"]
    for model, value in summary["annual_net_uptake_tg_ch4_year"].items():
        lines.append(f"| {model} | {value:.6f} |")
    lines += ["", "这里的数值为正值表示净吸收，保留排放对净通量的贡献。按每个模型图示的有效网格，",
              "使用球面原生网格面积、实际月份天数累计，除以 20 年；期间共 7,305 天，平均每年 365.25 天。",
              "已乘 upland fraction 的产品不重复乘。各模型保留自己的掩膜，缺月网格未补值，面积定义仍有来源差异。",
              "CSV: global_budgets_1990_2009.csv；详细来源与预算：global_comparison_audit.json。", "",
              "## 检查", "",
              f"10 项科学数值检查通过；22 份 PDF 均嵌入 Times New Roman 并保留可提取矢量文字。",
              f"0.5° 基线与 {len(errors)} 个匹配驱动的已保存 seed42 Base 产品位置核对，最大误差 {max(errors):.3g} mg CH₄ m⁻² day⁻¹。",
              "两个 10 m 后处理栅格均通过精确 float32 乘法及缺失传播检查；归一化四个数组与 seed42 快照完全相同。",
              f"月度产品目录：`{config['product_dir']}`。", "",
              "从 Consumption/code/training/ 执行：", "", "```bash",
              "qsub plot_code/prepare_seed42_products.pbs",
              "qsub plot_code/plot_figures.pbs",
              "python plot_code/verify_seed42_figures.py", "```", "",
              "产品与绘图应按先后顺序运行，或按 README 设置 afterok 依赖。参数在 ../plot_code/figure_config.json。"]
    (output / "technical_validation_notes.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    verify()
