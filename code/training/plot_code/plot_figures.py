#!/usr/bin/env python3
"""Single entry point for the Technical Validation figures; no training."""
import argparse
import importlib
import traceback

from common import load_config, configure_style, write_json

FIGURES = {
    "chamber": "plot_chamber_site_distribution",
    "global": "plot_global_comparison",
    "regional": "plot_regional_comparison",
    "high-resolution": "plot_high_resolution_10m",
    "ale": "plot_ale",
}


def main(argv=None, default_figure="all"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["all", "baseline", *FIGURES], default=default_figure)
    parser.add_argument("--config", help="JSON paths are relative to the configuration file")
    parser.add_argument("--output-dir")
    parser.add_argument("--font-dir")
    parser.add_argument("--dpi", type=int, help="PNG resolution; default from config (300)")
    parser.add_argument("--pdf-dpi", type=int, help="PDF raster-layer resolution; default from config (600); text stays vector")
    parser.add_argument("--base-checkpoint", help="Base checkpoint for ALE; default is the selected BiLSTM")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--japan-case", choices=["Japan_35N_137p5E", "Japan_43N_142E"])
    parser.add_argument("--without-10m-postprocessing", action="store_true")
    parser.add_argument("--without-basemap", action="store_true", help="Explicit offline plain background")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.output_dir)
    if args.dpi is not None:
        config["dpi"] = args.dpi
    if args.pdf_dpi is not None:
        config["pdf_dpi"] = args.pdf_dpi
    config["device"] = args.device
    if args.base_checkpoint:
        config["ale_base_checkpoint"] = args.base_checkpoint
    config["font_dir"] = args.font_dir
    config["font"] = configure_style(args.font_dir)
    config["without_basemap"] = args.without_basemap
    config["without_10m_postprocessing"] = args.without_10m_postprocessing
    if args.japan_case:
        config["japan_case"] = args.japan_case
    if args.figure == "baseline":
        from prepare_lstm_baseline import prepare_baseline
        prepare_baseline(config)
        return 0
    selected = list(FIGURES) if args.figure == "all" else [args.figure]
    results = {}
    for name in selected:
        print(f"Generating {name}", flush=True)
        try:
            if name == "chamber":
                # Keep the established chamber figure, including its QA and caption.
                import subprocess
                import sys
                from common import HERE
                cmd = [sys.executable, str(HERE / "plot_chamber_site_distribution.py"),
                       "--output-dir", str(config["output_dir"])]
                if args.font_dir:
                    cmd += ["--font-dir", args.font_dir]
                subprocess.run(cmd, check=True)
                paths = [config["output_dir"] / "chamber_site_distribution.pdf"]
            else:
                paths = importlib.import_module(FIGURES[name]).plot_figure(config)
            results[name] = {"status": "complete", "outputs": paths}
        except Exception as error:
            traceback.print_exc()
            results[name] = {"status": "failed", "error": str(error)}
        if args.figure != "ale":
            write_json(config["output_dir"] / f"figure_run_{args.figure}.json", results)
    return int(any(v["status"] == "failed" for v in results.values()))


def single_main(name):
    raise SystemExit(main(default_figure=name))


if __name__ == "__main__":
    raise SystemExit(main())
