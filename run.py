"""
run.py
──────
Master orchestrator for the CCTV Face Reconstruction pipeline.

Stages:
  1   extract_frames  — video -> face crops
  1.5 cluster_faces   — keep sharpest frame per unique person
  2   enhance         — CLAHE + Real-ESRGAN x4 + GFPGAN + sharpen
  3   quality_check   — PSNR, SSIM, sharpness, brightness, noise
  4   dashboard       — HTML before/after report

Usage:
  python run.py --video input/video.mp4
  python run.py --video input/video.mp4 --skip-extract --skip-cluster
  python run.py --help
"""

import argparse
import logging
import sys
import time
import yaml
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str, overrides: dict) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    for key, value in overrides.items():
        if value is not None:
            keys = key.split(".")
            d    = config
            for k in keys[:-1]:
                d = d.setdefault(k, {})
            d[keys[-1]] = value
    return config


def run_stage(name: str, fn, *args, **kwargs):
    logger.info(f"{'='*12} {name} {'='*12}")
    t0 = time.time()
    try:
        result  = fn(*args, **kwargs)
        elapsed = time.time() - t0
        logger.info(f"{'='*12} Done in {elapsed:.1f}s {'='*12}")
        return result
    except Exception as e:
        logger.error(f"Stage '{name}' failed: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="CCTV Face Reconstruction Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Core
    parser.add_argument("--video",             type=str,   help="Path to input CCTV video")
    parser.add_argument("--config",            type=str,   default="config.yaml")

    # Skip flags
    parser.add_argument("--skip-extract",      action="store_true", help="Skip Stage 1")
    parser.add_argument("--skip-cluster",      action="store_true", help="Skip Stage 1.5")
    parser.add_argument("--skip-enhance",      action="store_true", help="Skip Stage 2")
    parser.add_argument("--skip-qc",           action="store_true", help="Skip Stage 3")
    parser.add_argument("--no-browser",        action="store_true", help="Don't open dashboard")

    # Extraction overrides
    parser.add_argument("--frame-interval",    type=int,   help="Sample every Nth frame")
    parser.add_argument("--min-face-size",     type=int,   help="Min face size in pixels")
    parser.add_argument("--conf-threshold",    type=float, help="Detection confidence 0-1")
    parser.add_argument("--cluster-threshold", type=int,   help="Clustering strictness (default 12)")

    # Enhancement overrides
    parser.add_argument("--sharpen-strength",  type=float, help="Sharpening 0.0-1.0")
    parser.add_argument("--no-clahe",          action="store_true", help="Disable CLAHE")

    # QC overrides
    parser.add_argument("--psnr-min",          type=float)
    parser.add_argument("--ssim-min",          type=float)
    parser.add_argument("--sharpness-min",     type=float)

    args = parser.parse_args()

    if not Path(args.config).exists():
        logger.error(f"Config not found: {args.config}")
        sys.exit(1)

    overrides = {
        "paths.input_video":            args.video,
        "extraction.frame_interval":    args.frame_interval,
        "extraction.min_face_size":     args.min_face_size,
        "extraction.conf_threshold":    args.conf_threshold,
        "extraction.cluster_threshold": args.cluster_threshold,
        "enhancement.sharpen_strength": args.sharpen_strength,
        "quality.psnr_min":             args.psnr_min,
        "quality.ssim_min":             args.ssim_min,
        "quality.sharpness_min":        args.sharpness_min,
    }
    if args.no_browser:
        overrides["dashboard.open_browser"] = False
    if args.no_clahe:
        overrides["enhancement.use_clahe"] = False

    config = load_config(args.config, overrides)

    if not config["paths"].get("input_video"):
        logger.error("No video specified. Use --video path/to/video.mp4")
        sys.exit(1)

    logger.info("=" * 50)
    logger.info("  CCTV Face Reconstruction Pipeline")
    logger.info("=" * 50)
    logger.info(f"  Video  : {config['paths']['input_video']}")
    logger.info(f"  Output : {config['paths']['report_dir']}")
    logger.info("=" * 50)

    from pipeline import extract_frames, cluster_faces, enhance, quality_check, dashboard

    quality_results = []
    total_start     = time.time()

    try:
        # Stage 1 — Extract frames
        if not args.skip_extract:
            face_count = run_stage("Stage 1: Extract frames", extract_frames.run, config)
            if face_count == 0:
                logger.warning(
                    "No faces detected. Try lowering conf_threshold or "
                    "frame_interval in config.yaml"
                )
                sys.exit(0)
        else:
            logger.info("Stage 1 skipped.")

        # Stage 1.5 — Cluster faces
        if not args.skip_cluster:
            kept = run_stage("Stage 1.5: Cluster faces", cluster_faces.run, config)
            if kept == 0:
                logger.warning("No faces after clustering.")
                sys.exit(0)
        else:
            logger.info("Stage 1.5 skipped.")

        # Stage 2 — Enhance
        if not args.skip_enhance:
            run_stage("Stage 2: Enhance faces", enhance.run, config)
        else:
            logger.info("Stage 2 skipped.")

        # Stage 3 — Quality check
        if not args.skip_qc:
            quality_results = run_stage("Stage 3: Quality check", quality_check.run, config)
        else:
            logger.info("Stage 3 skipped.")

        # Stage 4 — Dashboard
        run_stage("Stage 4: Dashboard", dashboard.run, config, quality_results)

    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("Pipeline interrupted.")
        sys.exit(1)

    elapsed = time.time() - total_start
    logger.info(f"Pipeline complete in {elapsed:.1f}s")
    logger.info(f"Dashboard -> output/report/dashboard.html")


if __name__ == "__main__":
    main()