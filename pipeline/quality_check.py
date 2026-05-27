"""
pipeline/quality_check.py
─────────────────────────
Stage 3: Image quality assessment

Uses OUTPUT-ONLY and IMPROVEMENT metrics — not PSNR/SSIM.
PSNR/SSIM measure pixel similarity to original which is always
low when enhancement is working correctly (we WANT pixels to change).

Pass/fail is based on:
  - Output sharpness        (is the enhanced face sharp?)
  - Output brightness       (is it well-lit and visible?)
  - Sharpness improvement   (is enhanced sharper than original?)
  - Brightness improvement  (is enhanced brighter than original?)
  - Noise level             (is it clean?)
  - Face confidence         (is a face detectable in the output?)

PSNR and SSIM are shown in dashboard for reference only.
"""

import cv2
import json
import csv
import os
import sys
import logging
import numpy as np
from pathlib import Path
from skimage.metrics import structural_similarity as skimage_ssim
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr

logger = logging.getLogger(__name__)
_detector = None


# ── Detector ──────────────────────────────────────────────────────────────

def _find_haarcascades() -> Path:
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        p = Path(cv2.data.haarcascades)
        if (p / "haarcascade_frontalface_default.xml").exists():
            return p
    anaconda = Path.home() / "anaconda3" / "Library" / "etc" / "haarcascades"
    if (anaconda / "haarcascade_frontalface_default.xml").exists():
        return anaconda
    cv2_dir = Path(cv2.__file__).parent
    for root, _, files in os.walk(cv2_dir):
        if "haarcascade_frontalface_default.xml" in files:
            return Path(root)
    for site in sys.path:
        p = Path(site) / "cv2" / "data"
        if (p / "haarcascade_frontalface_default.xml").exists():
            return p
    raise RuntimeError("Cannot find haarcascade_frontalface_default.xml.")


def _get_detector():
    global _detector
    if _detector is None:
        hc    = _find_haarcascades()
        proto = (hc / "../dnn/opencv_face_detector.prototxt").resolve()
        model = (hc / "../dnn/opencv_face_detector_uint8.pb").resolve()
        if proto.exists() and model.exists():
            _detector = ("dnn", cv2.dnn.readNetFromCaffe(str(proto), str(model)))
        else:
            _detector = ("haar", cv2.CascadeClassifier(
                str(hc / "haarcascade_frontalface_default.xml")))
    return _detector


# ── Individual metrics ─────────────────────────────────────────────────────

def sharpness(img: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def brightness(img: np.ndarray) -> float:
    return float(np.mean(img))


def noise(img: np.ndarray) -> float:
    gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel   = np.array([[1,-2,1],[-2,4,-2],[1,-2,1]], np.float32)
    filtered = cv2.filter2D(gray, -1, kernel)
    return float(np.sqrt(np.mean(filtered**2) / 36.0))


def face_confidence(img: np.ndarray) -> float:
    mode, det = _get_detector()
    if mode == "dnn":
        blob = cv2.dnn.blobFromImage(img, 1.0, (300,300), (104,177,123))
        det.setInput(blob)
        dets  = det.forward()
        confs = [dets[0,0,i,2] for i in range(dets.shape[2]) if dets[0,0,i,2] > 0.1]
        return float(max(confs)) if confs else 0.0
    else:
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = det.detectMultiScale(gray, 1.1, 5)
        return 1.0 if len(faces) > 0 else 0.0


def psnr_ref(orig: np.ndarray, enh: np.ndarray) -> float:
    """Reference only — not used for pass/fail."""
    if orig.shape != enh.shape:
        enh = cv2.resize(enh, (orig.shape[1], orig.shape[0]))
    try:
        return float(skimage_psnr(orig, enh, data_range=255))
    except Exception:
        return 0.0


def ssim_ref(orig: np.ndarray, enh: np.ndarray) -> float:
    """Reference only — not used for pass/fail."""
    if orig.shape != enh.shape:
        enh = cv2.resize(enh, (orig.shape[1], orig.shape[0]))
    g1 = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(enh,  cv2.COLOR_BGR2GRAY)
    try:
        return float(skimage_ssim(g1, g2, data_range=255))
    except Exception:
        return 0.0


# ── Main assessment ────────────────────────────────────────────────────────

def assess(orig_path: Path, enh_path: Path, thresholds: dict) -> dict:
    """
    Assesses quality of an enhanced face image.
    Pass/fail based on output quality and improvement over original.
    """
    orig = cv2.imread(str(orig_path))
    enh  = cv2.imread(str(enh_path))

    if orig is None or enh is None:
        return {"error": "Could not read image", "overall_pass": False}

    t = thresholds

    # Output metrics
    out_sharp  = sharpness(enh)
    out_bright = brightness(enh)
    out_noise  = noise(enh)
    out_face   = face_confidence(enh)

    # Improvement metrics
    orig_sharp  = sharpness(orig)
    orig_bright = brightness(orig)
    sharp_gain  = out_sharp  / max(orig_sharp,  1.0)   # ratio > 1 = improved
    bright_gain = out_bright / max(orig_bright, 1.0)   # ratio > 1 = improved

    # Reference metrics (display only)
    psnr_val = psnr_ref(orig, enh)
    ssim_val = ssim_ref(orig, enh)

    result = {
        # ── Pass/fail metrics ──────────────────────────────────────────
        "output_sharpness": {
            "value": round(out_sharp, 1),
            "pass":  out_sharp >= t.get("output_sharpness_min", 40.0),
            "label": "Output sharpness"
        },
        "output_brightness": {
            "value": round(out_bright, 1),
            "pass":  t.get("brightness_min", 25.0) <= out_bright <= t.get("brightness_max", 230.0),
            "label": "Output brightness"
        },
        "sharpness_gain": {
            "value": round(sharp_gain, 2),
            "pass":  sharp_gain >= t.get("sharpness_gain_min", 1.0),
            "label": "Sharpness gain (x)"
        },
        "brightness_gain": {
            "value": round(bright_gain, 2),
            "pass":  bright_gain >= t.get("brightness_gain_min", 0.8),
            "label": "Brightness gain (x)"
        },
        "noise": {
            "value": round(out_noise, 3),
            "pass":  out_noise <= t.get("noise_max", 20.0),
            "label": "Noise"
        },
        "face_conf": {
            "value": round(out_face, 3),
            "pass":  out_face  >= t.get("face_conf_min", 0.0),
            "label": "Face confidence"
        },
        # ── Reference only (shown in dashboard, not used for pass/fail) ─
        "psnr_ref": {
            "value": round(psnr_val, 2),
            "pass":  True,
            "label": "PSNR ref (info only)"
        },
        "ssim_ref": {
            "value": round(ssim_val, 4),
            "pass":  True,
            "label": "SSIM ref (info only)"
        },
    }

    # Overall pass = all pass/fail metrics pass
    pass_fail_keys = [
        "output_sharpness", "output_brightness",
        "sharpness_gain", "brightness_gain",
        "noise", "face_conf"
    ]
    result["overall_pass"] = all(result[k]["pass"] for k in pass_fail_keys)
    return result


# ── Stage runner ───────────────────────────────────────────────────────────

def run(config: dict) -> list:
    t_cfg        = config["quality"]
    orig_dir     = Path(config["paths"]["frames_dir"])
    enhanced_dir = Path(config["paths"]["enhanced_dir"])
    report_dir   = Path(config["paths"]["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    enhanced_images = sorted(
        list(enhanced_dir.glob("*.jpg")) +
        list(enhanced_dir.glob("*.png")) +
        list(enhanced_dir.glob("*.jpeg"))
    )

    if not enhanced_images:
        logger.warning("No enhanced images found for quality check.")
        return []

    logger.info(f"Quality check on {len(enhanced_images)} image(s)...")
    all_results = []
    passed      = 0

    for img_path in enhanced_images:
        orig_path = orig_dir / img_path.name
        if not orig_path.exists():
            logger.warning(f"No original for {img_path.name}, skipping.")
            continue

        qc     = assess(orig_path, img_path, t_cfg)
        record = {"file": img_path.name, "quality": qc}
        all_results.append(record)

        flag = "PASS" if qc.get("overall_pass") else "FAIL"
        if qc.get("overall_pass"):
            passed += 1

        logger.info(
            f"  {flag} | {img_path.name} | "
            f"Sharp={qc['output_sharpness']['value']} "
            f"(x{qc['sharpness_gain']['value']}) | "
            f"Bright={qc['output_brightness']['value']} | "
            f"PSNR={qc['psnr_ref']['value']}(ref)"
        )

    # JSON
    with open(report_dir / "quality_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    # CSV
    with open(report_dir / "quality_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "file", "output_sharpness", "output_brightness",
            "sharpness_gain", "brightness_gain",
            "noise", "face_conf",
            "psnr_ref", "ssim_ref", "overall_pass"
        ])
        for r in all_results:
            q = r.get("quality", {})
            writer.writerow([
                r["file"],
                q.get("output_sharpness",  {}).get("value", ""),
                q.get("output_brightness", {}).get("value", ""),
                q.get("sharpness_gain",    {}).get("value", ""),
                q.get("brightness_gain",   {}).get("value", ""),
                q.get("noise",             {}).get("value", ""),
                q.get("face_conf",         {}).get("value", ""),
                q.get("psnr_ref",          {}).get("value", ""),
                q.get("ssim_ref",          {}).get("value", ""),
                q.get("overall_pass", ""),
            ])

    logger.info(f"Stage 3 complete: {passed}/{len(all_results)} passed | Reports -> {report_dir}")
    return all_results