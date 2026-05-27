"""
pipeline/enhance.py
───────────────────
Stage 2: Face enhancement pipeline

Per-face processing order:
  1. CLAHE       — adaptive contrast/brightness normalisation
  2. Real-ESRGAN — x4 upscale (AMD GPU via DirectML)
  3. GFPGAN v1.4 — face restoration (PyTorch CPU, facefix env)
  4. Unsharp mask — subtle sharpening to counter GFPGAN smoothing
"""

import cv2
import logging
import subprocess
import urllib.request
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

REALESRGAN_URLS = [
    "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/real_esrgan_x4.onnx",
]
GFPGAN_MODEL_URL = (
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
)

GFPGAN_WORKER = '''
import sys, cv2, warnings
warnings.filterwarnings("ignore")
input_path, output_path, model_path = sys.argv[1], sys.argv[2], sys.argv[3]
from gfpgan import GFPGANer
restorer = GFPGANer(
    model_path=model_path,
    upscale=1,
    arch="clean",
    channel_multiplier=2,
    bg_upsampler=None,
)
img = cv2.imread(input_path)
if img is None:
    print("ERROR: could not read", file=sys.stderr)
    sys.exit(1)
_, _, restored = restorer.enhance(
    img,
    has_aligned=False,
    only_center_face=True,
    paste_back=True,
    weight=0.3,
)
cv2.imwrite(output_path, restored)
print("OK")
'''


# ── helpers ────────────────────────────────────────────────────────────────

def _download(urls, dest: Path, label: str) -> Path:
    if dest.exists() and dest.stat().st_size > 500_000:
        logger.info(f"{label} already exists.")
        return dest
    if isinstance(urls, str):
        urls = [urls]
    def _prog(block, block_size, total):
        done = block * block_size
        pct  = min(100, done * 100 // total) if total > 0 else 0
        print(f"\r  {label}: {pct}%  ({done // 1_000_000}MB)", end="", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            logger.info(f"Downloading {label} from {url}")
            urllib.request.urlretrieve(url, str(dest), _prog)
            print()
            if dest.exists() and dest.stat().st_size > 500_000:
                return dest
        except Exception as e:
            logger.warning(f"Failed: {e}")
            if dest.exists():
                dest.unlink()
    raise RuntimeError(f"Could not download {label}.")


def load_onnx_session(model_path: Path, use_gpu: bool = True):
    import onnxruntime as ort
    providers = []
    if use_gpu:
        avail = ort.get_available_providers()
        if "DmlExecutionProvider"   in avail: providers.append("DmlExecutionProvider")
        elif "CUDAExecutionProvider" in avail: providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(str(model_path), providers=providers)


def find_facefix_python() -> str:
    home = Path.home()
    candidates = [
        home / "anaconda3"  / "envs" / "facefix" / "python.exe",
        home / "miniconda3" / "envs" / "facefix" / "python.exe",
        home / "anaconda3"  / "envs" / "facefix" / "bin" / "python",
        home / "miniconda3" / "envs" / "facefix" / "bin" / "python",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


# ── Step 1: CLAHE normalisation ────────────────────────────────────────────

def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Adaptive histogram equalisation per channel.
    Fixes dark, washed-out, and unevenly lit face crops.
    clip_limit=2.0 — gentle enough not to introduce artefacts.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l     = clahe.apply(l)
    lab   = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ── Step 2: Real-ESRGAN upscale ────────────────────────────────────────────

def upscale(session, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    name = session.get_inputs()[0].name

    def _run(tile):
        t = tile.astype(np.float32) / 255.0
        t = t[:, :, ::-1].copy()
        t = np.transpose(t, (2, 0, 1))
        t = np.expand_dims(t, 0)
        o = session.run(None, {name: t})[0][0]
        o = np.transpose(o, (1, 2, 0))
        o = o[:, :, ::-1].copy()
        return (np.clip(o, 0, 1) * 255).astype(np.uint8)

    if h <= 256 and w <= 256:
        return _run(img)

    scale  = 4
    out_h, out_w = h * scale, w * scale
    output = np.zeros((out_h, out_w, 3), np.float32)
    weight = np.zeros((out_h, out_w, 1), np.float32)
    ts = 128
    y  = 0
    while y < h:
        x = 0
        while x < w:
            y2, x2 = min(y + ts, h), min(x + ts, w)
            to     = _run(img[y:y2, x:x2])
            oy1, ox1 = y * scale, x * scale
            oy2, ox2 = y2 * scale, x2 * scale
            output[oy1:oy2, ox1:ox2] += to.astype(np.float32)
            weight[oy1:oy2, ox1:ox2] += 1.0
            x += ts
        y += ts
    return (output / np.maximum(weight, 1e-8)).clip(0, 255).astype(np.uint8)


# ── Step 3: GFPGAN restore ─────────────────────────────────────────────────

def gfpgan_restore(img: np.ndarray, model_path: Path,
                   worker_path: Path, python_exe: str) -> np.ndarray:
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_in = f.name
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp_out = f.name
    try:
        cv2.imwrite(tmp_in, img)
        if python_exe:
            cmd = [python_exe, str(worker_path), tmp_in, tmp_out, str(model_path)]
        else:
            cmd = ["conda", "run", "-n", "facefix", "python",
                   str(worker_path), tmp_in, tmp_out, str(model_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            logger.warning(f"GFPGAN error: {result.stderr.strip()[:200]}")
            return img
        restored = cv2.imread(tmp_out)
        return restored if restored is not None else img
    except Exception as e:
        logger.warning(f"GFPGAN failed ({e}), using upscaled image.")
        return img
    finally:
        for p in [tmp_in, tmp_out]:
            try: Path(p).unlink()
            except: pass


# ── Step 4: Unsharp mask sharpening ───────────────────────────────────────

def sharpen(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """
    Unsharp mask — subtracts a blurred version to enhance edges.
    strength=0.5 is subtle enough not to introduce ringing artefacts.
    Increase to 0.8 for more aggressive sharpening.
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    sharp   = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


# ── Main runner ────────────────────────────────────────────────────────────

def run(config: dict) -> int:
    cfg        = config["enhancement"]
    in_dir     = Path(config["paths"]["frames_dir"])
    out_dir    = Path(config["paths"]["enhanced_dir"])
    models_dir = Path(config["paths"]["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(
        list(in_dir.glob("*.jpg")) +
        list(in_dir.glob("*.png")) +
        list(in_dir.glob("*.jpeg"))
    )
    if not images:
        logger.warning("No face crops found.")
        return 0

    esr_path    = _download(REALESRGAN_URLS,
                            models_dir / "real_esrgan_x4.onnx", "Real-ESRGAN")
    gfpgan_path = _download(GFPGAN_MODEL_URL,
                            models_dir / "GFPGANv1.4.pth", "GFPGANv1.4")

    worker_path = models_dir / "_gfpgan_worker.py"
    worker_path.write_text(GFPGAN_WORKER, encoding="utf-8")

    python_exe = find_facefix_python()
    if python_exe:
        logger.info(f"GFPGAN env: {python_exe}")
    else:
        logger.info("Using 'conda run -n facefix' for GFPGAN")

    logger.info("Loading Real-ESRGAN (AMD GPU via DirectML)...")
    session_esr = load_onnx_session(esr_path, use_gpu=cfg.get("use_gpu", True))

    sharpen_strength = cfg.get("sharpen_strength", 0.5)
    use_clahe        = cfg.get("use_clahe", True)

    logger.info(
        f"Processing {len(images)} face(s) | "
        f"CLAHE={'on' if use_clahe else 'off'} | "
        f"Sharpening={sharpen_strength}"
    )
    logger.info("Steps: CLAHE -> Real-ESRGAN x4 -> GFPGAN v1.4 -> Sharpen")

    saved = failed = 0

    for i, img_path in enumerate(images, 1):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                failed += 1
                continue

            # Step 1 — CLAHE contrast normalisation
            if use_clahe:
                img = apply_clahe(img)

            # Step 2 — Real-ESRGAN x4 upscale (AMD GPU)
            upscaled = upscale(session_esr, img)

            # Step 3 — GFPGAN restoration (PyTorch CPU)
            restored = gfpgan_restore(upscaled, gfpgan_path, worker_path, python_exe)

            # Step 4 — Unsharp mask sharpening
            final = sharpen(restored, strength=sharpen_strength)

            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), final, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1

            if i % 5 == 0 or i == len(images):
                logger.info(f"  Done {i}/{len(images)}")

        except Exception as e:
            logger.error(f"Failed on {img_path.name}: {e}")
            failed += 1

    logger.info(f"Stage 2 complete: {saved} enhanced | {failed} failed")
    return saved