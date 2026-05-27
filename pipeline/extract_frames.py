"""
pipeline/extract_frames.py
──────────────────────────
Stage 1: Video -> Cropped face images

YuNet with dynamic input size (handles any resolution including
HD webcam/selfie video). Falls back to DNN then Haar.
"""

import cv2
import os
import sys
import logging
import urllib.request
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def is_valid_face(crop: np.ndarray,
                  min_brightness: float = 30.0,
                  min_sharpness:  float = 20.0) -> bool:
    """
    Validates a crop is actually a face:
    1. Brightness  — not too dark
    2. Sharpness   — not totally blurry
    3. Skin tone   — some skin-like colour present
    4. Aspect ratio — roughly square
    """
    h, w = crop.shape[:2]

    # Aspect ratio
    ratio = w / max(h, 1)
    if ratio < 0.3 or ratio > 3.0:
        return False

    # Brightness
    if float(np.mean(crop)) < min_brightness:
        return False

    # Sharpness
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < min_sharpness:
        return False

    # Skin tone (HSV)
    hsv         = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask1       = cv2.inRange(hsv, np.array([0,  20, 40], np.uint8),
                                   np.array([25, 255,255], np.uint8))
    mask2       = cv2.inRange(hsv, np.array([165,20, 40], np.uint8),
                                   np.array([179,255,255], np.uint8))
    skin_ratio  = float(np.sum(cv2.bitwise_or(mask1, mask2) > 0)) / (h * w)
    if skin_ratio < 0.06:          # at least 6 % skin pixels
        return False

    return True


class FaceDetector:
    """
    Priority: YuNet (CNN) -> OpenCV DNN -> Haar cascade.
    YuNet input size is set dynamically to the actual frame size
    so it works on any resolution — 240p CCTV or 1080p selfie video.
    """

    def __init__(self, conf_threshold: float = 0.4,
                 models_dir: Path = Path("models")):
        self.conf_threshold = conf_threshold
        self.models_dir     = models_dir
        self.mode           = None
        self.net            = None
        self._load()

    # ── loaders ────────────────────────────────────────────────────

    def _load(self):
        if self._load_yunet():
            return
        if self._load_dnn():
            return
        self._load_haar()

    def _load_yunet(self) -> bool:
        try:
            model_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
            if not model_path.exists():
                logger.info("Downloading YuNet (~400KB)...")
                self.models_dir.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(YUNET_URL, str(model_path))
            # Start with a placeholder size; detect() updates it per frame
            self.net  = cv2.FaceDetectorYN.create(
                str(model_path), "",
                (320, 320),
                score_threshold=self.conf_threshold,
                nms_threshold=0.3,
                top_k=5000,
            )
            self.mode = "yunet"
            logger.info("Face detector: YuNet CNN (dynamic resolution)")
            return True
        except Exception as e:
            logger.warning(f"YuNet failed: {e}")
            return False

    def _load_dnn(self) -> bool:
        try:
            hc   = self._find_haarcascades()
            proto = (hc / "../dnn/opencv_face_detector.prototxt").resolve()
            model = (hc / "../dnn/opencv_face_detector_uint8.pb").resolve()
            if proto.exists() and model.exists():
                self.net  = cv2.dnn.readNetFromCaffe(str(proto), str(model))
                self.mode = "dnn"
                logger.info("Face detector: OpenCV DNN")
                return True
        except Exception as e:
            logger.warning(f"DNN failed: {e}")
        return False

    def _load_haar(self):
        hc           = self._find_haarcascades()
        self.net     = cv2.CascadeClassifier(str(hc / "haarcascade_frontalface_default.xml"))
        self.mode    = "haar"
        logger.info("Face detector: Haar cascade")

    def _find_haarcascades(self) -> Path:
        checks = [
            Path(cv2.data.haarcascades) if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades") else None,
            Path.home() / "anaconda3"  / "Library" / "etc" / "haarcascades",
            Path.home() / "miniconda3" / "Library" / "etc" / "haarcascades",
        ]
        for p in checks:
            if p and (p / "haarcascade_frontalface_default.xml").exists():
                return p
        cv2_dir = Path(cv2.__file__).parent
        for root, _, files in os.walk(cv2_dir):
            if "haarcascade_frontalface_default.xml" in files:
                return Path(root)
        for site in sys.path:
            p = Path(site) / "cv2" / "data"
            if (p / "haarcascade_frontalface_default.xml").exists():
                return p
        raise RuntimeError("Cannot find haarcascades directory.")

    # ── detection ──────────────────────────────────────────────────

    def detect(self, frame) -> list:
        if self.mode == "yunet":
            return self._detect_yunet(frame)
        if self.mode == "dnn":
            return self._detect_dnn(frame)
        return self._detect_haar(frame)

    def _detect_yunet(self, frame) -> list:
        h, w = frame.shape[:2]
        # KEY FIX: update input size to match the actual frame resolution
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(frame)
        if faces is None:
            return []
        boxes = []
        for face in faces:
            x  = max(0, int(face[0]))
            y  = max(0, int(face[1]))
            fw = min(int(face[2]), w - x)
            fh = min(int(face[3]), h - y)
            if fw > 0 and fh > 0:
                boxes.append((x, y, fw, fh))
        return boxes

    def _detect_dnn(self, frame) -> list:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104, 177, 123))
        self.net.setInput(blob)
        dets  = self.net.forward()
        boxes = []
        for i in range(dets.shape[2]):
            if dets[0, 0, i, 2] > self.conf_threshold:
                x1 = int(dets[0, 0, i, 3] * w)
                y1 = int(dets[0, 0, i, 4] * h)
                x2 = int(dets[0, 0, i, 5] * w)
                y2 = int(dets[0, 0, i, 6] * h)
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes

    def _detect_haar(self, frame) -> list:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.net.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=3,
            minSize=(20, 20), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces) == 0:
            return []
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def crop_face(frame, box, padding, min_size):
    x, y, w, h = box
    fh, fw     = frame.shape[:2]
    px, py     = int(w * padding), int(h * padding)
    x1, y1     = max(0, x - px),      max(0, y - py)
    x2, y2     = min(fw, x + w + px), min(fh, y + h + py)
    if (x2 - x1) < min_size or (y2 - y1) < min_size:
        return None
    return frame[y1:y2, x1:x2]


def run(config: dict) -> int:
    cfg        = config["extraction"]
    video_path = Path(config["paths"]["input_video"])
    out_dir    = Path(config["paths"]["frames_dir"])
    models_dir = Path(config["paths"]["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    detector = FaceDetector(
        conf_threshold=cfg["conf_threshold"],
        models_dir=models_dir
    )
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    interval     = cfg["frame_interval"]

    logger.info(f"Video: {video_path.name} | {total_frames} frames | {fps:.1f} fps")
    logger.info(f"Sampling every {interval} frames -> ~{total_frames // interval} candidates")

    saved = rejected = frame_idx = face_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % interval == 0:
            for box in detector.detect(frame):
                crop = crop_face(frame, box,
                                 padding=cfg["face_padding"],
                                 min_size=cfg["min_face_size"])
                if crop is None:
                    rejected += 1
                    continue
                if not is_valid_face(crop):
                    rejected += 1
                    continue
                fname = out_dir / f"face_{face_idx:05d}_f{frame_idx:06d}.jpg"
                cv2.imwrite(str(fname), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                face_idx += 1
                saved    += 1

        frame_idx += 1

    cap.release()
    logger.info(
        f"Stage 1 complete: {saved} valid face crops saved | "
        f"{rejected} rejected (non-face / dark / blurry)"
    )

    if saved == 0:
        logger.warning(
            "No valid faces detected. Try in config.yaml:\n"
            "  conf_threshold: 0.25\n"
            "  frame_interval: 3\n"
            "  min_face_size: 30"
        )
    return saved