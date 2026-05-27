"""
pipeline/cluster_faces.py
─────────────────────────
Stage 1.5: Face clustering — groups duplicate faces and keeps only
the sharpest frame per unique person.

How it works:
  1. Computes a perceptual hash for every face crop
  2. Groups crops that look similar (same person across frames)
  3. Picks the sharpest crop from each group
  4. Discards the rest

Result: instead of 80 crops of the same 3 people, you get
3 crops — the clearest frame of each person.
"""

import cv2
import shutil
import logging
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


def sharpness(img: np.ndarray) -> float:
    """Laplacian variance — higher = sharper."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def phash(img: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """
    Perceptual hash — compact fingerprint of image content.
    Similar images produce similar hashes regardless of small
    differences in lighting or slight motion.
    """
    resized = cv2.resize(img, (hash_size, hash_size))
    gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # DCT-based hash
    dct     = cv2.dct(gray)
    dct_low = dct[:8, :8].flatten()
    median  = np.median(dct_low)
    return (dct_low > median).astype(np.uint8)


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Number of differing bits between two hashes."""
    return int(np.sum(h1 != h2))


def cluster_faces(image_paths: list, similarity_threshold: int = 12) -> list:
    """
    Groups face crops into clusters of the same person.

    similarity_threshold: max hamming distance to consider same person.
      Lower = stricter (fewer false groupings).
      Higher = looser (groups more aggressively).
      12 works well for CCTV footage with lighting variation.

    Returns list of clusters, each cluster is a list of (path, sharpness, hash).
    """
    items = []
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h   = phash(img)
        s   = sharpness(img)
        items.append((path, s, h))

    if not items:
        return []

    clusters = []
    used     = set()

    for i, (path_i, sharp_i, hash_i) in enumerate(items):
        if i in used:
            continue
        cluster = [(path_i, sharp_i, hash_i)]
        used.add(i)
        for j, (path_j, sharp_j, hash_j) in enumerate(items):
            if j in used:
                continue
            if hamming_distance(hash_i, hash_j) <= similarity_threshold:
                cluster.append((path_j, sharp_j, hash_j))
                used.add(j)
        clusters.append(cluster)

    return clusters


def run(config: dict) -> int:
    """
    Runs Stage 1.5.
    Reads all crops from frames_dir, clusters them, keeps only
    the sharpest per cluster, overwrites frames_dir in place.
    Returns number of unique faces kept.
    """
    frames_dir = Path(config["paths"]["frames_dir"])
    images     = sorted(
        list(frames_dir.glob("*.jpg")) +
        list(frames_dir.glob("*.png")) +
        list(frames_dir.glob("*.jpeg"))
    )

    if not images:
        logger.warning("No face crops to cluster.")
        return 0

    logger.info(f"Clustering {len(images)} face crops...")

    threshold = config.get("extraction", {}).get("cluster_threshold", 12)
    clusters  = cluster_faces(images, similarity_threshold=threshold)

    logger.info(f"Found {len(clusters)} unique face(s) from {len(images)} crops")

    # Keep only the sharpest from each cluster, delete the rest
    kept    = 0
    removed = 0

    for cluster in clusters:
        # Sort by sharpness descending — best frame first
        cluster.sort(key=lambda x: x[1], reverse=True)
        best_path = cluster[0][0]
        kept += 1

        # Remove all other crops in this cluster
        for path, _, _ in cluster[1:]:
            try:
                path.unlink()
                removed += 1
            except Exception as e:
                logger.warning(f"Could not remove {path.name}: {e}")

        logger.info(
            f"  Cluster {kept}: kept {best_path.name} "
            f"(sharpness={cluster[0][1]:.1f}) | "
            f"removed {len(cluster)-1} duplicate(s)"
        )

    logger.info(
        f"Stage 1.5 complete: {kept} unique faces kept | "
        f"{removed} duplicates removed"
    )
    return kept