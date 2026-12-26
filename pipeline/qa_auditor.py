"""OpenCV and NumPy based visual QA engine."""

import cv2
import numpy as np
from pathlib import Path

from .config import QA_THRESHOLDS


class VisualQAAuditor:
    def __init__(self, thresholds=None):
        self.thresholds = thresholds or QA_THRESHOLDS

    @staticmethod
    def _read(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        return image

    def audit(self, image_path, reference_path=None):
        image = self._read(image_path)
        h, w = image.shape[:2]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = float(laplacian.var())

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        mean_lab = lab.mean(axis=(0, 1))
        exposure = float(gray.mean())

        lighting_delta = 0.0
        if reference_path:
            ref = self._read(reference_path)
            ref_resized = cv2.resize(ref, (w, h))
            ref_lab = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2LAB).astype(np.float32)
            ref_mean = ref_lab.mean(axis=(0, 1))
            lighting_delta = float(np.linalg.norm(mean_lab - ref_mean))

        # 9:16 mobile UI safe-zone audit.
        top = int(h * self.thresholds["top_safe_fraction"])
        bottom = int(h * self.thresholds["bottom_safe_fraction"])
        side = int(w * self.thresholds["side_safe_fraction"])
        zones = (
            gray[:top, :],
            gray[h - bottom:, :],
            gray[:, :side],
            gray[:, w - side:],
        )
        zone_variance = sum(float(cv2.Laplacian(z, cv2.CV_64F).var()) for z in zones) / 4.0

        # Label readability proxy: strong local edge structure plus sufficient contrast.
        center = gray[int(h * 0.30):int(h * 0.70), int(w * 0.18):int(w * 0.82)]
        edges = cv2.Canny(center, 50, 140)
        edge_density = float(np.mean(edges > 0))
        contrast = float(center.std())
        label_confidence = min(
            1.0,
            0.35 * edge_density * 12 + 0.65 * contrast / 48,
        )

        cta_band = gray[int(h * 0.70):int(h * 0.84), :]
        cta_collision = float(np.mean(cta_band < 20)) * 0.5

        issues = []
        if sharpness < self.thresholds["min_sharpness"]:
            issues.append("Blurry or low-detail keyframe")
        if lighting_delta > self.thresholds["max_lighting_delta"]:
            issues.append("Lighting/color drift versus reference")
        if label_confidence < self.thresholds["min_label_confidence"]:
            issues.append("Low product-label readability")
        if cta_collision > self.thresholds["max_cta_collision"]:
            issues.append("CTA may collide with mobile UI")
        if zone_variance > 1100:
            issues.append("Visual detail intrudes on safe zones")

        passed = not issues
        return {
            "passed": passed,
            "status": "PASS" if passed else "FAIL",
            "sharpness": round(sharpness, 2),
            "lighting_delta": round(lighting_delta, 2),
            "label_confidence": round(label_confidence, 3),
            "cta_collision": round(cta_collision, 3),
            "edge_density": round(edge_density, 3),
            "exposure": round(exposure, 2),
            "mean_lab": [round(v, 2) for v in mean_lab.tolist()],
            "issues": issues,
        }

