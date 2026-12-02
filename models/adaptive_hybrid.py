"""
Adaptive Hybrid System

Switches between YOLOv8 (detection) and CSRNet (density estimation) using
two heuristics computed from the frame:

  1. Average YOLO bounding-box size relative to the image
  2. Canny edge density (a rough texture proxy for crowd density)

All thresholds below are hand-chosen heuristics and have not yet been
validated on a labelled benchmark.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Decision thresholds (heuristic)
# ---------------------------------------------------------------------------
YOLO_COUNT_SPLIT = 20          # detection count used to separate cases A and B
BOX_RATIO_MIN = 0.02           # Case A: avg box area / image area
EDGE_RATIO_UNDERCOUNT = 0.08   # Case B: dense texture but few detections
EDGE_RATIO_AMBIGUOUS = 0.12    # Case C: very textured scene, run CSRNet anyway

CANNY_LOW = 100
CANNY_HIGH = 200


class AdaptiveHybrid:

    def __init__(self, yolo_counter, csrnet_counter):
        self.yolo = yolo_counter
        self.csrnet = csrnet_counter

        print("✓ Adaptive Hybrid Initialized")
        print(
            f"CSRNet activates on edge density > {EDGE_RATIO_UNDERCOUNT} "
            f"(fewer than {YOLO_COUNT_SPLIT} detections) "
            f"or > {EDGE_RATIO_AMBIGUOUS}"
        )

    # ---------------------------------------------------------
    def predict_basic_hybrid(self, image):
        """Run both models and return the mean of their counts (baseline)."""

        yolo_result = self.yolo.predict(image, return_boxes=True)
        csrnet_result = self.csrnet.predict(image, return_density_map=True)

        return {
            "mode": "basic_hybrid",
            "active_model": "both",
            "count": (yolo_result["count"] + csrnet_result["count"]) / 2,
            "yolo_count": yolo_result["count"],
            "csrnet_count": csrnet_result["count"],
            "boxes": yolo_result.get("boxes", []),
            "density_map": csrnet_result.get("density_map"),
            "fps": min(yolo_result["fps"], csrnet_result["fps"]),
            "decision_reason": "Both models executed",
        }

    # ---------------------------------------------------------
    def _yolo_result(self, yolo_result):
        """Package a YOLO-only result."""
        return {
            "count": yolo_result["count"],
            "active_model": "yolo",
            "fps": yolo_result["fps"],
            "boxes": yolo_result["boxes"],
            "density_map": None,
            "mode": "adaptive",
        }

    def _csrnet_result(self, image, boxes):
        """Run CSRNet and package its result (YOLO boxes kept for display)."""
        csr_result = self.csrnet.predict(image, return_density_map=True)
        return {
            "count": csr_result["count"],
            "active_model": "csrnet",
            "fps": csr_result["fps"],
            "boxes": boxes,
            "density_map": csr_result.get("density_map"),
            "mode": "adaptive",
        }

    # ---------------------------------------------------------
    def predict_adaptive(self, image):
        """
        Always run YOLO first, then decide whether CSRNet is needed.

        Rules, evaluated in order:
          A: many detections with reasonably large boxes  -> YOLO
          B: few detections but a highly textured scene   -> CSRNet
          C: very textured scene (ambiguous)              -> CSRNet
          default                                         -> YOLO

        Note: a detection count of exactly YOLO_COUNT_SPLIT falls through
        rules A and B (A uses ">", B uses "<").
        """

        # Step 1 - run YOLO
        yolo_result = self.yolo.predict(image, return_boxes=True)
        yolo_count = yolo_result["count"]
        boxes = yolo_result["boxes"]

        image_area = image.shape[0] * image.shape[1]

        # Signal 1: average bounding-box size relative to the image
        avg_area = 0
        if boxes:
            areas = [(x2 - x1) * (y2 - y1) for (x1, y1, x2, y2) in boxes]
            avg_area = sum(areas) / len(areas)

        box_density_ratio = avg_area / image_area if image_area > 0 else 0

        # Signal 2: edge density (texture proxy, affected by backgrounds)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
        edge_ratio = np.sum(edges > 0) / image_area if image_area > 0 else 0

        # Case A: many detections with reasonably large boxes -> trust YOLO
        if yolo_count > YOLO_COUNT_SPLIT and box_density_ratio > BOX_RATIO_MIN:
            return self._yolo_result(yolo_result)

        # Case B: few detections but dense texture -> possible undercount
        if yolo_count < YOLO_COUNT_SPLIT and edge_ratio > EDGE_RATIO_UNDERCOUNT:
            return self._csrnet_result(image, boxes)

        # Case C: very textured scene, ambiguous -> run CSRNet
        if edge_ratio > EDGE_RATIO_AMBIGUOUS:
            return self._csrnet_result(image, boxes)

        # Default: YOLO
        return self._yolo_result(yolo_result)


def create_adaptive_hybrid(yolo_counter, csrnet_counter):
    return AdaptiveHybrid(yolo_counter, csrnet_counter)
