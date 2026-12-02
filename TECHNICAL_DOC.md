# Technical Documentation

This document describes what the code in this repository actually does. It makes no accuracy or speed claims, because no reproducible benchmark has been run yet (see [Evaluation status](#evaluation-status)).

## Overview

The system counts people in an image, video, or webcam stream by combining two approaches:

| Approach | Model | Strength | Weakness |
| --- | --- | --- | --- |
| Detection | YOLOv8 (`yolov8n.pt`, COCO `person` class) | Precise in sparse scenes; gives bounding boxes | Misses occluded people in dense crowds |
| Density estimation | CSRNet (VGG16 frontend + dilated backend) | Designed for dense crowds | Less suited to a handful of people; sensitive to image scale |

Two modes are available from the CLI (`--mode adaptive` or `--mode basic_hybrid`).

## Project structure

```
main.py                    CLI, image/video/webcam loops, display
config.py                  Thresholds, device, paths
models/yolo_counter.py     YOLOv8 wrapper
models/csrnet_counter.py   CSRNet definition + tile-based counter
models/adaptive_hybrid.py  Mode logic (adaptive, basic hybrid)
utils/metrics.py           MAE / MSE / RMSE helpers
utils/visualization.py     Drawing boxes and density overlays
```

## YOLO counter

`YOLOCounter.predict` runs Ultralytics YOLOv8 with the settings in `config.py`: input size 1280, confidence 0.25, NMS IoU 0.35, person class only. The count is the number of surviving boxes.

## CSRNet counter (tile-based)

`CSRNetCounter.predict` splits the image into a **2 x 2 grid**. Each tile is expanded by `overlap_ratio = 0.15` of the tile size on its inner sides, so neighbouring tiles share a strip of pixels. The reason for tiling is to avoid downscaling large crowd images, which would lose small people.

For each tile:

1. Resize to the nearest lower multiple of 8 (minimum 64 px) and normalize with ImageNet mean/std.
2. Run CSRNet and sum the density map to get the tile count.
3. Multiply the count by `original_area / resized_area` (an area correction for the resize).

The tile counts are summed.

### Overlap handling

Because tiles overlap, people in the shared strips are counted twice. The code applies one global correction:

```python
total_count *= (1.0 - overlap_ratio)   # x 0.85
```

This is an approximation, and its limits are worth stating plainly:

- With `grid = 2` and `overlap_ratio = 0.15`, the tiles together cover about 1.32x the image area (each axis covers 1.15x the image length).
- If people were spread uniformly, an exact correction would be about x0.76 (1 / 1.32), so x0.85 would still overcount by roughly 12%.
- Real crowds are not uniform. The actual double-counting depends on where people stand relative to the seams, so a single scalar cannot be correct in general.
- The value was tuned by hand over many iterations. It has not been validated against labelled data.

For the visualization, density maps from overlapping tiles are resized to tile size, summed into a full-size map, and divided by a per-pixel weight map (how many tiles cover each pixel), so the overlay shows no seams. The displayed map is for visualization only; the reported count comes from the tile sums above.

## Adaptive mode

`AdaptiveHybrid.predict_adaptive` always runs YOLO first, then computes two signals:

- **Box-size ratio:** average bounding-box area divided by image area.
- **Edge ratio:** fraction of pixels marked by Canny edge detection (thresholds 100/200), used as a rough texture proxy for crowd density.

Decision rules, evaluated in order:

| Rule | Condition | Result |
| --- | --- | --- |
| A | `yolo_count > 20` and `box_ratio > 0.02` | Use YOLO count |
| B | `yolo_count < 20` and `edge_ratio > 0.08` | Run CSRNet, use its count (many edges but few detections suggests an undercount) |
| C | `edge_ratio > 0.12` | Run CSRNet, use its count |
| Default | otherwise | Use YOLO count |

All thresholds are hand-chosen heuristics. Edge density is affected by backgrounds, textures and image content, not only by people, and the rules have not been tuned or validated on held-out data. Note that a count of exactly 20 falls through rules A and B.

## Basic hybrid mode

`predict_basic_hybrid` runs both models on every frame and returns the arithmetic mean of the two counts. It exists as a simple baseline for comparison, not as a validated estimator.

## Configuration notes

`config.py` also defines `SPARSE_THRESHOLD`, `DENSE_THRESHOLD`, `DENSITY_LOW`, `DENSITY_MEDIUM`, and `CSRNET_INTERVAL`. These are **not currently used** by the adaptive logic (which uses the hard-coded values above), and no frame caching is implemented. Both are candidates for cleanup or for a future implementation.

## Evaluation status

- `utils/metrics.py` implements MAE, MSE and RMSE.
- `sample_ground_truth.json` is a format example, not a labelled evaluation set.
- **No benchmark has been run**, so there are no reported accuracy, MAE, or FPS figures for this project.

## Limitations

- The overlap correction is a global approximation (see above).
- Adaptive switching relies on heuristics that can misfire, for example on busy backgrounds.
- CSRNet results are only meaningful with a compatible checkpoint at `weights/csrnet_shanghaitech_a.pth`.
- The ShanghaiTech Part A checkpoint was trained on a specific scene distribution, so performance on other scenes (stadiums, drone views) is unknown.
- Inference speed depends on hardware, image size, and whether CUDA is available.

## Planned work

1. Replace the scalar overlap correction with a weighted count (for example, integrate the weight-normalized density map) and compare against the current method.
2. Benchmark YOLOv8 only, CSRNet only, basic hybrid, and adaptive on the same labelled images (ShanghaiTech test split), reporting MAE and RMSE.
3. Tune and validate the adaptive thresholds on held-out data.
4. Measure end-to-end latency on documented hardware.
5. Remove unused config values and dead code, or wire them in.
