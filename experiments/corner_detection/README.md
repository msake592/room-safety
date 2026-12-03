# Corner Detection Experiments

This folder is an isolated experimental workspace for evaluating classical computer vision approaches to 2D corner and edge detection on room images. It is intentionally separate from the Room Safety backend, Grounding DINO, SAM2, FastAPI endpoints, and the JSON risk engine.

> **Status: research snapshot.** The production implementation lives in `app/services/corner_analysis_service.py`. This script is kept as the original, self-contained exploration and is deliberately **not** deduplicated with it: the two have diverged on purpose (for example `max_contour_complexity` is 0.25 here but 1.5 in production, and `_corner_convexity` returns `None` where the service returns `"indeterminate"`), and the experiment tests pin the experiment's behaviour. Do not import one from the other; port fixes by hand if needed.

These experiments are a first step toward understanding whether image-space edges, corners, and polygon vertices can provide useful signals for future furniture sharp-corner analysis.

## Setup

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Input Images

Place experiment images in:

```text
experiments/corner_detection/images/
```

You can also run the scripts against existing repository test images, for example:

```bash
python scripts/canny.py --image ../../test-images/room.jpg
```

## Running Experiments

Run commands from `experiments/corner_detection/`.

### Canny Edge Detection

```bash
python scripts/canny.py --image images/sample_room.jpg
```

Canny converts the image to grayscale, smooths it with Gaussian blur, then detects strong intensity changes. It is useful for finding object boundaries and texture edges, but it does not classify which edges belong to furniture or which edges are physically sharp.

### Harris Corner Detection

```bash
python scripts/harris.py --image images/sample_room.jpg
```

Harris detects regions where image gradients change strongly in multiple directions. It can find many corner-like structures, including furniture corners, wall intersections, texture patterns, shadows, and noise.

### Shi-Tomasi Corner Detection

```bash
python scripts/shi_tomasi.py --image images/sample_room.jpg
```

Shi-Tomasi selects strong corner candidates using `cv2.goodFeaturesToTrack()`. It is often easier to tune than Harris and can limit the maximum number of returned points, but the points are still 2D image features rather than verified physical hazards.

### Contour Detection and Polygon Approximation

```bash
python scripts/contour.py --image images/sample_room.jpg
```

Contour detection groups edges into connected outlines. Douglas-Peucker polygon approximation simplifies each contour into vertices. Use `--min-area` to suppress small noisy contours:

```bash
python scripts/contour.py --image images/sample_room.jpg --min-area 1000
```

This can highlight candidate polygon vertices, but a detected vertex may come from shadows, perspective, background clutter, object texture, or segmentation errors. It should not be treated as a confirmed physically sharp furniture corner.

## Stage 2: Mask-Based Corner Candidates

Stage 2 applies contour extraction and Douglas-Peucker polygon approximation to individual segmentation masks, such as masks produced by SAM2 for one detected furniture instance. The goal is to extract geometric corner candidates while preserving the object metadata needed by future analysis.

Stage 3 adds geometry analysis for those polygon corner candidates. Stage 3.5 adds object label normalization, segmentation-mask quality checks, image-boundary awareness, and candidate validation. These stages still do not classify physical sharpness, calculate corner danger, or produce risk scores.

### How It Works

The mask-based script:

1. Loads a binary segmentation mask.
2. Converts the mask into an OpenCV-compatible 0/255 single-channel array.
3. Extracts external contours with `cv2.findContours(..., cv2.RETR_EXTERNAL, ...)`.
4. Filters contours smaller than `min_contour_area`.
5. Simplifies each remaining contour using `cv2.approxPolyDP()`.
6. Calculates local geometry for each polygon vertex.
7. Assesses mask quality using lightweight image-space metrics.
8. Validates each candidate using geometry, mask quality, and image-boundary context.
9. Stores all polygon vertices as corner candidates associated with the source object, including vertices filtered or flagged by geometry and validation rules.

Internal holes are ignored because only external contours are used. Multiple disconnected external contours are preserved instead of assuming the largest contour is always the furniture object.

### Stage 3: Corner Geometry Analysis

For each approximated polygon vertex, the script now reports:

- `angle_degrees`: the interior angle at the vertex, or `null` when adjacent edges are degenerate.
- `convexity`: `convex`, `concave`, or `indeterminate`.
- `roundness_estimate`: a normalized local contour-deviation estimate, or `null` when the estimate is not reliable.
- `geometry_candidate_status`: `retained` or `filtered`.
- `filtering_reasons`: a list of geometry filter reasons. Filtered candidates remain in JSON.

#### Angle Formula

For a current vertex `v`, previous vertex `p`, and next vertex `n`, the script computes adjacent vectors from the corner:

```text
a = p - v
b = n - v
theta = arccos((a dot b) / (|a| |b|))
```

Duplicate cyclic vertices are removed before analysis. If either adjacent edge has zero length, the angle is reported as `null`. Convex vertices report `theta`; concave vertices report `360 - theta`, so valid interior angles stay in `[0, 360]`.

#### Convexity Logic

The polygon signed area determines winding. With image coordinates, `y` grows downward, so a positive signed area corresponds to clockwise screen-space winding. At each vertex, the script computes the z component of the 2D cross product between the incoming and outgoing polygon edges:

```text
cross_z = (v - p) x (n - v)
```

The corner is convex when `cross_z` has the same sign as the polygon signed area, concave when it has the opposite sign, and indeterminate when the polygon area or local edge geometry is invalid. This makes the result stable when the same polygon is supplied in reversed winding order.

#### Roundness Estimation

Roundness is estimated from the original contour points, not from the simplified polygon alone. The heuristic:

1. Finds the contour point nearest to the polygon vertex.
2. Takes a configurable local cyclic window of contour points around that point.
3. Measures each local contour point's distance to the nearer of the two adjacent ideal polygon edge segments.
4. Ignores deviations below a configurable pixel noise floor.
5. Reports the 75th percentile significant deviation normalized by the shorter adjacent polygon edge.

The estimate is intentionally conservative. It returns `null` when there are too few local contour points, the adjacent geometry is degenerate, or deviations look like segmentation noise rather than a sustained local arc. The value is a geometry diagnostic only; it is not a physical radius and not a hazard score.

### Stage 3.5: Object and Candidate Validation

Stage 3.5 prepares cleaner diagnostic data for later risk-scoring work without assigning risk. It adds:

- normalized furniture categories;
- mask quality assessment;
- image-boundary proximity checks;
- corner candidate validation statuses;
- cleaner overview and per-object debug images.

#### Object Category Normalization

The experimental pipeline preserves the original Grounding DINO label in `object_label` and `original_label`, then adds `normalized_category`.

The current strategy is deterministic phrase normalization against the experiment furniture vocabulary:

```text
table -> table
coffee table -> coffee_table
desk -> desk
cabinet -> cabinet
dresser -> dresser
shelf -> shelf
nightstand -> nightstand
```

Ambiguous combined labels such as `cabinet dresser shelf` become `unknown_furniture`. This avoids arbitrarily selecting the first token from a combined phrase. The experiment keeps the period-separated Grounding DINO prompt and reuses the existing pipeline helpers, so production detection behavior is not changed and no additional model inference is introduced.

#### Mask Quality Metrics

Each object receives a `mask_quality` object:

```json
{
  "status": "acceptable",
  "metrics": {},
  "reasons": []
}
```

Statuses are:

- `acceptable`: no configured quality heuristic was triggered.
- `review`: one or more heuristics suggests manual review.
- `unreliable`: stronger evidence suggests the mask should not be trusted for candidate validation.

Metrics include:

- mask area in pixels;
- bounding-box area in pixels;
- mask-to-box fill ratio;
- significant connected-component count;
- contour point count;
- polygon vertex count;
- contour complexity;
- whether the mask touches the image boundary.

These are experimental heuristics, not validated probabilities. A complex mask is not automatically wrong: shelves, chairs, and cluttered furniture silhouettes can be legitimately complex.

#### Image Boundary Handling

Each corner receives `boundary_proximity` with distances to the four image edges and a configurable margin. A candidate near the image edge gets a validation reason `near_image_boundary`, but it is preserved in JSON and is not automatically treated as dangerous or discarded. This helps distinguish visible furniture corners from geometry created by a crop or partially visible object.

#### Candidate Validation Logic

Stage 3 geometry fields are preserved. Stage 3.5 adds:

- `candidate_validation_status`: `valid_candidate`, `needs_review`, or `rejected_candidate`;
- `candidate_validation_reasons`: explicit reasons for review or rejection;
- `boundary_proximity`: image-edge context for the candidate.

Validation rules are intentionally conservative:

- retained geometry plus acceptable mask quality plus no boundary proximity becomes `valid_candidate`;
- filtered geometry, review-status masks, or boundary proximity becomes `needs_review`;
- unreliable masks or indeterminate corner geometry becomes `rejected_candidate`.

A valid candidate is still only an image-space candidate. It is not a confirmed physical furniture hazard.

### Mode A: Existing Mask

Use this mode when you already have a mask image and, optionally, the corresponding RGB image:

```bash
python scripts/mask_corner_detection.py mask \
  --mask images/table_mask.png \
  --image images/table.jpg \
  --object-id furniture_001 \
  --object-label "coffee table" \
  --bounding-box 120,180,450,420 \
  --detection-confidence 0.91 \
  --epsilon-ratio 0.02 \
  --min-area 500 \
  --min-adjacent-edge-length 8 \
  --min-corner-angle 20 \
  --max-corner-angle 160 \
  --boundary-margin 3
```

If `--image` is omitted, the script visualizes the binary mask itself:

```bash
python scripts/mask_corner_detection.py mask \
  --mask images/table_mask.png \
  --object-label "coffee table"
```

The RGB image and mask must have matching width and height.

### Mode B: Existing Room Safety Pipeline

The production service already contains reusable Grounding DINO and SAM2 helpers in `app/services/image_analysis_service.py`. Grounding DINO receives period-separated text prompts, so the experimental furniture prompt follows the same format:

```text
table. coffee table. desk. cabinet. nightstand. dresser. shelf.
```

Run the experimental pipeline mode from the repository root or from this folder:

```bash
python experiments/corner_detection/scripts/mask_corner_detection.py pipeline \
  --image test-images/room.jpg \
  --epsilon-ratio 0.02 \
  --min-area 500 \
  --min-adjacent-edge-length 8 \
  --min-corner-angle 20 \
  --max-corner-angle 160 \
  --boundary-margin 3
```

This mode reuses the existing model-loading and inference functions. It does not modify production detection labels, FastAPI endpoints, the risk engine, frontend code, Docker files, or deployment configuration.

Grounding DINO and SAM2 models may need to be downloaded the first time this mode is run. Unit tests do not use Mode B and do not load model weights.

### Obtaining a Real SAM2 Mask

The current production pipeline associates each selected Grounding DINO detection with a SAM2 mask in memory:

- `extract_detections()` returns aligned `boxes`, `scores`, and `labels`.
- `run_sam2()` receives those boxes and returns one mask tensor per selected detection.
- `create_segmentation_result()` uses the masks for visualization.

Production currently does not save individual mask files or expose masks through the API response. To use Mode A with real SAM2 data, save one in-memory SAM2 mask from an experiment or debugging run as a binary PNG, then pass that PNG to the `mask` command. The `pipeline` mode avoids this manual step by consuming the in-memory masks directly.

### Parameters

`epsilon_ratio` controls polygon simplification. Lower values keep more contour detail and usually produce more candidate points. Higher values simplify the shape more aggressively and may collapse subtle corners.

`min_contour_area` filters small external contours. Increase it to suppress noisy fragments. Decrease it when small furniture masks or detached object parts are being filtered out.

`min_adjacent_edge_length` filters candidates whose previous or next polygon edge is too short to support reliable local geometry.

`min_corner_angle` and `max_corner_angle` filter candidates outside the configured interior-angle range. Concave reflex vertices commonly exceed 180 degrees and are preserved in JSON with filtering reasons.

`roundness_window_points`, `roundness_min_support_points`, and `roundness_noise_floor` tune the conservative local contour roundness heuristic. Increase the noise floor when masks have jagged segmentation edges.

`min_mask_fill_ratio` and `max_mask_fill_ratio` flag masks whose area is unexpectedly small or large relative to the detection bounding box.

`max_significant_components` and `unreliable_components` control how disconnected mask fragments affect quality status.

`max_contour_complexity`, `max_polygon_vertices_review`, and `max_polygon_vertices_unreliable` tune review flags for jagged or highly detailed masks.

`boundary_margin` controls how close a mask or corner can be to the image edge before boundary reasons are added.

Use `--hide-angle-labels` to reduce annotation overlap in crowded scenes. The script also writes per-object debug images under a sibling output directory.

### Results

Outputs are saved under:

```text
experiments/corner_detection/results/
```

Each run writes:

- An overview annotated PNG with segmentation contours, approximated polygons, and candidate vertices.
- A per-object annotated PNG for each detected object.
- A JSON file preserving object metadata and extracted geometry.

The JSON structure is intentionally extensible. Stage 3 calculates local geometry fields and Stage 3.5 adds validation metadata, but neither stage calculates `geometry_score`, `object_type_weight`, `spatial_context`, or `risk_score`.

Example object metadata:

```json
{
  "object_id": "furniture_001",
  "object_label": "cabinet dresser shelf",
  "original_label": "cabinet dresser shelf",
  "normalized_category": "unknown_furniture",
  "detection_confidence": 0.42,
  "mask_quality": {
    "status": "review",
    "metrics": {},
    "reasons": ["high_contour_complexity"]
  }
}
```

Example corner entry:

```json
{
  "corner_id": 0,
  "x": 350,
  "y": 185,
  "angle_degrees": 78.5,
  "convexity": "convex",
  "roundness_estimate": null,
  "geometry_candidate_status": "retained",
  "filtering_reasons": [],
  "boundary_proximity": {
    "is_near_boundary": false,
    "boundary_edges": [],
    "margin_pixels": 3
  },
  "candidate_validation_status": "valid_candidate",
  "candidate_validation_reasons": [],
  "previous_edge_length": 42.0,
  "next_edge_length": 38.0
}
```

## Outputs

All generated images are saved under:

```text
experiments/corner_detection/results/
```

Output filenames include the input image stem and the experiment name, such as:

```text
room_canny_edges.png
room_harris_corners.png
room_shi_tomasi_corners.png
room_contour_polygons.png
```

## Limitations

Classical 2D image corner detectors operate on pixels, contrast, gradients, and contours. A point that looks like a corner in an image is not necessarily a physically sharp furniture corner in the real room. Perspective projection, occlusion, lighting, shadows, texture, camera angle, and background clutter can all create false positives.

For a production sharp-corner safety feature, these algorithms should be treated as exploratory signals. Future work should combine them with object detection, SAM2 masks, furniture class labels, geometry heuristics, and careful risk-engine rules before making safety claims.

Additional Stage 2 limitations:

- Polygon vertices are not necessarily physical corners.
- A physical corner may not appear on the outer silhouette.
- Perspective affects observed 2D geometry.
- Segmentation errors directly affect contour extraction.
- Internal furniture structure and hidden corners are not represented by external mask contours.
- This stage does not determine whether a corner is dangerous.

Additional Stage 3 limitations:

- Angles are 2D image-space angles, not real-world 3D angles.
- Roundness is a conservative contour heuristic, not a metric physical radius.
- Polygon simplification settings can add, remove, or move candidate vertices.
- Segmentation jaggedness and motion blur can affect angle and roundness estimates.
- External mask contours cannot distinguish soft materials from hard furniture edges.
- Geometry filtering is not a safety classification and should not be shown as safe or dangerous.

Additional Stage 3.5 limitations:

- Normalized categories are deterministic label cleanup, not a second model classification pass.
- Ambiguous labels become `unknown_furniture`, which is safer for later analysis but less specific.
- Mask quality statuses are heuristic review aids, not calibrated confidence estimates.
- Boundary validation identifies image-edge ambiguity but cannot recover cropped geometry.
- `valid_candidate` means the image-space candidate passed current heuristics; it does not mean the corner is physically sharp or unsafe.
- Stage 4 should combine these fields with object-specific and spatial reasoning only after further validation.
