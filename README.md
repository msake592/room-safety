# Room Safety

Room Safety is a computer vision project that analyzes indoor images and identifies objects that may pose a safety risk for young children. It combines object detection, image segmentation, and a rule-based risk engine to generate simple safety assessments from a single image.

The current version focuses on children between the ages of 2 and 6 and demonstrates how AI models can be integrated into a lightweight API service.

---

## Features

- Detects potentially dangerous objects in indoor environments
- Segments detected objects for more accurate localization
- Evaluates detected objects using a rule-based risk engine
- Returns risk level, explanation, and safety recommendation (in Turkish)
- Returns an annotated result image with masks for risky objects only
- Returns an empty result (not an error) when no hazard is found
- REST API built with FastAPI and a React + Vite web interface
- Docker support and Cloud Run deployment via GitHub Actions

---

## How It Works

The analysis pipeline follows these steps:

1. An image is uploaded to the API.
2. Grounding DINO detects the objects listed in `app/config.py`.
3. Detections are filtered by score and class-aware NMS.
4. The detected objects are passed to the risk engine.
5. The risk engine evaluates each object according to predefined safety rules in `config/risk_rules.json`.
6. SAM2 generates segmentation masks only for objects that matched a risk rule.
7. A structured JSON response and an annotated result image are returned.

If nothing hazardous is detected, SAM2 is skipped, the original image is returned as the result image, and `risks` is an empty list.

---

## Tech Stack

### Backend

- FastAPI
- Python

### Frontend

- React
- Vite
- TypeScript

### Computer Vision

- Grounding DINO
- SAM2
- PyTorch
- Hugging Face Transformers
- OpenCV

---

## Project Structure

```text
room-safety/
│
├── app/
│   ├── risk_engine/      # label normalization + rule-based risk engine
│   ├── schemas/          # Pydantic request/response models
│   ├── services/         # Grounding DINO + SAM2 analysis pipeline
│   ├── config.py         # hazard labels used to build the detection prompt
│   └── main.py           # FastAPI app
│
├── config/
│   └── risk_rules.json   # risk rules (one rule per hazard category)
├── experiments/
│   └── corner_detection/ # experimental sharp-corner analysis (not in the API yet)
├── frontend/             # React + Vite web interface
├── tests/
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## API

### Health Check

```http
GET /health
```

Returns the current API status.

### Analyze Image

```http
POST /analyze
```

Uploads a JPEG or PNG image (max 10 MB) and returns detected objects together with their risk evaluation.

- `detections`: all objects found by Grounding DINO.
- `risks`: detections that matched a risk rule, with level, score, reason, and recommendation.
- `result_image_url`: annotated image, served from `GET /analysis-results/{request_id}/result.jpg`.
- `furniture`: furniture found by a separate Grounding DINO pass (labels in `FURNITURE_LABELS`, `app/config.py`), with a normalized category. Each furniture item also carries `mask_quality` and `corners`: image-space corner candidates (position, angle, convexity, roundness estimate, validation status) extracted from its SAM2 mask by `app/services/corner_analysis_service.py`. A corner candidate is not a claim that the corner is physically sharp.

Example response (abridged):

```json
{
  "image_name": "room.jpg",
  "detection_count": 1,
  "detections": [{ "label": "knife", "score": 0.91, "box": [10.0, 20.0, 80.0, 90.0] }],
  "risk_count": 1,
  "risks": [
    {
      "label": "knife",
      "display_label": "Knife",
      "score": 0.91,
      "box": [10.0, 20.0, 80.0, 90.0],
      "rule_id": "sharp_object_knife",
      "risk_level": "high",
      "risk_score": 90,
      "reason": "...",
      "recommendation": "...",
      "target_group": "children_2_6"
    }
  ],
  "result_image_url": "/analysis-results/<request_id>/result.jpg"
}
```

A room without any hazard returns `200` with `"detections": []` and `"risks": []`.

Errors use the shape `{"error": {"code": "...", "message": "..."}}` with codes `UNSUPPORTED_MEDIA_TYPE`, `INVALID_IMAGE`, `FILE_TOO_LARGE`, and `ANALYSIS_FAILED`.

### Furniture corner risks

Furniture corners produce risks through `furniture_corner` in `config/risk_rules.json`: a category prior (`base_score` per rule) plus a geometry modifier. Geometry only counts when the mask quality is `acceptable` and at least one `valid_candidate` convex corner exists (`geometry_confidence: high`): sharp-looking corners add `sharp_corner_bonus`, rounded ones apply `rounded_corner_penalty`. Otherwise only the category prior applies. Risks are returned in `risks` with `risk_type: "furniture_corner"` and a `corner_evidence` summary, and are marked on the result image. Cabinets and shelves have a low-prior rule, so they only produce a risk when a sharp corner is verified in the photo. Rules may set an optional `min_detection_score` (used for knives and tables/desks to cut false alarms; values are estimates until calibrated). The thresholds were set from a handful of masks and need recalibration on a labelled set.

### Adding a hazard

1. Add the label to `DANGEROUS_OBJECT_LABELS` in `app/config.py`.
2. Add a category in `app/risk_engine/labels.py`.
3. Add a rule in `config/risk_rules.json`.

`tests/test_detection_config.py` fails if a prompt label has no rule or a rule can never be reached.

---

## Running Locally

### Option 1 – Python

Clone the repository.

```bash
git clone <repository-url>
cd room-safety
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it.

Windows

```bash
.venv\Scripts\activate
```

macOS / Linux

```bash
source .venv/bin/activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Start the API.

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```
http://127.0.0.1:8000
```

Swagger UI:

```
http://127.0.0.1:8000/docs
```

Run the tests.

```bash
pytest
```

Run the frontend (separate terminal).

```bash
cd frontend
npm install
npm run dev
```

---

### Option 2 – Docker

Build the Docker image.

```bash
docker build -t room-safety .
```

Run the container.

```bash
docker run -p 8000:8000 room-safety
```

---

## Current Limitations

- Currently optimized for indoor environments.
- Focuses only on safety rules for children aged 2–6.
- Uses predefined safety rules instead of a learned risk model.
- Risk scores depend only on the object type, not on its position or reach.

---

## Roadmap

- [x] Build a frontend application
- [x] Deploy the API to the cloud
- [x] Add dangerous corner detection (furniture corner risks; research snapshot in `experiments/corner_detection/`)
- [ ] Expand the rule set for more household hazards
- [ ] Support additional target groups

---

## Motivation

This project was built to explore the combination of modern computer vision models with a practical rule-based decision system. Instead of only detecting objects, the goal is to provide meaningful safety information that can be consumed through a simple API.

---

## Acknowledgements

This project uses the following open-source models:

- Grounding DINO
- SAM2
- FastAPI
- Hugging Face Transformers
- PyTorch

  <img width="965" height="446" alt="test" src="https://github.com/user-attachments/assets/381bcbb4-009e-4e61-b381-06dd9cfdc1b5" />
<img width="965" height="446" alt="image" src="https://github.com/user-attachments/assets/4de2ab2b-6805-47ca-be5c-d9b4ee2ae3e3" />

