# VERDANT AI — Plant Intelligence & Recovery Platform

VERDANT AI is a full-stack plant health screening and recovery-tracking platform powered by **Google Gemini Vision**, supported by a server-controlled agricultural care knowledge base and conservative OpenCV-based visual progression analysis.

The platform helps users screen plant leaf images, understand potential health concerns, access verified care guidance where available, and monitor visual changes over time.

---

## 1. Project Overview

### The Problem

Many plant disease detection applications accept almost any uploaded image, provide misleading confidence percentages, and generate unverified treatment recommendations. Such systems can contribute to incorrect diagnoses, inappropriate treatments, and a lack of reliable ways to monitor plant health over time.

### The Solution

VERDANT AI addresses these challenges through transparent AI-powered screening, verified care information, and structured recovery tracking.

### What VERDANT AI Does

1. **Screens plant leaf images using Gemini Vision:** Validates image format, file size (up to 10 MB), resolution (minimum 128 × 128), and image quality before sending images to the Gemini Developer API through the FastAPI backend.
2. **Identifies plants and visible symptoms:** Provides plant identification, possible species, crop type, visible symptoms, possible conditions, qualitative certainty, and plain-language explanations.
3. **Handles uncertainty responsibly:** Non-plant, poor-quality, and ambiguous images are handled through dedicated failure and inconclusive states rather than forced diagnoses.
4. **Provides verified care guidance:** Recommendations are retrieved only from matching entries in the curated agricultural knowledge base. Gemini is not permitted to invent pesticide dosages or chemical treatment instructions.
5. **Tracks visual progression:** Stores plant profiles, scans, care notes, and follow-up observations in SQLite, comparing follow-up images against an immutable baseline using conservative OpenCV metrics.

### Key Differentiators

- **Gemini Vision-powered screening:** Uses the official `google-genai` SDK and Gemini Developer API.
- **Responsible AI handling:** Uses qualitative certainty levels instead of fabricated confidence percentages.
- **Server-gated agricultural knowledge:** Care recommendations are restricted to a curated knowledge base covering 15 verified Tomato, Potato, and Bell Pepper classes.
- **Safety-focused recommendations:** Strict response validation and server-side safety checks prevent unsupported chemical and dosage instructions.
- **Conservative recovery tracking:** Requires explicit same-leaf confirmation and image comparability checks before reporting visual changes.
- **Live system health monitoring:** Reports the operational status of the AI provider, scanner, care knowledge base, and recovery database.

---

## 2. Key Features

### AI Plant Screening (`#scanner`)

- Upload JPEG, PNG, or WebP leaf images.
- Supports images up to 10 MB and a minimum resolution of 128 × 128 pixels.
- Drag-and-drop uploads and camera capture.
- Built-in sample images for affected and healthy leaves.
- Returns:
  - Plant identification
  - Possible species and crop type
  - Visible symptoms
  - Possible plant health condition
  - Qualitative certainty: High, Medium, or Low
  - Plain-language explanation
  - Image quality warnings
  - Processing latency
- Dedicated handling for:
  - Non-plant images
  - Poor-quality images
  - Inconclusive assessments
  - Low-certainty results
  - API errors and provider failures

### Curated Agricultural Care Knowledge Base

The platform uses a server-controlled knowledge base named `mvp15_care_v1`, containing 15 verified classes.

| Crop | Supported classes |
|---|---|
| Bell Pepper (2) | Bacterial_spot, healthy |
| Potato (3) | Early_blight, Late_blight, healthy |
| Tomato (10) | Bacterial_spot, Early_blight, Late_blight, Leaf_Mold, Septoria_leaf_spot, Spider_mites Two-spotted_spider_mite, Target_Spot, Tomato_Yellow_Leaf_Curl_Virus, Tomato_mosaic_virus, healthy |

- Care guidance is returned only when a matching verified knowledge-base entry exists.
- Other plant species and unmatched conditions can still receive a visual assessment, but the platform clearly communicates when verified care guidance is unavailable.
- Healthy assessments receive routine cultivation guidance instead of disease treatment recommendations.
- Chemical dosages and unsupported pesticide instructions are excluded.

### Persistent Plant Management (`#plants`)

- Create, view, edit, and delete saved plant profiles.
- Backend-powered CRUD operations through the FastAPI API.
- Link saved plants to recovery journeys and associated scans.
- Create new saved plant profiles directly from the scanner.
- Deleting a plant cascades its associated recovery journeys and notes while preserving historical scans with an unlinked plant reference.

### Recovery Tracking (`#recovery`)

- Start eligible recovery journeys for supported, conclusive disease assessments.
- Upload follow-up images of the same leaf.
- Requires explicit same-leaf confirmation.
- Maintains an immutable baseline image for comparison.
- Stores follow-up observations and care notes.
- Supports active and completed recovery journeys.
- Uses idempotency keys to prevent duplicate follow-up submissions.

The OpenCV comparison engine evaluates:

- `leaf_mask_coverage`
- `green_tissue_ratio`
- `discolored_area_pct`
- `lesion_region_count`
- `mean_brightness`
- `blur_score`

Possible progression outcomes include:

- `baseline_only`
- `visual_improvement_observed`
- `visual_deterioration_observed`
- `inconclusive`
- `not_eligible`

These outcomes describe visible image measurements, not confirmed biological recovery or treatment effectiveness.

### Backend-Backed Dashboard (`#dashboard`)

Displays information retrieved from the SQLite recovery database:

- Saved Plants
- Active Journeys
- Completed Journeys
- Linked Scans
- Saved plant cards
- Recent plant-linked scans
- Recovery progression overview

Browser-local sample records and care reminders are kept separate from backend database statistics.

### Care Calendar

- Manage care reminders through the browser.
- Reminders are stored locally using browser storage.
- Local reminders are associated with the signed-in browser account.
- Reminders are not currently synchronized across devices.

### Live System Health Indicator

The application periodically polls `GET /health` to monitor:

- Gemini Vision configuration and model
- Scanner readiness
- Care knowledge base availability and version
- SQLite database readiness

The status indicator communicates whether the platform is ready, degraded, offline, or missing required configuration.

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript 5.7, Vite 8.1.7 |
| Styling | Tailwind CSS v4, Framer Motion |
| UI Components | Lucide React, Radix Dialog, Sonner |
| Charts | Recharts 3 |
| Backend | Python, FastAPI, Uvicorn |
| Validation | Pydantic v2, python-multipart |
| AI Vision | Google Gemini Developer API, official `google-genai` SDK |
| Image Processing | Pillow, NumPy, OpenCV |
| Database | SQLite |
| Image Storage | Local disk storage |
| Authentication | Google Identity Services, backend ID-token verification, secure session cookies |
| Browser Storage | localStorage for local preferences and care reminders |

---

## 4. System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite Frontend"]
    API["FastAPI Backend"]
    AUTH["Google Authentication\n& Session Validation"]
    VAL["Image Validation &\nPreprocessing"]
    GEM["Gemini Vision API\nGoogle Gemini Developer API"]
    LINT["Pydantic Response Validation\n& Safety Checks"]
    KB["Curated Care Knowledge Base\nmvp15_care_v1"]
    CV["OpenCV Visual Metrics\n& Progression Engine"]
    DB["SQLite Database\n& Local Image Storage"]

    UI --> AUTH
    UI -->|"Scan & Recovery API"| API
    API --> AUTH
    API --> VAL
    VAL --> GEM
    GEM --> LINT
    LINT --> KB
    API --> CV
    API --> DB
    CV --> DB
```

### Core Backend API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /` | API root status |
| `GET /health` | Live backend and service health |
| `POST /api/scan/validate` | Image format, size, resolution, and blur validation |
| `POST /api/scan/predict` | Gemini Vision assessment and knowledge-base-gated care guidance |
| `GET /api/knowledge/classes` | Metadata for the 15 verified knowledge-base classes |
| `POST /api/plants` | Create a plant profile |
| `GET /api/plants` | Retrieve saved plants |
| `GET /api/plants/{id}` | Retrieve an individual plant and associated information |
| `PATCH /api/plants/{id}` | Update a plant profile |
| `DELETE /api/plants/{id}` | Delete a plant profile |
| `POST /api/journeys` | Start a recovery journey |
| `GET /api/journeys` | Retrieve recovery journeys |
| `GET /api/journeys/{id}` | Retrieve an individual recovery journey |
| `POST /api/journeys/{id}/follow-ups` | Submit a follow-up scan and compare visual progression |
| `POST /api/journeys/{id}/notes` | Add a recovery care note |
| `DELETE /api/journeys/{id}/notes/{note_id}` | Delete a care note |
| `PATCH /api/journeys/{id}/status` | Update journey status |
| `GET /api/recovery/images/{scan_id}` | Securely stream a stored recovery image |

---

## 5. Installation and Setup

### Prerequisites

- Node.js and npm or pnpm
- Python 3.10 or later
- A Google Gemini Developer API key
- A Google OAuth Web Client ID for Google sign-in

No GPU, PyTorch installation, or local machine-learning model weights are required.

### 1. Clone the Repository

```powershell
git clone https://github.com/vishwanbadgujar/Verdant-AI.git
cd "Verdant-AI"
```

### 2. Install Frontend Dependencies

```powershell
npm install
```

Alternatively, use:

```powershell
pnpm install
```

### 3. Create the Python Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file using `.env.example` as a reference.

Never commit `.env` or expose API keys in frontend environment variables.

| Variable | Side | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Backend | Required for scanning | Gemini Developer API key |
| `GEMINI_MODEL` | Backend | `gemini-3.5-flash-lite` | Configurable Gemini model |
| `GEMINI_TIMEOUT_SECONDS` | Backend | `25` | Gemini request timeout |
| `GEMINI_MAX_IMAGE_EDGE` | Backend | `1024` | Maximum preprocessed image edge |
| `GOOGLE_CLIENT_ID` | Backend | Required for Google authentication | Google OAuth Web Client ID |
| `VITE_GOOGLE_CLIENT_ID` | Frontend | Required for Google sign-in | Public Google OAuth Web Client ID |
| `VITE_API_BASE_URL` | Frontend | `http://127.0.0.1:8000` | FastAPI backend URL |
| `PORT` | Frontend | `8443` | Vite development server port |
| `VERDANT_KB_PATH` | Backend | `backend/app/knowledge/mvp_15_care.json` | Optional care knowledge-base path |
| `VERDANT_RUNTIME_DIR` | Backend | `backend/data/runtime` | SQLite and uploaded-image storage directory |
| `CORS_ORIGINS` | Backend | Local frontend origins | Explicitly allowed frontend origins |

### 5. Start the Backend

Open a PowerShell terminal from the repository root:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"

Set-Location backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

Health check:

`http://127.0.0.1:8000/health`

The backend can start without a Gemini API key in degraded mode, but scanning will return HTTP 503 until the required configuration is available.

### 6. Start the Frontend

Open a second PowerShell terminal from the repository root:

```powershell
npm run dev
```

Frontend:

`http://localhost:8443`

The backend CORS configuration must allow the frontend origin.

---

## 6. Verification

### Frontend Type Checking

```powershell
npm run typecheck
```

### Frontend Production Build

```powershell
npm run build
```

### Backend Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -t backend
```

These tests use mocked Gemini interactions and do not require live API quota.

### Recovery Simulation

```powershell
.\.venv\Scripts\python.exe backend/scripts/simulate_recovery.py --help
```

The simulation harness is intended for developer testing and does not modify normal application runtime data.

---

## 7. Usage Guide

1. **Sign in:** Use Google sign-in to access protected application features.
2. **Check system status:** Inspect the header health indicator for Gemini Vision, scanner, knowledge base, and database readiness.
3. **Create a saved plant:** Open My Plants or use the new saved plant option inside the scanner.
4. **Scan a leaf:** Upload a JPEG, PNG, or WebP image, capture one using the camera, or use a built-in sample image.
5. **Review the assessment:** Examine plant identification, symptoms, possible conditions, qualitative certainty, and the explanation.
6. **Review care guidance:** When a verified knowledge-base class matches the assessment, review the associated source-backed care recommendations.
7. **Start recovery tracking:** For eligible supported disease assessments, link the result to a saved plant and start a recovery journey.
8. **Upload follow-up images:** Photograph the same leaf and explicitly confirm that it is the same leaf.
9. **Monitor visual progression:** Review the OpenCV comparison results, add care notes, and manage the journey status.

---

## 8. Responsible AI, Security and Limitations

### AI Assessment and Uncertainty

- Gemini Vision provides visual assessments, not confirmed laboratory or agronomic diagnoses.
- Certainty is qualitative: High, Medium, or Low.
- The platform does not present uncalibrated confidence percentages as diagnostic probabilities.
- Non-plant, poor-quality, and ambiguous images are handled conservatively.

### Verified Care Guidance

- Detailed care guidance is limited to the 15 verified Tomato, Potato, and Bell Pepper classes in `mvp_15_care_v1`.
- Other plant species and unmatched conditions may receive visual assessments without corresponding verified care recommendations.
- Gemini is not used to generate independent pesticide prescriptions or dosages.
- Care recommendations are served from the curated knowledge base and undergo server-side safety checks.

### Recovery Comparison Limitations

- Follow-up comparisons require explicit same-leaf confirmation.
- Image comparability checks consider brightness, blur, leaf coverage, and geometric view continuity.
- Visual progression labels describe changes in image measurements only.
- They do not establish biological recovery, disease cure, or treatment effectiveness.

### Security and Privacy

- The Gemini API key is kept on the backend and is never exposed to the browser.
- Google ID tokens are verified by the backend.
- Authenticated application data is scoped to the signed-in user.
- Session tokens are stored as hashes server-side and delivered through secure, HttpOnly cookies.
- Recovery image access is authenticated and uses path-containment checks.
- Uploaded leaf images are sent from the backend to the Google Gemini Developer API for visual assessment.
- Gemini requests use `store=False`.
- Provider errors are handled without exposing secrets.

### Authentication and Browser-Local Features

- Google sign-in provides backend-verified authentication for protected application features.
- Care Calendar reminders and local profile preferences remain browser-local.
- Care reminders are not currently synchronized across devices.
- Dashboard scan statistics focus on scans linked to saved plants.

### Hosting and Persistence

The application uses SQLite and local disk image storage.

On ephemeral hosting environments, including the Render free tier, locally stored database records and uploaded recovery images may be lost following a restart or redeployment.

For persistent production storage, use a persistent disk or migrate to managed database and object-storage services.

### External API Dependency

- Gemini Developer API availability, quotas, and rate limits affect scanning.
- HTTP 429, 502, 503, and 504 responses are handled through dedicated error states.
- The platform requires a valid backend Gemini API key for live AI screening.

### Agricultural Safety

VERDANT AI is an informational plant-screening and monitoring platform. It does not replace professional agricultural diagnosis.

Users should consult qualified agronomists or local agricultural extension services, such as Krishi Vigyan Kendras (KVKs) in India, before applying chemical products.

---

## 9. Project Structure

```text
VERDANT AI/
├── src/
│   ├── App.tsx
│   ├── Dashboard.tsx
│   ├── Scanner.tsx
│   ├── Plants.tsx
│   ├── Recovery.tsx
│   ├── Calendar.tsx
│   ├── Account.tsx
│   ├── Public.tsx
│   ├── api.ts
│   ├── store.ts
│   ├── index.css
│   └── components/
│       └── SystemHealth.tsx
│
├── public/
│   ├── leaf0.webp
│   ├── leaf1.webp
│   ├── leaf2.webp
│   └── p0.webp
│
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── scan.py
│   │   │   ├── knowledge.py
│   │   │   └── recovery.py
│   │   ├── knowledge/
│   │   │   └── mvp_15_care.json
│   │   └── services/
│   │       ├── gemini_vision_service.py
│   │       ├── care_knowledge_service.py
│   │       ├── image_service.py
│   │       ├── image_storage_service.py
│   │       ├── preprocessing_service.py
│   │       ├── visual_metrics_service.py
│   │       ├── recovery_comparison_service.py
│   │       ├── recovery_repository.py
│   │       └── recovery_service.py
│   ├── data/
│   │   └── runtime/
│   ├── scripts/
│   │   └── simulate_recovery.py
│   └── tests/
│
├── .env.example
├── .gitignore
├── package.json
├── vite.config.ts
└── README.md
```

---

## 10. Author

**Vishwa Namdeo Badgujar**

B.Tech — Computer Science and Engineering  
Specialization: Cybersecurity and Digital Forensics

**GitHub:** [@vishwanbadgujar](https://github.com/vishwanbadgujar)

**Project Repository:** [VERDANT AI](https://github.com/vishwanbadgujar/Verdant-AI)

---

*VERDANT AI — Making plant health screening more transparent, responsible, and trackable.*
