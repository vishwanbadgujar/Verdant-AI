# VERDANT AI — Plant Intelligence & Recovery Platform

> **CrackleHacks Hackathon Submission · Theme: Plants**

VERDANT AI is a full-stack plant leaf screening and recovery-tracking platform powered by **Google Gemini Vision** (`google-genai`, Gemini Developer API), backed by a **server-gated curated agricultural care knowledge base** (`mvp15_care_v1`) and **conservative OpenCV visual progression metrics** stored locally in SQLite.

---

## 1. Project Overview

### The Problem
Many plant-disease apps accept any uploaded photo (even a non-plant or blurry object), force a confident-sounding disease percentage, and return unverified chemical instructions — leading to misdiagnosis, wasted treatments, and no structured way to monitor a plant over time.

### What VERDANT AI Does
1. **Screens leaf photos via Gemini Vision:** Validates image format, size (`<= 10 MB`), resolution (`>= 128 x 128`), and blur before calling the Gemini Developer API from FastAPI (`GEMINI_API_KEY` stays strictly server-side).
2. **Identifies plants & visible symptoms honestly:** Returns plant name, possible species, crop type, visible symptoms, possible condition, qualitative certainty (`high`, `medium`, or `low` — **no invented confidence percentages**), and a plain-language explanation. Non-plant, poor-quality, and ambiguous images fail closed.
3. **Withholds unverified advice:** Disease care guidance is returned **only** when a matching verified entry exists in `backend/app/knowledge/mvp_15_care.json` (15 supported Tomato, Potato, and Bell Pepper classes). Gemini is strictly prohibited from inventing pesticides, chemical treatments, or dosages, and server-side safety linting blocks disallowed prose.
4. **Tracks visual recovery longitudinally:** Persists real plant profiles, scans, care notes, and follow-up observations in SQLite with local disk image storage, comparing follow-ups against an immutable baseline using deterministic OpenCV metrics and explicit same-leaf confirmation.

### Key Differentiators
- **Gemini Vision Primary Scanner:** Analyzes any plant leaf photo via the official `google-genai` Interactions API (`v1beta`, `store=False`, automatic HTTP retries disabled with `attempts=1`).
- **Strict Safety & Anti-Dosage Gating:** Rejects invalid/oversized uploads before calling Gemini, validates responses against a strict Pydantic schema (`extra="forbid"`), redacts secrets from errors, and blocks disallowed chemical/dosage prose.
- **Server-Gated Care Knowledge Base (`mvp15_care_v1`):** Curated agricultural extension references (TNAU Agritech Portal primary; UC IPM, Cornell Vegetables, UW–Madison Extension, UF/IFAS Extension supplementary) with zero fabricated pesticide dosages.
- **Conservative Recovery Comparison Engine:** Requires explicit same-leaf confirmation (`same_leaf_confirmed`) and image comparability checks (brightness, blur, leaf coverage, geometric view continuity) before reporting visible metric changes — never inventing biological recovery scores.
- **Live System Health Indicator:** Polls `GET /health` to verify Gemini configuration, scanner readiness, care KB loading, and SQLite database readiness in real time.

---

## 2. Key Features

- **AI Plant Screening (`#scanner`)**
  - Upload JPEG, PNG, or WebP leaf photos (up to `10 MB`, minimum `128 × 128`), drag-and-drop, camera capture, or built-in sample leaf buttons (`Affected` / `Healthy`).
  - Returns plant identification, possible species, crop type, visible symptoms, possible condition, qualitative certainty (`High` / `Medium` / `Low`), explanation, blur/quality warnings, and latency.
  - Dedicated states for **non-plant images**, **poor image quality** (retake guidance), **inconclusive / low-certainty** assessments, and HTTP error responses (`429` quota exceeded, `503` missing API key, `504` timeout, `502` provider/malformed response).
- **Care Knowledge Base Scope (`15` Verified Classes)**
  - **Bell Pepper (`2`):** `Bacterial_spot`, `healthy`
  - **Potato (`3`):** `Early_blight`, `Late_blight`, `healthy`
  - **Tomato (`10`):** `Bacterial_spot`, `Early_blight`, `Late_blight`, `Leaf_Mold`, `Septoria_leaf_spot`, `Spider_mites Two-spotted_spider_mite`, `Target_Spot`, `Tomato_Yellow_Leaf_Curl_Virus`, `Tomato_mosaic_virus`, `healthy`
  - Other plant species and unmatched conditions still receive Gemini's visual assessment, with a clear notice that verified care guidance is unavailable.
  - Healthy assessments display routine cultivation guidance rather than disease treatment.
- **Persistent Plant Management (`#plants`) & Scanner Linking**
  - Full backend CRUD (`/api/plants`) with create, view, edit, and delete (cascades journeys/notes while retaining historical scans with `plant_id = NULL`).
  - Scanner clearly separates **Saved plants (persistent recovery)** from browser-local sample plants and lets users create a new saved backend plant inline (`+ New saved plant`).
- **Recovery Tracking & Visual Progression (`#recovery`, `#journey/api:<id>`)**
  - Only eligible, non-healthy, conclusive Tomato/Potato/Bell Pepper disease assessments can start a persistent recovery journey (`POST /api/journeys`).
  - Follow-up scans (`POST /api/journeys/{id}/follow-ups`) reject non-plant images, store inconclusive/poor-quality follow-ups as unverified (`inconclusive`), withhold automated care guidance on `diagnosis_changed`, and compute OpenCV metrics (`leaf_mask_coverage`, `green_tissue_ratio`, `discolored_area_pct`, `lesion_region_count`, `mean_brightness`, `blur_score`).
  - Idempotency-key replay support (`Idempotency-Key` request header, `X-Idempotency-Replayed` CORS-exposed response header).
  - Care notes CRUD and journey status toggling (`active` / `completed`).
- **Live Backend-Backed Dashboard (`#dashboard`)**
  - Displays real SQLite counts (`Saved Plants`, `Active Journeys`, `Completed Journeys`, `Linked Scans`), saved plant cards, recent plant-linked scans with status badges, and a recovery-progression overview chart driven by `GET /api/plants`, `GET /api/plants/{id}`, and `GET /api/journeys`.
  - Clearly distinguishes browser-local `Care Reminders` and excludes localStorage sample records from backend counts.
- **Live System Health Indicator (Header)**
  - Polls `GET /health` every `30s` (with `5s` timeout, non-overlapping requests, and clean unmount cancellation) and reports status for **Gemini Vision AI** (`gemini_configured`, `gemini_model`), **Scanner readiness** (`scanner_ready`), **Plant care knowledge base** (`kb_loaded`, `kb_version`), and **SQLite recovery database** (`db_ready`).

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React `19`, TypeScript `5.7`, Vite `8.1.7`, Tailwind CSS `v4` (`@tailwindcss/vite`), Framer Motion, Lucide React, Recharts `3`, Sonner, Radix Dialog |
| **Backend** | Python (`3.10+`; `3.14.5` verified locally), FastAPI, Uvicorn, Pydantic v2, `python-multipart` |
| **AI Vision** | Google Gemini Developer API via official `google-genai` SDK (default model: `gemini-3.5-flash-lite`) |
| **Computer Vision** | Pillow, NumPy, OpenCV (`opencv-python`) for image validation, preprocessing, and visual progression metrics |
| **Persistence** | SQLite (Python stdlib `sqlite3`) + local disk image storage (`backend/data/runtime/`) |
| **Browser Storage (Local-Only)** | `localStorage` retained strictly for local profile preferences, Care Calendar reminders, and clearly labeled legacy demo records |

---

## 4. Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite Frontend\n(localhost:8443)"]
    API["FastAPI Backend\n(127.0.0.1:8000)"]
    VAL["Image Validation &\nEXIF Prep (Pillow/OpenCV)"]
    GEM["Gemini Vision API\n(google-genai, v1beta, store=False)"]
    LINT["Strict Pydantic Schema &\nAnti-Dosage Safety Lint"]
    KB["Care Knowledge Base\n(mvp15_care_v1, 15 classes)"]
    CV["OpenCV Visual Metrics &\nProgression Engine"]
    DB["SQLite DB +\nLocal Image Storage"]

    UI -->|"POST /api/scan/predict"| API
    UI -->|"GET /health"| API
    UI -->|"/api/plants & /api/journeys"| API
    API --> VAL --> GEM --> LINT --> KB
    API --> CV --> DB
    API --> DB
```

### Core Backend API Endpoints
| Method & Path | Purpose |
|---|---|
| `GET /` | API root status check (`provider: "gemini_vision"`) |
| `GET /health` | Live status for Gemini config, model ID, scanner readiness, care KB, and SQLite DB |
| `POST /api/scan/validate` | Image format, size, resolution, and blur validation |
| `POST /api/scan/predict` | Image validation + Gemini Vision assessment + KB-gated `care_guidance` |
| `GET /api/knowledge/classes` | Metadata-only list of the 15 verified KB classes |
| `POST /api/plants`, `GET /api/plants`, `GET /api/plants/{id}`, `PATCH /api/plants/{id}`, `DELETE /api/plants/{id}` | Persistent plant profile CRUD |
| `POST /api/journeys`, `GET /api/journeys`, `GET /api/journeys/{id}` | Start and inspect recovery journeys (multipart upload + `Idempotency-Key`) |
| `POST /api/journeys/{id}/follow-ups` | Upload follow-up scan with `same_leaf_confirmed` & progression comparison |
| `POST /api/journeys/{id}/notes`, `DELETE /api/journeys/{id}/notes/{note_id}` | Recovery care notes |
| `PATCH /api/journeys/{id}/status` | Toggle journey status (`active` / `completed`) |
| `GET /api/recovery/images/{scan_id}` | Safe, containment-checked image streaming |

---

## 5. Installation & Setup (Windows PowerShell)

> **Prerequisites:** Node.js + `pnpm` (or `npm`), Python `3.10+`, and a **Gemini Developer API key** (`GEMINI_API_KEY`). No GPU, PyTorch install, or local model weights are required.

### 1. Frontend Setup
From the repository root:
```powershell
pnpm install
```
*(Or `npm install`.)*

### 2. Backend Virtual Environment & Dependencies
From the repository root:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 3. Environment Configuration
Copy `.env.example` to `.env` (or export variables directly in your shell). **Never commit `.env` or real API keys.**

| Variable | Side | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | Backend | *(required for scanning)* | Gemini Developer API key (read strictly from backend env; never logged or exposed to the browser) |
| `GEMINI_MODEL` | Backend | `gemini-3.5-flash-lite` | Configurable Gemini Vision model ID |
| `GEMINI_TIMEOUT_SECONDS` | Backend | `25` | Timeout in seconds for Gemini API requests |
| `GEMINI_MAX_IMAGE_EDGE` | Backend | `1024` | Max resized edge in pixels before uploading to Gemini |
| `VITE_API_BASE_URL` | Frontend | `http://127.0.0.1:8000` | FastAPI base URL |
| `PORT` | Frontend (Vite) | `8443` | Dev/preview server port |
| `VERDANT_KB_PATH` | Backend | `backend/app/knowledge/mvp_15_care.json` | Optional override for care knowledge base JSON |
| `VERDANT_RUNTIME_DIR` | Backend | `backend/data/runtime` | SQLite DB & uploaded images directory |
| `CORS_ORIGINS` | Backend | `http://localhost:8443,http://127.0.0.1:8443` | Comma-separated explicit allowed frontend origins (e.g. `https://your-app.vercel.app`); wildcards (`*`) are rejected because credentials are enabled |

### 4. Start Backend & Frontend
Open **two PowerShell terminals** from the repository root.

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
Set-Location backend
..\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify health at `http://127.0.0.1:8000/health` or interactive API docs at `http://127.0.0.1:8000/docs`. If `GEMINI_API_KEY` is unset, the backend still starts safely in degraded mode (`gemini_configured: false`, `scanner_ready: false`) and returns HTTP `503` on scan requests.

**Terminal 2 — Vite Frontend (`http://localhost:8443`):**
```powershell
pnpm dev
```
*(Or `npm run dev`.)* CORS on the backend allows `http://localhost:8443` and `http://127.0.0.1:8443`.

### 5. Verification Commands
```powershell
# Frontend typecheck & production build
npm run typecheck
npm run build

# Backend unit & integration tests (offline, mocked Gemini calls — no API quota used)
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -t backend

# Developer-only recovery simulation harness (isolated, zero DB/runtime writes)
.\.venv\Scripts\python.exe backend/scripts/simulate_recovery.py --help
```

---

## 6. Usage Guide

1. **Check System Status:** Click the header status pill (**AI Ready** / **Key Missing** / **Degraded** / **Offline**) to inspect Gemini Vision, Scanner readiness, Care KB (`mvp15_care_v1`), and SQLite DB status.
2. **Create a Saved Plant Profile:** Open **My Plants** (`#plants`) — or click **`+ New saved plant`** inside the **AI Scanner** — to create a persistent backend plant profile.
3. **Scan a Leaf (`#scanner`):** Upload a leaf photo (JPEG, PNG, or WebP, ≤ 10 MB), use the camera option, or select one of the built-in sample images (`Affected` / `Healthy`).
4. **Inspect the Report:** Review plant identification, visible symptoms, qualitative certainty (`High` / `Medium` / `Low`), explanation, and — when a verified KB class matches — source-cited care guidance.
5. **Start Recovery Tracking:** On an eligible Tomato, Potato, or Bell Pepper disease assessment, select (or create) a saved backend plant profile and click **Start recovery tracking**.
6. **Track Progress (`#recovery`):** Open `#journey/api:<id>`, log care notes, upload follow-up photos of the **same leaf** with explicit confirmation, and inspect OpenCV visual progression metrics (`baseline_only`, `visual_improvement_observed`, `visual_deterioration_observed`, `inconclusive`, or `not_eligible`).

---

## 7. Responsible AI & Current Limitations

- **External API dependency & privacy:** Leaf images uploaded for scanning are sent from the FastAPI backend to the Google Gemini Developer API (`store=False`). Free/paid tier rate limits and quotas apply (`HTTP 429` returned cleanly if exceeded).
- **Qualitative certainty only:** Gemini outputs `high`, `medium`, or `low` qualitative certainty — never calibrated probabilities, confidence percentages, or confirmed agronomic/laboratory diagnoses.
- **Care guidance scope:** While Gemini Vision can visually inspect **any** plant leaf, curated care guidance is strictly limited to the **15 verified Tomato, Potato, and Bell Pepper classes** in `backend/app/knowledge/mvp_15_care.json`. Unmatched plants/conditions explicitly state that verified care guidance is unavailable.
- **Persistent recovery scope:** Disease-specific recovery journeys currently require a verified Tomato, Potato, or Bell Pepper disease class to preserve compatibility with the existing SQLite schema (`recovery_journeys` constraint).
- **Visual progression ≠ cure:** OpenCV progression labels describe visible image measurements only — never proof of biological recovery, cure, or treatment efficacy.
- **No chemical prescriptions:** Educational guidance omits pesticide dosages and spray schedules. Consult a qualified agronomist or local agricultural extension service (e.g., KVK in India) before applying any chemical product.
- **Local-only auth & reminders:** Sign-in/profile screens and Care Calendar reminders are browser-local only (not cloud-authenticated or synced to SQLite). No global `GET /api/scans` endpoint exists yet, so Dashboard shows scans linked to saved plants.
- **Ephemeral storage on free cloud hosting:** SQLite (`verdant.db`) and uploaded recovery images (`backend/data/runtime/uploads/`) live on the local filesystem. On ephemeral hosts such as Render's free tier, restarts and redeploys reset saved plants, journeys, notes, and uploaded images. For persistent cloud storage, attach a paid Persistent Disk and set `VERDANT_RUNTIME_DIR` (or migrate to managed Postgres + object storage).

---

## 8. Project Structure

```text
VERDANT AI/
├── src/
│   ├── App.tsx                       # App shell, navigation, health polling host
│   ├── Dashboard.tsx                 # Live SQLite plants, linked scans & recovery overview
│   ├── Scanner.tsx                   # Gemini Vision scanner, safety states, care KB & baseline creation
│   ├── Plants.tsx                    # Backend plant CRUD + scan verification badges
│   ├── Recovery.tsx                  # Recovery Center, follow-up uploads & visual metrics
│   ├── Calendar.tsx                  # Browser-local Care Calendar reminders
│   ├── Account.tsx                   # Help/FAQ & browser-local profile settings
│   ├── Public.tsx                    # Landing page & local preview auth forms
│   ├── api.ts                        # Typed FastAPI client & idempotency helpers
│   ├── store.ts                      # Types & browser-local state helpers
│   ├── index.css                     # Tailwind CSS v4 + design tokens + health indicator CSS
│   └── components/
│       └── SystemHealth.tsx          # Live /health status pill & detail modal
├── public/
│   ├── leaf0.webp                    # Built-in sample image (Affected)
│   └── leaf2.webp                    # Built-in sample image (Healthy)
├── backend/
│   ├── requirements.txt              # Backend runtime dependencies (incl. google-genai)
│   ├── app/
│   │   ├── main.py                   # FastAPI entrypoint, lifespan init, CORS, /health
│   │   ├── api/
│   │   │   ├── scan.py               # /api/scan/validate & /api/scan/predict
│   │   │   ├── knowledge.py          # /api/knowledge/classes (metadata only)
│   │   │   └── recovery.py           # /api/plants, /api/journeys & image streaming
│   │   ├── knowledge/
│   │   │   └── mvp_15_care.json      # Curated 15-class agricultural care KB
│   │   └── services/
│   │       ├── gemini_vision_service.py       # Production Gemini Vision analyzer
│   │       ├── care_knowledge_service.py      # KB validation, safety lint & gating
│   │       ├── image_service.py               # Upload MIME/size/resolution/blur checks
│   │       ├── image_storage_service.py       # Safe local disk image storage
│   │       ├── preprocessing_service.py       # Shared image decoding helper
│   │       ├── visual_metrics_service.py      # OpenCV leaf segmentation & metrics
│   │       ├── recovery_comparison_service.py # Pairwise progression comparison engine
│   │       ├── recovery_repository.py         # SQLite persistence & idempotency
│   │       └── recovery_service.py            # Recovery workflow orchestration
│   ├── data/runtime/                 # SQLite DB & uploaded images (gitignored)
│   ├── scripts/
│   │   └── simulate_recovery.py      # Standalone developer-only recovery simulation harness
│   └── tests/                        # Offline mocked backend unit & integration tests
├── .env.example                      # Environment variable template (no real secrets)
├── .gitignore                        # Ignores .env, runtime DB, artifacts & offline eval files
├── package.json                      # Frontend scripts (dev, build, preview, typecheck)
├── vite.config.ts                    # Vite config (port 8443)
└── README.md
```

---

## 9. Hackathon Information

- **Project:** **VERDANT AI** — Plant Intelligence & Recovery Platform
- **Hackathon:** CrackleHacks · **Theme:** Plants
- **Focus:** Transparent plant-leaf screening with Gemini Vision, conservative fail-closed safety handling, source-cited care guidance (never AI-invented chemical prescriptions), and longitudinal same-leaf visual tracking.
