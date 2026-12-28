# AgriSmart

AgriSmart is an early-stage crop-support web application. The checked-in application currently combines a React/Vite user interface with a Flask API and a trained crop-recommendation model. It also contains a disease-prediction interface and training/preprocessing scripts, but the disease model files needed to serve predictions are not present in the checked-in model directory.

> **Scope note:** This guide describes the checked-in project at the repository root. The separate `Smart_Agri/` directory currently visible in this workspace is untracked by Git and contains a much larger FastAPI application and its own documentation. Do not assume those documents describe this checked-in Flask application; confirm which project is intended before merging, deploying, or deleting either copy.

## What the application does

### Available in the current code

- Presents a React single-page interface with Home, Crop Recommendation, Disease Prediction, Results, and About pages.
- Accepts seven soil/weather values and sends them to the Flask API for a crop recommendation:
  - Nitrogen (`N`), phosphorus (`P`), potassium (`K`)
  - Temperature, humidity, soil pH, and rainfall
- Loads a saved Random Forest crop model from `models/crop_recommendation/best_crop_model.pkl`.
- Exposes a root response and health endpoint.
- Includes scripts for preparing/training/evaluating crop and disease models, plus scripts for balancing, generating, and validating disease images.

### Present in the UI or source, but not complete/verified as a working feature

- Disease image prediction is wired from the UI to the backend, but the required disease model and class-name files are missing. The API therefore reports that the model is unavailable (HTTP 503).
- The Results page displays hard-coded model comparison values. They are not loaded from the evaluation CSV or computed from the deployed model.
- The SQL schema and seed files are empty, and the current Flask API does not use a database.
- Training and evaluation scripts exist, but the datasets they expect are not included in the root project.

This is not evidence that the application is production-ready. No deployment configuration or automated tests are currently part of the checked-in root project.

## Current progress snapshot

| Area | Current evidence | Status |
|---|---|---|
| React/Vite app | App routes and page components exist under `frontend/src/` | Build and lint pass; build reports a large-chunk warning |
| Crop recommendation API | Flask route `/api/crop-recommendation` loads the saved crop model and predicts from seven values | Implemented in source; startup depends on Python packages and running from `backend/` |
| Crop model | Pickle model, model-name file, and comparison CSV exist under `models/crop_recommendation/` | Artifact present; provenance/reproducibility still needs confirming |
| Disease prediction | Upload UI, API route, preprocessing, and training scripts exist | Incomplete: model and class list are absent |
| Dataset/database | SQL files exist but are empty; no root dataset directory is present | Not implemented/populated |
| Python dependency setup | `backend/requirements.txt` is empty | Pending; backend setup is not reproducible from that file |
| Root documentation | This guide replaces the previously empty root `README.md` | Added |
| Worktree changes observed while writing | `frontend/vite.config.js` is modified; `train_crop.py` and `Smart_Agri/` are untracked | Existing work; not part of this documentation change |

The Git history at inspection time has `8db9d42` at `main` (`Update .gitignore`) as its latest commit. That is a repository-state fact, not a feature-completion claim.

### Checks run for this guide

- `npm run build` from `frontend/`: passed. Vite reports a 636.76 kB minified JavaScript chunk, above its 500 kB advisory threshold.
- `npm run lint` from `frontend/`: passed.
- Backend tests/API smoke tests: not run; there is no backend test suite or populated dependency manifest in the root project.

## Architecture and request flow

```text
Browser
  React 19 + React Router + Vite (development default: http://localhost:5173)
      |
      | HTTP requests to http://127.0.0.1:5000/api
      v
  Flask + Flask-CORS (backend/app.py)
      |
      +-- Crop request -> saved Random Forest pickle -> recommended crop
      |
      +-- Disease image request -> optional TensorFlow model
                              (currently unavailable: files are missing)
```

The frontend API base URL is currently hard-coded in `frontend/src/services/api.js`. The Vite configuration does not define a development proxy.

## API reference

The Flask server uses port `5000` when started directly with `python app.py`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Basic backend-running message |
| `GET` | `/api/health` | Health response |
| `POST` | `/api/crop-recommendation` | Crop prediction from JSON |
| `POST` | `/api/disease-prediction` | Disease prediction from multipart image upload; unavailable until model files are supplied |

Example crop request:

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.8,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202.9
}
```

The crop endpoint responds with `success` and `recommended_crop`. The disease endpoint expects a multipart form field named `image`; it expects a saved model and class labels before it can return a prediction.

## Repository structure

```text
agriSmart/
├── README.md
├── LICENSE
├── train_crop.py                   # Additional trainer; currently untracked
├── backend/
│   ├── app.py                      # Flask app, routes, model loading
│   └── requirements.txt            # Currently empty; dependencies need documenting
├── database/
│   ├── schema.sql                  # Currently empty
│   └── seed.sql                    # Currently empty
├── frontend/
│   ├── package.json                # Vite scripts and React dependencies
│   ├── package-lock.json
│   ├── vite.config.js
│   ├── index.html
│   ├── public/
│   │   ├── favicon.svg
│   │   └── icons.svg
│   └── src/
│       ├── App.jsx                 # Routes/layout
│       ├── App.css
│       ├── index.css
│       ├── main.jsx                # React entry point
│       ├── assets/
│       ├── components/
│       │   ├── Navbar.jsx
│       │   └── Footer.jsx
│       ├── pages/
│       │   ├── Home.jsx
│       │   ├── CropRecommendation.jsx
│       │   ├── DiseasePrediction.jsx
│       │   ├── Results.jsx
│       │   └── About.jsx
│       └── services/
│           └── api.js              # Calls the Flask API
├── ml/
│   ├── preprocessing/              # Crop dataset inspection/preparation
│   ├── training/                   # Crop model training
│   ├── evaluation/                 # Crop model evaluation (currently empty)
│   └── prediction/                 # Standalone crop prediction script
├── disease_prediction/
│   ├── preprocessing/              # Image preparation
│   ├── training/                   # Disease model training
│   ├── evaluation/                 # Disease model evaluation
│   └── prediction/                 # Standalone disease inference
├── genai/
│   ├── balancing/
│   ├── generation/
│   └── validation/
└── models/
    └── crop_recommendation/
        ├── best_crop_model.pkl     # Current crop model used by Flask
        ├── best_model_name.txt
        └── model_comparison.csv
```

The current checked-in tree does **not** contain a `models/disease_prediction/` directory, a root `datasets/` directory, or the `Smart_Agri/backend/data/crop.csv` file referenced by `train_crop.py`.

## Run locally

### 1. Install frontend dependencies and start Vite

From the repository root, in PowerShell:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally `http://localhost:5173`).

### 2. Install backend dependencies and start Flask

`backend/requirements.txt` is empty at present. The source imports Flask, Flask-CORS, and NumPy; crop inference also requires a compatible scikit-learn installation for the saved model. Install the project’s verified Python dependencies once they have been pinned in the requirements file, then:

```powershell
cd backend
python app.py
```

Starting from `backend/` matters because the current model paths are relative to the process working directory. The crop model file must exist at `..\models\crop_recommendation\best_crop_model.pkl` from that directory.

Check `http://127.0.0.1:5000/api/health`. Crop recommendations should then be available from the UI. Disease inference will remain unavailable until the disease model and labels are provided and compatible TensorFlow/Pillow dependencies are installed.

## Model and data notes

- The crop endpoint supplies features in this order: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`.
- `models/crop_recommendation/model_comparison.csv` records Random Forest accuracy of approximately `0.99545` (99.55%) and other model metrics. The Results page currently duplicates metrics as hard-coded UI data.
- The saved crop model is a pickle file. Treat it as a trusted executable artifact; only load model files from a trusted source.
- `train_crop.py` reads `Smart_Agri\backend\data\crop.csv` and writes the crop model to `models\crop_recommendation\best_crop_model.pkl`. The input file is not present in the root checkout, and `Smart_Agri/` is untracked. Make the dataset location explicit and reproducible before relying on this script.
- The standalone disease predictor expects `models/disease_prediction/disease_prediction_model.keras` and `models/disease_prediction/class_names.txt`. Neither is present in the root checkout.
- Do not put credentials or private datasets in Git. Add local environment/configuration support if external services or secrets are introduced.

## What remains to do

### Priority 0 — make the current app reproducible

- Populate `backend/requirements.txt` with verified, compatible, pinned runtime dependencies. Add separate optional ML/training dependencies if appropriate.
- Run the backend from a documented working directory or resolve model paths relative to `backend/app.py` so launch location does not affect startup.
- Decide whether disease prediction is in scope. If it is, provide/train the expected model and class-name artifacts and test the full upload-to-response path. Otherwise, make the unavailable feature clear in the UI.
- Provide the crop training dataset through an approved, documented location; update the trainer so it does not depend on the untracked `Smart_Agri/` tree.

### Priority 1 — strengthen the user-facing functionality

- Validate JSON body shape, numeric values, and sensible feature ranges; return consistent client errors for invalid input.
- Validate disease uploads by size and decoded image content, and avoid returning raw internal exception details to clients.
- Move the frontend API URL to a documented environment variable and test both local and deployed URL configuration.
- Add focused tests for the health route, valid/invalid crop inputs, and disease-model-unavailable behavior.
- Confirm crop model metadata/feature ordering and reproduce the saved model from the intended dataset and training process.

### Priority 2 — prepare for a real deployment

- Restrict CORS to intended frontend origins and disable Flask debug mode outside local development.
- Add a health/readiness check that reflects whether required resources are available.
- Decide whether persistence is needed; if so, design and populate `database/schema.sql` and `database/seed.sql` and integrate a database. Otherwise, remove the unused database scaffolding.
- Generate the Results page from a versioned evaluation report rather than hard-coded values.
- Add deployment instructions, environment configuration examples, and a CI check for frontend build/lint and backend tests.
- Decide whether the untracked `Smart_Agri/` package belongs in this repository. If it does, reconcile it deliberately with the root app; do not treat its historical status documents as verification of this Flask app.

## Suggested next steps

1. Confirm whether the intended product is the root Flask + React app or the separate `Smart_Agri/` FastAPI + React snapshot.
2. Make the root Flask app installable and launchable from a clean checkout (dependencies and model paths first).
3. Decide the disease prediction scope and supply the missing artifacts or clearly defer the feature.
4. Restore the crop dataset through a controlled source and make model training reproducible.
5. Add smoke tests and run frontend build/lint plus backend API tests.
6. Only then write deployment instructions based on a verified deployment target.