# Breast USG AI — Screening, Lesion Segmentation & Clinical Triage

A two-stage deep learning pipeline for breast ultrasound (`normal`, `benign`, `malignant`) screening with lesion segmentation, analytical Grad-CAM explanations, temperature calibration, safety review flags, fast CPU ONNX inference, and a local triage web UI.

- **Stage 1 (Segmentation):** Pretrained `MobileNetV2`-encoder U-Net (`GroupNormalization` decoder, H-flip TTA, connected-component filtering) locates the lesion mask.
- **Stage 2 (Classification):** Mask-guided `EfficientNetV2B0` fuses full-image and lesion-masked features (`2,562-d` vector) with temperature scaling and validation-tuned review thresholds.
- **Production Serving:** FastAPI + ONNX Runtime (`109.2 ms` warm CPU latency, zero TensorFlow dependency at runtime) paired with a lightweight HTML/JS canvas triage UI and local sequential case persistence (`USG-0001`, `USG-0002`, ...).

---

## Verified Test Results

Evaluated on **156 held-out BUSI test scans** (`26` normal, `88` benign, `42` malignant) isolated with 64-bit dHash near-duplicate grouping:

| Metric | Value |
|---|---|
| Classifier Accuracy | **83.3%** |
| Macro F1 | **81.7%** |
| Mean Lesion Dice / IoU (Median Dice) | **0.770** / **0.679** (**0.885**) |
| Malignant Missed as Normal | **0** |
| Normal Scans Flagged for Review | **3 / 26 (11.5%)** |
| CPU Inference Latency (ONNX Runtime) | **109.2 ms** |

---

## Quickstart — Run the Web App (Default Hosted API)

By default, the local web launcher connects to the hosted Cloud Run inference API (`https://breast-usg-api-qvlnar2aza-as.a.run.app`) and saves triaged scans locally in `saved_cases/` with sequential IDs (`USG-XXXX`).

1. **Clone the repository:**
   ```bash
   git clone https://github.com/patrickstar-123/breast-usg-ai.git
   cd breast-usg-ai
   ```
2. **Launch the web UI:**
   - **Windows (one-click):** double-click `launch_app.bat` (or run `.\launch_app.bat` in PowerShell) — opens `http://localhost:8501` using Python's standard library only.
   - **macOS / Linux / CLI:**
     ```bash
     python -m src.local_web --port 8501 --open
     ```
   - **Alternative Streamlit UI:**
     ```bash
     pip install -r requirements.txt
     python -m streamlit run app.py
     ```

---

## Running Locally When the Inference API Is Unreachable

If the hosted Cloud Run API is offline, blocked, or you want 100% local/offline execution, use either option below.

### Option A — Local ONNX Runtime API + Web Triage UI (Recommended, Fast CPU, No TensorFlow)

1. **Install inference dependencies:**
   ```bash
   pip install -r api/requirements.txt
   ```
2. **Start the local FastAPI + ONNX server:**
   ```bash
   uvicorn api.server:app --host 127.0.0.1 --port 8080
   ```
   - `api/server.py` loads the 5 model files directly from local `onnx_models/` (`busi_classifier.onnx`, `busi_segmenter.onnx`, `gradcam_head.npz`, `calibration.json`, `checksums.json`) with zero internet calls.
   - If you do not have `onnx_models/*.onnx` on disk yet, train locally and run `python -m src.export_onnx` (see [Retraining With New Data](#retraining-with-new-data)).
3. **Verify the local API is healthy:**
   Open `http://127.0.0.1:8080/health` and confirm:
   ```json
   {"status": "ok", "models_loaded": true}
   ```
4. **Open the web UI:**
   - **Built-in API UI:** open `http://127.0.0.1:8080` directly in your browser.
   - **Local launcher UI (also enables the `Sample` button when `dataset/` exists):**
     - **macOS / Linux / CLI:**
       ```bash
       python -m src.local_web --port 8501 --api-url http://127.0.0.1:8080 --open
       ```
     - **Windows (`launch_app.bat`):**
       ```powershell
       $env:BUSI_API_URL = "http://127.0.0.1:8080"
       .\launch_app.bat
       ```

### Option B — Direct Local TensorFlow/Keras Inference (Streamlit, No API Server)

Requires `saved_models/busi_segmenter.keras` and `saved_models/busi_classifier.keras` locally and full training dependencies:

```bash
pip install -r requirements.txt
```
- **PowerShell:**
  ```powershell
  $env:BUSI_API_URL = "local"
  python -m streamlit run app.py
  ```
- **Bash / zsh:**
  ```bash
  BUSI_API_URL=local python -m streamlit run app.py
  ```

---

## Where the Dataset Is Stored & Base Setup

Raw datasets (`dataset/` and `dataset_extra/`) and trained binaries (`saved_models/*.keras`, `onnx_models/*.onnx`, `onnx_models/*.npz`) are gitignored so the repository stays lightweight. GitHub tracks the deterministic split manifests (`splits/train.txt`, `splits/val.txt`, `splits/test.txt`) so every environment reproduces the exact same split.

1. **Download BUSI (780 scans, required base dataset):**
   Download the public Breast Ultrasound Images Dataset (Al-Dhabyani et al., 2020) and extract its folders into `dataset/`:
   ```text
   dataset/
   ├── normal/      # *.png (no mask needed)
   ├── benign/      # <name>.png + <name>_mask.png (multiple lesions: _mask_1.png, _mask_2.png)
   └── malignant/   # <name>.png + <name>_mask.png
   ```
2. **Download BUS-BRA (1,875 extra lesion scans, optional but used by default):**
   ```bash
   python -m src.download_busbra
   ```
   This downloads and extracts BUS-BRA (CC BY 4.0, Zenodo) into `dataset_extra/busbra/BUSBRA/`.

---

## Retraining With New Data

Choose how to integrate new `PNG` scans (`grayscale`, `RGB`, or `RGBA`) and binary masks (`white = lesion`, `black = background`):

### 1. Add Your New Scans
- **Any class (`normal`, `benign`, `malignant`) → `dataset/`:**
  1. Place images in `dataset/normal/`, `dataset/benign/`, or `dataset/malignant/` with matching `<name>_mask.png` files for lesions (multiple masks `_mask_1.png`, `_mask_2.png` are automatically OR-merged).
  2. Update `splits/` (`src/data_loader.py` reads existing manifests in `splits/*.txt` when present):
     - **Keep your existing validation/test benchmark frozen:** append new relative paths (e.g., `malignant/new_case_01.png`) to `splits/train.txt` only.
     - **Regenerate all splits cleanly with 64-bit dHash near-duplicate grouping:** delete `splits/train.txt`, `splits/val.txt`, and `splits/test.txt`, then run:
       ```bash
       python -m src.data_loader
       ```
- **Extra training-only lesions (`benign` / `malignant`) → `dataset_extra/busbra/BUSBRA/`:**
  - Add `Images/<id>.png`, `Masks/mask_<id>.png`, and `<id>,benign` or `<id>,malignant` rows to `bus_data.csv`. Near-duplicates of `splits/val.txt` and `splits/test.txt` are filtered out automatically by dHash. *(Note: `normal` rows here are skipped by design — always put new normal scans in `dataset/normal/`.)*

### 2. Run Training, Evaluation & ONNX Export
Run Stage 1 before Stage 2 because the classifier uses predicted segmentation masks and calibrates thresholds on `splits/val.txt`:

```bash
pip install -r requirements.txt
python -m src.train_segmenter      # Stage 1 -> saved_models/busi_segmenter.keras
python -m src.train_classifier     # Stage 2 -> saved_models/busi_classifier.keras + calibration.json
python -m src.evaluate_pipeline    # Whole-system test metrics -> outputs/pipeline/metrics.json
python -m pytest -v                # Verify unit tests

pip install tf2onnx onnx
python -m src.export_onnx          # Exports 5 files into onnx_models/
```

`export_onnx` writes: `busi_classifier.onnx`, `busi_segmenter.onnx`, `gradcam_head.npz`, `calibration.json`, and `checksums.json`.

---

## Deploying Updated Models to Google Cloud Run

`api/Dockerfile` copies your local `onnx_models/` bundle directly into the container image (and `.dockerignore` keeps `dataset/`, `saved_models/`, and local outputs out of the build context):

1. **Export your updated ONNX bundle locally:**
   ```bash
   python -m src.export_onnx
   ```
2. **Build and push the container image to Artifact Registry** *(from the repo root)*:
   - **Option 1 — Cloud Build (PowerShell):**
     ```powershell
     $PROJECT_ID = (gcloud config get-value project)
     $IMAGE = "asia-southeast1-docker.pkg.dev/$PROJECT_ID/cloud-run-source-deploy/breast-usg-api:latest"
     gcloud builds submit --region=asia-southeast1 --config=- . @"
     steps:
     - name: 'gcr.io/cloud-builders/docker'
       args: ['build', '--no-cache', '-f', 'api/Dockerfile', '-t', '$IMAGE', '.']
     images:
     - '$IMAGE'
     "@
     ```
   - **Option 2 — Local Docker:**
     ```bash
     docker build --no-cache -f api/Dockerfile -t asia-southeast1-docker.pkg.dev/<YOUR_PROJECT_ID>/cloud-run-source-deploy/breast-usg-api:latest .
     docker push asia-southeast1-docker.pkg.dev/<YOUR_PROJECT_ID>/cloud-run-source-deploy/breast-usg-api:latest
     ```
3. **Deploy to Cloud Run (`asia-southeast1`):**
   ```bash
   gcloud run deploy breast-usg-api \
     --image=asia-southeast1-docker.pkg.dev/<YOUR_PROJECT_ID>/cloud-run-source-deploy/breast-usg-api:latest \
     --region=asia-southeast1 \
     --platform=managed \
     --allow-unauthenticated \
     --memory=2Gi \
     --cpu=2 \
     --port=8080
   ```
4. **Verify `/health`:** confirm `https://breast-usg-api-qvlnar2aza-as.a.run.app/health` returns `"status": "ok"` and `"models_loaded": true`.

---

## Project Structure

| Path | Purpose |
|---|---|
| `src/download_busbra.py` | Downloads & extracts BUS-BRA into `dataset_extra/busbra/BUSBRA/` |
| `src/data_loader.py` | dHash near-duplicate grouping, split manifests (`splits/`), BUSI + BUS-BRA loading |
| `src/image_utils.py` | Preprocessing (LAB CLAHE), connected-component cleanup, review safety rules |
| `src/train_segmenter.py` | Stage 1 MobileNetV2-U-Net training & test evaluation |
| `src/train_classifier.py` | Stage 2 Mask-guided EfficientNetV2B0 training & validation calibration |
| `src/calibration.py` | Temperature scaling & threshold tuning (`calibration.json`) |
| `src/evaluate_pipeline.py` | End-to-end whole-system evaluation (`outputs/pipeline/metrics.json`) |
| `src/export_onnx.py` | Exports `.keras` models, calibration, checksums & NumPy Grad-CAM weights to ONNX |
| `src/onnx_predictor.py` | TensorFlow-free ONNX Runtime predictor & analytical Grad-CAM |
| `src/case_store.py` | Thread-safe local triage persistence (`saved_cases/`, sequential `USG-XXXX` IDs) |
| `src/local_web.py` | Stdlib HTTP static UI server, `/predict` proxy & local case endpoints (`port 8501`) |
| `api/server.py`, `api/Dockerfile` | FastAPI + ONNX Runtime production server and Cloud Run container definition |
| `web/` | Zero-build HTML/CSS/JS interactive canvas viewer & triage queue |
| `launch_app.bat` | Windows one-click launcher (`launch_app.bat --check` for health verification) |
| `app.py` | Alternative Streamlit web interface (supports hosted API or `BUSI_API_URL=local`) |
| `splits/` | Tracked `train.txt`, `val.txt`, `test.txt` manifests |
| `tests/test_pipeline.py` | Unit & API test suite (`41` tests) |

> **Medical Disclaimer:** This project was developed for academic research and coursework. It is **not** a certified medical device and must not be used for direct clinical diagnosis.
