---
title: Breast USG AI Inference API
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Deploying to Hugging Face Spaces (Free, Fast CPU, 48h Warm Window)

1. **Export your trained `.keras` models to ONNX locally:**
   ```bash
   pip install tf2onnx onnx
   python -m src.export_onnx
   ```
   This creates `onnx_models/busi_classifier.onnx`, `busi_segmenter.onnx`,
   `gradcam_head.npz`, `calibration.json`, and `checksums.json`.

2. **Upload `onnx_models/*` to a Hugging Face Model repository**
   (e.g. `your-username/breast-usg-onnx`).

3. **Create a new Docker Space on Hugging Face Spaces:**
   - Copy this file's frontmatter into your Space's `README.md` (or push this repo with `api/Dockerfile` copied to `Dockerfile` at Space root).
   - In **Space Settings → Variables & Secrets**, add:
     - `HF_MODEL_REPO` = `your-username/breast-usg-onnx`
     - *(Optional)* `HF_TOKEN` = your read token if the model repo is private
     - *(Optional)* `BUSI_API_KEY` = any shared secret key for `X-API-Key` protection

4. **Point your Streamlit app to the Space:**
   ```bash
   export BUSI_API_URL="https://your-username-breast-usg-api.hf.space"
   export BUSI_API_KEY="your-secret-if-set"
   python -m streamlit run app.py
   ```
