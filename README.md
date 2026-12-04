# Breast Ultrasound AI Screening & Tumor Segmentation
Sistem skrining citra USG payudara (Normal, Benign, Malignant) dan segmentasi area lesi berbasis MobileNetV2 dan U-Net.

## Struktur
| File | Isi |
|---|---|
| `src/data_loader.py` | Memuat dataset BUSI, menggabungkan multi-mask, split 80:20 (624 / 156) |
| `src/train_classifier.py` | MobileNetV2 transfer learning (2 fase: head, lalu fine-tuning) |
| `src/train_segmenter.py` | U-Net (double conv + BatchNorm), loss BCE + Dice, augmentasi |
| `src/predictor.py` | Satu gambar masuk → kelas + mask lesi keluar |
| `app.py` | Web UI Streamlit |
| `tests/test_pipeline.py` | Pytest: metrik, bentuk output model, preprocessing, predictor |

## Cara menjalankan (dari folder project)
```bash
pip install -r requirements.txt
python -m src.train_classifier      # ± 5–15 menit (CPU)
python -m src.train_segmenter       # ± 25–40 menit (CPU)
python -m pytest                    # semua tes
python -m streamlit run app.py      # buka http://localhost:8501
```
Dataset harus ada di `dataset/benign`, `dataset/malignant`, `dataset/normal`.

## Evaluasi yang jujur
- 156 gambar "val" dari `data_loader` dipakai sebagai **test set**: tidak pernah dipakai untuk training
  maupun memilih epoch terbaik. Dari 624 sisanya, 15% dipakai untuk validasi (early stopping).
- Hasil test tersimpan di `outputs/classification/` dan `outputs/segmentation/`
  (metrics.json, confusion matrix, kurva training, contoh prediksi acak dan kasus tersulit).
- Kalau classifier dan segmenter tidak sepakat (misal "normal" tapi ada area lesi), aplikasi
  menampilkan peringatan "needs review" alih-alih menyembunyikannya.

## Catatan untuk yang memakai model
```python
tf.keras.models.load_model("saved_models/busi_segmenter.keras", compile=False)
```
Input `(N, 256, 256, 3)` RGB 0–1 · output segmenter `(N, 256, 256, 1)` probabilitas (lesi = > 0.5) ·
output classifier `(N, 3)` softmax dengan urutan `["normal", "benign", "malignant"]`.
File `.keras` tidak masuk git (lihat `.gitignore`); bagikan lewat grup.

> Proyek mahasiswa untuk pembelajaran. **Bukan alat medis** dan tidak boleh dipakai untuk diagnosis.
