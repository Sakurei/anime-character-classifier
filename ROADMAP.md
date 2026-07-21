# Roadmap — Anime Character Face Classifier

Portfolio project: identifikasi karakter anime dari gambar wajah, pakai transfer learning (PyTorch).

Dataset: `thedevastator/anime-face-dataset-by-character-name` (Kaggle) — 130 karakter, 9.737 gambar, di `archive/dataset/<karakter>/`.

## Status

- [x] **Fase 0 — Environment setup**
  - [x] Python 3.12 venv (`.venv/`)
  - [x] PyTorch 2.11.0+cu128 + torchvision (GPU RTX 5070 terdeteksi)
  - [x] VS Code: Python interpreter diarahkan ke `.venv`
- [x] **Fase 1 — Data acquisition**
  - [x] Download & extract dataset dari Kaggle ke `archive/dataset/`
- [x] **Fase 2 — EDA** (`notebooks/01_eda.ipynb`)
  - [x] Cek distribusi jumlah gambar per karakter → rata 74.9/karakter, cukup rata (std 1.4)
  - [x] Cek resolusi/aspect ratio gambar → semua seragam 96x96, RGB
  - [x] Cek file corrupt → 0 file corrupt
  - [x] Lihat sample gambar per karakter (kualitas crop, noise, watermark)
  - [x] Tulis ringkasan temuan di notebook
- [x] **Fase 3 — Data preparation** (`src/data.py`)
  - [x] Train/val split 80/20, stratified per karakter (`stratified_split`)
  - [x] Train/val/test split 70/15/15, stratified (`stratified_split_train_val_test`)
  - [x] Transform (resize 224x224, normalize ImageNet, augmentation: flip + color jitter)
  - [x] `Dataset`/`DataLoader` pakai `ImageFolder`
- [x] **Fase 4 — Baseline model** (ResNet18, backbone di-freeze total)
  - [x] Split 80/20: val acc **59.43%**
  - [x] Split 70/15/15: val acc 59.00%, test acc 57.32%
  - [x] Jadi acuan pembanding — random guess cuma ~0.77% (130 kelas), jadi baseline udah jauh di atas itu
- [x] **Fase 5 — Improved model** (fine-tune, unfreeze `layer3`+`layer4`, differential LR)
  - [x] Split 80/20: val acc **86.54%** (+27.12 poin vs baseline)
  - [x] Split 70/15/15: val acc 85.70%, **test acc 84.03%**
  - [x] Gap val↔test cuma ~1.7 poin → model generalisasi bagus, bukan overfit ke val set
  - [x] Checkpoint terbaik: `checkpoints/finetuned_701515_best.pt`
- [x] **Fase 6 — Evaluasi mendalam** (`notebooks/04_evaluation.ipynb`)
  - [x] Top-1 accuracy 84.03%, **Top-5 accuracy 95.75%** — pas salah, biasanya "hampir bener"
  - [x] Per-class accuracy — karakter dengan desain unik akurasinya ~100%, yang mirip karakter lain di franchise yang sama lebih rendah (contoh: `aisaka_taiga` 45.5%)
  - [x] Confusion matrix — top confusion: `atago_(azur_lane)` ↔ `takao_(azur_lane)` (sister ship, desain emang mirip)
  - [x] Kesimpulan: error model masuk akal secara visual, bukan noise acak
- [x] **Fase 6b — Tuning eksperimen** (`notebooks/05`, `06`) — nyari apa masih bisa naikin akurasi
  - [x] v2: + weight decay, label smoothing, augmentasi lebih kuat, unfreeze layer2, cosine LR → test acc **85.70%**
  - [x] v3: v2 + Dropout(0.5) → val 85.77%, test 84.66%, gap train/val turun tipis (14.6→13.1 poin)
  - [x] Kesimpulan: v1/v2/v3 semua mentok di 84-86% → plafon dibatasin jumlah data (~53-58 gambar/karakter), bukan lagi soal hyperparameter → **diminishing returns, stop tuning**
  - [x] **Model final: `checkpoints/finetuned_v2_best.pt`** (test acc 85.70%)
- [ ] **Fase 7 — Inference / demo** ← *kita di sini*
  - [ ] Script/notebook: upload 1 gambar → prediksi karakter + confidence
  - [ ] (Opsional) UI sederhana (Gradio/Streamlit) buat demo interaktif
- [ ] **Fase 8 — Dokumentasi portfolio**
  - [ ] README: latar belakang, dataset, pendekatan, hasil, cara run
  - [ ] Screenshot/contoh hasil prediksi
  - [ ] (Opsional) deploy demo (Hugging Face Spaces, dll)
  - [ ] Push ke GitHub (exclude `.claude/`, `archive/`, `checkpoints/` dari git)

## Catatan teknis
- GPU: RTX 5070 (Blackwell/sm_120) — pakai PyTorch build `cu128`, bukan stable index biasa.
- Python 3.14 (default sistem) belum tentu cocok buat semua lib ML → project ini pakai Python 3.12 di venv terpisah.
