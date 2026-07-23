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
- [x] **Fase 6b — Tuning eksperimen** (`notebooks/05`-`08`) — nyari apa masih bisa naikin akurasi
  - [x] v2: + weight decay, label smoothing, augmentasi lebih kuat, unfreeze layer2, cosine LR → test acc 85.70%
  - [x] v3: v2 + Dropout(0.5) → val 85.77%, test 84.66%, gap train/val turun tipis (14.6→13.1 poin)
  - [x] v4: full unfreeze (semua layer ResNet18, LR bertingkat kecil→besar) → **val 86.54%, test 85.43% — terbaik**
  - [x] EfficientNet-B0 (freeze stage 0-5, unfreeze 6-8): val 80.26%, test 70.43% — kalah dari ResNet18, belum konvergen penuh dalam 20 epoch
  - [x] Kesimpulan: plafon ResNet18 (di internal test set) ada di ~85-86%, dibatasin jumlah data (~53-58 gambar/karakter) — **diminishing returns buat internal metric, stop tuning hyperparameter**
- [x] **Fase 7 — Inference / demo** (`src/predict.py`, `src/face_crop.py`)
  - [x] CLI: `python predict.py <gambar>` → top-5 karakter + confidence
  - [x] Face-crop preprocessing (LBP cascade `assets/lbpcascade_animeface.xml`) — normalisasi gambar "di alam liar" (full-body, ilustrasi) ke gaya crop wajah training
  - [x] Diagnosa: model v4 masih lemah di gambar "dunia nyata" (fan-art internet) — distribution shift, bukan overfitting biasa
  - [x] TTA (test-time augmentation, rata-rata beberapa view per gambar) → dampak kecil/campur aduk, nggak cukup
- [x] **Fase 7b — RandomZoomOut augmentation** (`notebooks/09_finetune_v5_zoomout.ipynb`) — fix bertarget buat distribution shift
  - [x] Custom transform: tempel crop wajah training di kanvas lebih besar posisi random, simulasi "wajah kecil dalam frame besar" yang nggak pernah dilihat model sebelumnya
  - [x] Trade-off internal test set kecil: val 85.15% (-1.39pp vs v4), test 84.45% (-0.98pp vs v4)
  - [x] **Real-world improvement besar**: di 2 dari 3 gambar test dunia nyata, karakter yang bener jadi jawaban #1 dengan confidence tinggi (sebelumnya nggak masuk top-5 sama sekali / confidence sangat rendah)
  - [x] Sisa 1 gambar masih gagal — murni karena face-detector (LBP cascade) gagal nemuin wajahnya, di luar kendali model classifier
  - [x] **Model final: `checkpoints/finetuned_v5_zoomout_best.pt`** — dipakai sebagai default di `predict.py`
- [ ] **Fase 8 — Dokumentasi portfolio** ← *kita di sini*
  - [ ] README: latar belakang, dataset, pendekatan, hasil, cara run
  - [ ] Screenshot/contoh hasil prediksi
  - [ ] Future work: dataset Danbooru (full illustration + tag karakter) buat robustness dunia-nyata lebih jauh
  - [ ] (Opsional) deploy demo (Hugging Face Spaces, dll)
  - [x] Push ke GitHub — `https://github.com/Sakurei/anime-character-classifier` (exclude `.claude/`, `archive/`, `checkpoints/`, `.venv/`, `test_image/`)

## Catatan teknis
- GPU: RTX 5070 (Blackwell/sm_120) — pakai PyTorch build `cu128`, bukan stable index biasa.
- Python 3.14 (default sistem) belum tentu cocok buat semua lib ML → project ini pakai Python 3.12 di venv terpisah.
