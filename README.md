# Anime Character Classifier

Image classifier yang mengenali karakter anime dari foto wajah, dilatih pakai transfer learning di atas ResNet18 (PyTorch). Dilatih untuk 130 karakter dari berbagai series (Fate, Azur Lane, K-On!, Genshin Impact, dll).

## Hasil

| Model | Val accuracy | Test accuracy |
|---|---|---|
| Baseline (backbone frozen) | 59.00% | 57.32% |
| Fine-tuned v4 (full unfreeze, differential LR) | 86.54% | **85.43%** |
| **Fine-tuned v5 (v4 + RandomZoomOut augmentation) — final model** | 85.15% | 84.45% |

- **Top-5 accuracy: 95.75%** — saat model salah tebak, jawaban yang benar hampir selalu ada di 5 kandidat teratas.
- Gap antara val dan test accuracy kecil (~1 poin), menandakan model generalisasi dengan baik, bukan overfit ke validation set.
- v5 sengaja dipilih sebagai model final meski test accuracy-nya ~1 poin lebih rendah dari v4 — trade-off ini dibayar dengan peningkatan besar di generalisasi ke gambar "dunia nyata" (lihat bagian Known limitations).

## Pendekatan

1. **Transfer learning** — ResNet18 pretrained ImageNet, classifier head diganti untuk 130 kelas.
2. **Baseline dulu, baru fine-tune** — mulai dari backbone yang di-freeze total (baseline, val acc 59%) sebagai acuan, baru unfreeze bertahap sambil menambah regularisasi (weight decay, label smoothing, dropout, augmentasi) untuk melawan overfitting.
3. **Held-out test set** — split 70/15/15 (train/val/test). Val dipakai untuk memilih checkpoint selama training; test set baru dilihat sekali di akhir untuk angka yang tidak bias.
4. **Error analysis** — confusion matrix menunjukkan kesalahan model didominasi karakter yang memang mirip secara desain (contoh: `atago_(azur_lane)` vs `takao_(azur_lane)`, dua "sister ship" dengan desain visual yang sengaja dibuat mirip), bukan noise acak.
5. **Eksperimen arsitektur** — dicoba juga full-unfreeze (menang di internal test set) dan EfficientNet-B0 (kalah dari ResNet18 di dataset ini).
6. **Diagnosa & fix generalisasi dunia nyata** — lihat bagian di bawah.

Detail lengkap tiap tahap ada di `notebooks/` (EDA → data prep → baseline → fine-tuning → evaluasi → tuning) dan [ROADMAP.md](ROADMAP.md).

## Known limitations & bagaimana diatasi

Model awalnya dilatih di atas gambar yang **sudah di-crop ketat ke area wajah** (96x96px, dataset asli dari Kaggle) — model belum pernah melihat wajah sebagai bagian kecil dari gambar yang lebih besar. Waktu dites ke ilustrasi "di alam liar" (fan art dari internet, full-body, banyak background), akurasinya turun drastis: model kelihatan "menebak dalam gelap" (confidence merata rendah di semua kandidat) karena distribution shift antara data training dan input baru.

Dua mitigasi dicoba:

1. **Face-crop preprocessing** — `predict.py` otomatis menjalankan **anime face detector** ([lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface)) untuk mendeteksi & crop area wajah dulu sebelum diklasifikasi. Membantu, tapi detector berbasis LBP cascade ini kadang gagal mendeteksi wajah yang menghadap miring/ke atas.
2. **Test-time augmentation (TTA)** — prediksi dirata-rata dari beberapa "view" gambar yang sama (flip, sedikit zoom). Dampaknya kecil/tidak konsisten sendirian.
3. **RandomZoomOut augmentation (fix yang paling efektif)** — saat training, gambar wajah training ditempel secara random ke kanvas yang lebih besar dengan posisi & ukuran acak, mensimulasikan kondisi "wajah cuma bagian kecil dari frame" yang sebelumnya tidak pernah dilihat model. Hasilnya: di uji coba dengan gambar fan art acak dari internet, karakter yang benar naik dari "tidak masuk top-5 sama sekali" menjadi **jawaban #1 dengan confidence tinggi**, dengan trade-off cuma ~1 poin di internal test accuracy.

Sisa keterbatasan yang jujur: kalau face detector-nya sendiri gagal menemukan wajah sama sekali (pose ekstrem/miring), model tetap salah — perbaikannya butuh detector yang lebih canggih atau data training yang lebih beragam (lihat Future Work).

## Future work

- **Perluas data training dengan gambar Danbooru** (ilustrasi full, tag karakter) untuk 130 karakter yang sama, biar model belajar dari variasi gaya gambar yang lebih luas — bukan cuma crop wajah rapi. Ini fix paling fundamental untuk robustness dunia nyata, tapi butuh effort besar (filter data, retrain), jadi disengaja tidak dikerjakan di iterasi ini.
- Ganti face detector dengan model yang lebih modern (DNN-based) untuk menangani pose wajah yang lebih ekstrem.

## Cara pakai

### Setup
```
python -m venv .venv
.venv\Scripts\activate

# PyTorch dulu -- pilih index CUDA sesuai GPU kamu (di sini pakai cu128 untuk RTX 50-series/Blackwell)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

Dataset: [`thedevastator/anime-face-dataset-by-character-name`](https://www.kaggle.com/datasets/thedevastator/anime-face-dataset-by-character-name) dari Kaggle. Download & extract ke `archive/dataset/<nama_karakter>/`.

### Prediksi
```
cd src
python predict.py path/ke/gambar.jpg
```

Output: top-5 karakter beserta confidence-nya. Tambahkan `--no-face-crop` untuk melewati preprocessing deteksi wajah, atau `--no-tta` untuk melewati test-time augmentation.

### Training ulang
Lihat `notebooks/02_model_training.ipynb` (baseline + fine-tuning dasar) atau `notebooks/09_finetune_v5_zoomout.ipynb` (setup yang menghasilkan model final).

## Struktur project

```
src/
  data.py           # dataset split, transforms (termasuk RandomZoomOut)
  train_baseline.py # script training baseline (CLI)
  predict.py        # inference CLI (face-crop + TTA)
  face_crop.py      # anime face detection preprocessing
notebooks/
  01_eda.ipynb                        # exploratory data analysis
  02_model_training.ipynb             # baseline vs fine-tuned (split 80/20)
  03_model_training_70_15_15.ipynb    # ulang dengan held-out test set
  04_evaluation.ipynb                 # confusion matrix, error analysis
  05-08_*.ipynb                       # eksperimen tuning (regularisasi, dropout, full unfreeze, EfficientNet-B0)
  09_finetune_v5_zoomout.ipynb        # fix distribution shift -> model final
assets/
  lbpcascade_animeface.xml   # anime face detector (MIT license, nagadomi)
```

## Tech stack

PyTorch, torchvision, OpenCV (face detection), scikit-learn (evaluation metrics), Jupyter.
