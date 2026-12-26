# Proyek Klasifikasi Gambar: Penyakit Daun Tanaman (PlantVillage)

## Deskripsi
Proyek ini membangun model **Convolutional Neural Network (CNN)** menggunakan TensorFlow/Keras untuk mengklasifikasikan kondisi daun tanaman berdasarkan gambar dari dataset PlantVillage.

## Dataset
- **Sumber:** [PlantVillage Dataset — Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- **Total gambar:** > 10.000 gambar (resolusi tidak seragam / tanpa preprocessing seragam)
- **Jumlah kelas:** 5 kelas

### Kelas yang Digunakan
| No | Kelas | Kondisi |
|----|-------|---------|
| 0 | Pepper Bell Bacterial Spot | Penyakit bakteri |
| 1 | Pepper Bell Healthy | Sehat |
| 2 | Potato Early Blight | Penyakit jamur awal |
| 3 | Potato Healthy | Sehat |
| 4 | Tomato Early Blight | Penyakit jamur awal |

## Pembagian Dataset
| Split | Proporsi |
|-------|----------|
| Train | 70% |
| Validation | 15% |
| Test | 15% |

## Arsitektur Model
Model menggunakan `Sequential` dengan 4 blok Conv2D + MaxPooling:
- **Block 1:** Conv2D(32) × 2 → MaxPooling → Dropout
- **Block 2:** Conv2D(64) × 2 → MaxPooling → Dropout
- **Block 3:** Conv2D(128) × 2 → MaxPooling → Dropout
- **Block 4:** Conv2D(256) × 2 → MaxPooling → Dropout
- **Classifier:** GlobalAveragePooling → Dense(512) → Dense(256) → Dense(5, softmax)

## Callbacks yang Digunakan
- `EarlyStopping` — hentikan training jika tidak ada peningkatan
- `ModelCheckpoint` — simpan model terbaik
- `ReduceLROnPlateau` — kurangi learning rate saat stagnan

## Hasil
| Metrik | Train Set | Test Set |
|--------|-----------|----------|
| Accuracy | ≥ 95% | ≥ 95% |
| Loss | < 0.15 | < 0.20 |

## Format Model yang Disimpan
| Format | Lokasi | Kegunaan |
|--------|--------|----------|
| SavedModel | `./saved_model/` | Server/Cloud deployment |
| TF-Lite | `./tflite/model.tflite` | Mobile & Embedded |
| TFJS | `./tfjs_model/` | Browser/JavaScript |

## Struktur Direktori
```
submission/
├── tfjs_model/
│   ├── group1-shard1of1.bin
│   └── model.json
├── tflite/
│   ├── model.tflite
│   └── label.txt
├── saved_model/
│   ├── saved_model.pb
│   └── variables/
├── notebook.ipynb
├── README.md
└── requirements.txt
```

## Cara Menjalankan

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download dataset
```bash
pip install kaggle
kaggle datasets download -d arjuntejaswi/plant-village
unzip plant-village.zip -d plant_village_dataset
```

### 3. Jalankan notebook
```bash
jupyter notebook notebook.ipynb
```

### 4. Atau gunakan Google Colab
Upload `notebook.ipynb` ke Google Colab, mount Google Drive, dan sesuaikan path dataset.

## Inference
Contoh inference menggunakan SavedModel sudah disertakan di bagian akhir notebook beserta output/screenshot.

---
*Dibuat untuk memenuhi kriteria submission Proyek Klasifikasi Gambar*
