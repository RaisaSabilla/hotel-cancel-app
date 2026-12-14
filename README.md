# Prediksi Pembatalan Booking Hotel

Aplikasi web untuk memprediksi apakah sebuah booking hotel akan dibatalkan. Dibuat sebagai
**Tugas Besar Machine Learning - Part 3** (lanjutan Part 1: ide aplikasi, dan Part 2: pemodelan).

| | |
|---|---|
| Nama | Raisha Sabilla Junaedi Narios |
| NPM | 202343501440 |
| Dataset | [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotelbooking-demand) |
| Notebook Part 2 | [Google Colab](https://colab.research.google.com/drive/1ApPzg3xZSBmouT4eJouSYLjFepAZkJMm?usp=sharing) |

## Fitur

- **Prediksi satu booking**: isi form, lihat probabilitas batal, status (Aman / Waspada / Berisiko batal), dan saran tindakan.
- **Prediksi banyak booking**: unggah CSV, dapatkan daftar booking terurut dari yang paling berisiko, lalu unduh hasilnya.
- **Ambang batas dapat diatur** di sidebar. Menurunkan ambang menaikkan recall (lebih banyak pembatalan terdeteksi) dengan konsekuensi precision turun.

## Model

- Algoritma: Random Forest hasil tuning (`n_estimators=200`, `max_depth=20`, `min_samples_leaf=3`, `max_features=0.3`).
- Disimpan sebagai **satu pipeline scikit-learn** (StandardScaler + OneHotEncoder + Random Forest), jadi aplikasi cukup memberi data mentah.
- Performa pada data uji (Part 2): ROC-AUC 0,912 | Accuracy 0,847 | Precision 0,756 | Recall 0,651 | F1 0,699.
- File model ada di repositori ini:
  - `model_hotel_cancel.pth`: model yang dipakai aplikasi (disimpan dengan `joblib.dump`, bukan format PyTorch).
  - `model_hotel_cancel.pkl`: salinan identik, dipakai sebagai cadangan jika `.pth` tidak ada.
- Dilatih dengan **scikit-learn 1.6.1**. Versi ini dikunci di `requirements.txt` agar model bisa dimuat dengan benar.

## Menjalankan di komputer sendiri

Butuh Python 3.10 - 3.13.

```bash
git clone <URL-REPOSITORI-ANDA>
cd <nama-folder-repositori>

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501.

## Struktur proyek

```
.
├── app.py                    # aplikasi Streamlit (UI + prediksi)
├── model_hotel_cancel.pth    # model (dipakai aplikasi)
├── model_hotel_cancel.pkl    # salinan model (cadangan)
├── requirements.txt
├── .streamlit/
│   └── config.toml           # tema warna biru
├── data_contoh/
│   └── contoh_booking.csv    # contoh CSV untuk fitur prediksi massal
└── README.md
```

## Format CSV untuk prediksi massal

Gunakan kolom yang sama dengan dataset Hotel Booking Demand (tanpa `is_canceled`, `company`,
`reservation_status`, dan `reservation_status_date`). Kolom `total_nights` dihitung otomatis.
Lihat `data_contoh/contoh_booking.csv`. Pembersihan data mengikuti Part 2: `children` kosong menjadi 0,
`agent` kosong menjadi 0, `country` kosong menjadi `Unknown`.

## Batasan

- Data latih adalah booking tahun 2015-2017 dari dua hotel di Portugal. Untuk hotel atau periode lain, hasil hanya gambaran.
- Hasil berupa probabilitas, bukan kepastian. Recall kelas batal sekitar 65%, sehingga sebagian pembatalan tidak terdeteksi.
- Model Random Forest hasil tuning masih sedikit overfit ringan (selisih ROC-AUC train-test 0,062), seperti dibahas di laporan Part 2.
