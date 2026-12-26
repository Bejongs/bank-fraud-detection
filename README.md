# Bank Fraud Detection — UAP Machine Learning

[**Live Demo (Streamlit)**](https://bank-fraud-detection-ml.streamlit.app) · [Repository GitHub](https://github.com/Bejongs/bank-fraud-detection)

Prototipe web UAP Machine Learning bertema **Economy** untuk demonstrasi klasifikasi fraud pembukaan rekening bank menggunakan Feedforward Neural Network (FNN) dan XGBoost.

### Tema antarmuka — Green Glass

Versi ini mengadopsi nuansa dark-green, aksen hijau terang, kartu data transparan, dan layout responsif yang terinspirasi referensi desain, dengan identitas Bank Fraud Detection sendiri. Tombol **Mulai simulasi prediksi** berpindah langsung ke halaman Prediksi; seluruh fitur evaluasi dan inferensi tetap dipertahankan.

### Tujuan penelitian

Dataset pembukaan rekening memiliki kelas fraud yang sangat minoritas. Penelitian ini bertujuan membandingkan FNN dan XGBoost, menguji pengaruh pembobotan kelas dan penyesuaian threshold, serta memberikan aplikasi interaktif untuk membaca hasil model dan menjelaskan kontribusi fitur.

Aplikasi memanfaatkan FNN class weight dari notebook utama dan XGBoost tuned dari training ulang kandidat hyperparameter terpilih. Streamlit **tidak melakukan training ulang**. Aplikasi ini hanya untuk demonstrasi akademik, bukan sistem pengambilan keputusan terhadap nasabah nyata.

## Dataset

- Sumber: [Bank Account Fraud Dataset (NeurIPS 2022) — Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).
- File training: `Base.csv`.
- Jumlah data: 1.000.000 baris, 32 kolom (31 fitur + target `fraud_bool`).
- Bukan fraud (0): 988.971 data (98,8971%).
- Fraud (1): 11.029 data (1,1029%).
- Stratified split: 70% training, 10% validation, 20% testing.
- Preprocessor di-fit hanya pada training; threshold dipilih berdasarkan F1-score validation.

## Model dan eksperimen

Lima skenario dibandingkan: FNN baseline, FNN class weight, XGBoost baseline, XGBoost scale pos weight (empat hasil historis notebook utama), serta XGBoost tuned (model terbaru). Masing-masing dievaluasi pada threshold 0,5 dan threshold yang dioptimalkan pada validation.

Hasil testing setelah threshold tuning (dari `artifacts/test_results.csv`):

| Model | Precision | Recall | F1-score | Average Precision |
|---|---:|---:|---:|---:|
| FNN Baseline | 22,00% | 20,44% | 21,19% | 14,05% |
| FNN Class Weight | 20,20% | 23,44% | 21,70% | 15,09% |
| XGBoost Baseline | 21,26% | 27,88% | 24,12% | 17,49% |
| XGBoost Scale Pos Weight | 21,71% | 25,48% | 23,44% | 17,13% |
| **XGBoost Tuned (aktif)** | **19,66%** | **31,28%** | **24,15%** | **17,67%** |

**Model utama aktif:** XGBoost tuned (kandidat Shallower + regularization), AP validation 0,16942569, threshold optimal 0,10153417, best_iteration 262 (263 boosting rounds digunakan). Accuracy testing 97,83%, ROC-AUC 89,84%, F1 24,15%, recall fraud 31,28%. FNN class weight tetap aktif sebagai pembanding dengan threshold 0,913027.

Dari 2.206 fraud di test set, XGBoost tuned mendeteksi 690 fraud, melewatkan 1.516 fraud, dan menghasilkan 2.819 false positives. Dibanding XGBoost baseline historis pada split yang sama, recall naik dari 27,88% ke 31,28% (+3,40 poin persentase), AP naik dari 17,49% ke 17,67% (+0,19 pp berdasarkan angka penuh), sedangkan precision turun dari 21,26% ke 19,66% dan accuracy turun dari 98,07% ke 97,83%. F1 hampir sama (24,12% → 24,15%). Perbandingan tersebut adalah dua run dengan threshold masing-masing dari validation, bukan bukti peningkatan semua metrik.

Prediksi selalu bukan fraud menghasilkan accuracy 98,90% pada test set, tetapi F1 dan recall fraud bernilai 0. AP validation digunakan untuk pemilihan model. Pada XGBoost tuned sendiri, threshold default 0,5 memberi F1 6,57% dan recall 3,49%, sedangkan threshold hasil validation memberi F1 24,15% dan recall 31,28%. Precision turun dari 55,40% ke 19,66%. Ini trade-off klasifikasi minoritas; bukan peningkatan accuracy. Model belum dikalibrasi, belum diaudit fairness, dan split acak belum menguji generalisasi temporal.

### Arsitektur

- **FNN:** input hasil preprocessing, Dense 128 (ReLU), Batch Normalization, Dropout 0,30, Dense 64 (ReLU), Dropout 0,20, Dense 32 (ReLU), Dense 1 (sigmoid), optimizer Adam (learning rate 0,001), binary cross-entropy, maksimal 30 epoch, batch 2048, early stopping berdasarkan PR-AUC validation.
- **XGBoost tuned (aktif):** gradient boosted decision trees, objective binary:logistic, maksimal 500 estimators, max_depth 4, learning_rate 0,07, min_child_weight 3, reg_lambda 2, subsample 0,8, colsample_bytree 0,8, scale_pos_weight 1, early stopping 25 putaran menurut AUCPR validation; best_iteration 262 (263 rounds aktif). Model baseline historis menggunakan depth 6 dan learning rate 0,05. FNN adalah deep learning, sedangkan XGBoost bukan; keduanya tercantum sebagai pilihan model untuk data tabular pada modul UAP.

Notebook `Kode/UAP_Ekonomi_Bank_Fraud_FNN_XGBoost_Imbalance.ipynb` menyimpan empat eksperimen awal dan menghasilkan FNN aktif. `Kode/train_tuned_xgboost.py` melatih ulang kandidat terbaik dari `Kode/tuning_full`, kemudian mengekspor XGBoost baru, preprocessing, threshold, metadata, dan dua baris evaluasi baru. Hasil training ulang cocok dengan kandidat tuning penuh sebelumnya. Notebook tanpa suffix Imbalance adalah eksperimen lebih awal.

## Struktur folder

Letakkan file aplikasi di folder utama project yang sama dengan folder `artifacts`. Simpan konfigurasi tema sebagai `.streamlit/config.toml` agar warna dan typography konsisten:

```text
BankFraudDetection/
├── app.py
├── xai.py
├── .gitignore
├── tests/
│   ├── smoke_test.py
│   └── ui_smoke_test.py
├── docs/
│   └── PERSIAPAN_DEMO_UAP.md
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── fnn.keras
│   ├── metadata.json
│   ├── preprocessor_fnn.joblib
│   ├── preprocessor_xgb.joblib
│   ├── test_results.csv
│   ├── validation_results.csv
│   └── xgboost.json
└── Kode/
    ├── Base.csv                                      # tambahkan sendiri; tidak disertakan dalam ZIP deploy
    ├── UAP_Ekonomi_Bank_Fraud_FNN_XGBoost.ipynb
    ├── UAP_Ekonomi_Bank_Fraud_FNN_XGBoost_Imbalance.ipynb
    ├── tuning_xgboost.py
    ├── train_tuned_xgboost.py
    ├── tuning_pilot/                                  # hasil subset training
    └── tuning_full/                                   # hasil training penuh
```

File `Base.csv` dan notebook tidak diperlukan untuk menjalankan web. ZIP distribusi/deployment tidak menyertakan Base.csv karena ukuran aslinya sekitar 213 MB; salin file dari project awal ke folder Kode apabila ingin training ulang atau menjalankan tuning. Notebook memakai path relatif terhadap direktori kerja; jalankan dari Kode/ atau sesuaikan DATA_PATH. Jika mengulang training, OUTPUT_DIR harus diarahkan secara eksplisit ke folder artefak baru untuk menjaga hasil asli sampai hasil baru diverifikasi. Jangan mengganti nama artefak, dan jangan mengganti versi scikit-learn sendiri: objek preprocessor berasal dari scikit-learn 1.7.0.

## Instalasi dan menjalankan (Windows / VS Code)

Rekomendasi Python 3.12 64-bit. Jika belum memiliki salinan repository, clone terlebih dahulu:

```powershell
git clone https://github.com/Bejongs/bank-fraud-detection.git
cd bank-fraud-detection
```

Buka folder project di VS Code, lalu jalankan perintah dari terminal PowerShell di folder utama project.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan terminal (biasanya http://localhost:8501). Untuk menghentikan aplikasi, tekan Ctrl+C di terminal. Aplikasi menggunakan CPU untuk inferensi, sehingga GPU tidak diwajibkan.

Jika instalasi berhasil tetapi inferensi mengalami kendala kompatibilitas, cek versi training pada Colab dengan `pip show tensorflow keras xgboost scikit-learn joblib numpy` dan cocokkan environment. Versi scikit-learn 1.7.0, Keras 3.13.2, dan XGBoost 3.4.1 mengikuti artefak. Smoke test versi final berhasil pada Linux, Python 3.12, TensorFlow CPU 2.22.1, Streamlit 1.69.0, Altair 6.4.0, NumPy 2.2.6, dan pandas 2.2.3. Requirements memilih tensorflow-cpu pada Linux; Windows/macOS memakai tensorflow dalam rentang kompatibel. Versi TensorFlow training asli belum diketahui persis.

## Fitur aplikasi

1. **Perbandingan:** grafik interaktif pilihan metrik dan heatmap skor lima skenario, confusion matrix berwarna dengan frekuensi dan persentase per kelas aktual, analisis efek pembobotan dan threshold tuning, tabel evaluasi lengkap, serta feature importance XGBoost berdasarkan total split gain.
2. **Prediksi:** edit contoh 12 baris atau unggah CSV 31 fitur kemudian edit langsung seperti spreadsheet. Tabel mendukung angka, dropdown kategori, tambah/hapus baris, reset, dan unduh kembali data input. FNN class weight dan XGBoost tuned memproses tabel terbaru dengan threshold masing-masing yang dikunci dari validation. Grafik distribusi prediksi, matriks kesesuaian antar-model, tabel per baris, filter perbedaan, dan unduh hasil. Kolom target `fraud_bool` opsional; jika CSV berlabel tidak diedit, web menampilkan evaluasi pada CSV tersebut. Jika data diedit, label asli tidak digunakan lagi.
3. **Metodologi:** visualisasi distribusi dan pembagian data, arsitektur FNN/XGBoost, pembobotan, hasil validation, hasil eksperimen tuning pilot/penuh, dan keterbatasan penelitian.
4. **TreeSHAP (XAI lokal):** setelah menjalankan prediksi, pilih baris pada halaman Prediksi dan klik **Jelaskan prediksi XGBoost**. Grafik menunjukkan 10 kontribusi absolut terbesar dan detail 31 fitur; CSV penjelasan dapat diunduh.

### Explainable AI

- **Global:** feature importance XGBoost diambil dari total split gain sampai best iteration. Gain dinormalisasi menjadi 100% dan fitur one-hot dijumlahkan kembali ke 31 fitur asal. Ini bukan SHAP global.
- **Lokal:** TreeSHAP eksak melalui API bawaan XGBoost (`Booster.predict(..., pred_contribs=True)`), tanpa perlu library SHAP terpisah. Batas boosting rounds sama dengan model inferensi (best_iteration + 1). Nilai one-hot dijumlahkan secara bertanda ke fitur asal. Nilai positif menaikkan raw margin, nilai negatif menurunkannya, bukan persen probabilitas. Pemeriksaan numerik memastikan bias + jumlah kontribusi sama dengan raw margin serta sigmoid margin sama dengan skor prediksi. XAI lokal hanya untuk XGBoost, bukan FNN.

Kontribusi fitur menjelaskan keluaran model, bukan sebab-akibat atau bukti risiko nyata.

Kelima skenario tersedia untuk **perbandingan evaluasi**, sedangkan inferensi langsung tersedia untuk FNN class weight dan XGBoost tuned. Tidak ada training ulang atau penentuan threshold berdasarkan testing.

Contoh CSV berisi 12 baris yang diambil dari dataset proyek dengan 6 baris per kelas untuk demonstrasi format. Contoh ini tidak representatif atas prevalensi fraud asli dan tidak digunakan untuk mengukur performa eksperimen. Skor keluaran model bukan estimasi risiko yang terkalibrasi. Hanya gunakan data akademik yang diizinkan; jangan unggah data pribadi ke aplikasi.

## Pengujian program

Sesudah instalasi, jalankan smoke test dari folder utama:

```powershell
.\.venv\Scripts\python.exe tests/smoke_test.py
```

Pengujian memuat kedua model terlatih aktif, memvalidasi input tabel yang telah diedit, menjalankan 12 baris prediksi, dan menguji konsistensi TreeSHAP pada dua baris. Tidak membutuhkan Base.csv atau training ulang. Untuk menguji navigasi dan interaksi Streamlit secara otomatis (`AppTest`), jalankan:

```powershell
.\.venv\Scripts\python.exe tests/ui_smoke_test.py
```

File `docs/PERSIAPAN_DEMO_UAP.md` memuat panduan demo dan tanya jawab berdasarkan hasil aktual.

## Eksperimen hyperparameter tambahan (opsional)

`Kode/tuning_xgboost.py` mencoba tiga kombinasi max_depth, learning_rate, min_child_weight, dan reg_lambda. Split 70/10/20 menggunakan seed dan stratifikasi yang sama. Hyperparameter dipilih berdasarkan AP validation, threshold berdasarkan F1 validation; test hanya dievaluasi pada kandidat terpilih. Hasil disimpan terpisah dan **tidak menimpa artefak utama**. Eksperimen eksplorasi ini tidak menjamin performa meningkat.

Hasil eksperimen aktual yang disertakan:

| Kandidat | Max depth | Learning rate | Min child weight | Reg lambda | AP validation (full) |
|---|---:|---:|---:|---:|---:|
| Baseline config | 6 | 0,05 | 1 | 1,0 | 16,71% |
| Shallower + regularization | 4 | 0,07 | 3 | 2,0 | **16,94%** |
| Deeper + regularization | 8 | 0,035 | 3 | 3,0 | 16,83% |

Eksperimen penuh menggunakan 700.000 training, 100.000 validation, 200.000 testing. Kandidat shallow terpilih berdasarkan AP validation, naik 0,23 poin persentase dibanding kandidat baseline pada **run tuning yang sama**. F1 validation justru sedikit turun (23,67% → 23,55%), sehingga tidak semua metrik meningkat. Test kandidat terpilih: accuracy 97,83%, precision 19,66%, recall 31,28%, F1 24,15%, ROC-AUC 89,84%, AP 17,67%. Test hanya dilakukan pada kandidat terpilih; bukan dasar pemilihan model. Kandidat ini kemudian dilatih ulang dengan konfigurasi dan split yang sama; nilai AP validation, threshold, best_iteration, confusion matrix, serta metrik test cocok dengan run sebelumnya. Model baru dipakai sebagai XGBoost tuned di web dan TreeSHAP mengikuti model baru. Empat metrik historis tetap disertakan.

Eksperimen pilot menggunakan 100.000 baris training dan maksimum 150 estimators; AP validation baseline 14,65% dan kandidat shallow 15,40%. Kode, config, dan CSV hasil berada di `Kode/tuning_pilot/` serta `Kode/tuning_full/`. Hasil keduanya tampil di halaman Metodologi.

Setelah menambahkan Base.csv, jalankan ulang contoh cepat pada subset training:

```powershell
.\.venv\Scripts\python.exe Kode/tuning_xgboost.py --train-rows 100000 --max-estimators 150
```

Jalankan eksperimen penuh (lebih lama) dengan:

```powershell
.\.venv\Scripts\python.exe Kode/tuning_xgboost.py
```

Output: `Kode/tuning_results/validation_candidates.csv`, `selected_test_metrics.csv`, dan `run_config.json`. Jika hanya menjalankan subset, laporkan sebagai eksperimen subset; jangan bandingkan langsung sebagai pengganti hasil training penuh tanpa menyebut perbedaan jumlah data dan estimator.

## Training ulang dan ekspor model tuned

**Tidak perlu menjalankan training ulang untuk menggunakan ZIP ini.** Artefak aktif sudah siap.

Jika ingin mereproduksi XGBoost tuned dari Base.csv asli:

```powershell
.\.venv\Scripts\python.exe Kode/train_tuned_xgboost.py
```

Script memilih konfigurasi pemenang dari `Kode/tuning_full/validation_candidates.csv`. Preprocessor di-fit pada 700.000 data training; 100.000 validation dipakai untuk early stopping dan threshold; 200.000 testing hanya dievaluasi setelah pemilihan dikunci. Ketujuh file diekspor ke folder BARU `artifacts_tuned/`, dengan FNN dan preprocessornya dipertahankan. Backup `artifacts/` lama, lalu ganti seluruh folder dengan `artifacts_tuned/` dan restart Streamlit. Jangan mencampur file dari model/threshold yang berbeda.

Notebook Imbalance masih mereproduksi empat eksperimen awal. Jika ingin melatih FNN juga, jalankan notebook dengan OUTPUT_DIR terpisah, lalu gunakan folder hasil notebook sebagai `--source-artifacts` bagi script tuned. Model XGBoost tuned bukan model baseline yang terakhir diekspor oleh notebook awal.

## Deployment ke Streamlit Community Cloud

1. Buat repository GitHub untuk proyek UAP.
2. Masukkan app.py, xai.py, requirements.txt, README.md, .gitignore, .streamlit/config.toml, tests/, notebook dan script di Kode/, serta tujuh artefak pada folder artifacts.
3. Jangan commit `Base.csv` karena ukurannya besar; cantumkan link sumber dataset. Jangan commit `.venv`, cache, secrets, atau data pribadi. Periksa lisensi dataset dan izin redistribusi contoh sebelum publikasi.
4. Buka Streamlit Community Cloud, buat app dari repository tersebut, pilih branch yang benar dan main file path `app.py`.
5. Bila pilihan versi Python tersedia, gunakan Python 3.12 yang sama dengan environment lokal.
6. Uji dashboard, kedua model, contoh CSV, dan unduh prediksi. Setelah deployment berhasil, tambahkan tautan live demo ke README dan spreadsheet UAP.

Contoh cara staging dengan Git (jalankan dari project yang sudah diinisialisasi Git):

```powershell
git add app.py xai.py requirements.txt README.md .gitignore .streamlit/config.toml artifacts/ tests/ Kode/ docs/
git status
git commit -m "Build Streamlit fraud classification demo"
```

Pastikan `Base.csv` dan file lokal lainnya tidak masuk daftar staging sebelum commit.

**GitHub:** [https://github.com/Bejongs/bank-fraud-detection](https://github.com/Bejongs/bank-fraud-detection)

**Live demo:** [https://bank-fraud-detection-ml.streamlit.app](https://bank-fraud-detection-ml.streamlit.app)

Status deployment (26 Desember 2026): aplikasi berhasil dibuka dari browser; dashboard menampilkan lima skenario evaluasi dan halaman Prediksi menampilkan FNN class weight, XGBoost tuned (263 boosting rounds), serta tabel input yang dapat diedit. Uji inferensi dan TreeSHAP lokal telah dilakukan; lakukan juga uji prediksi, CSV dan XAI pada deployment sebelum demo.

