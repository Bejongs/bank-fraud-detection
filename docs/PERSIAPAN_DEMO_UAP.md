# Persiapan demo UAP Machine Learning — Bank Fraud Detection

## Alur demo (sekitar 3–5 menit)

1. Buka halaman **Perbandingan**. Jelaskan masalah klasifikasi fraud yang imbalanced: hanya 1,10% dari 1 juta data berlabel fraud.
2. Bandingkan lima skenario pada threshold 0,5 dan threshold hasil validation. Fokus pada precision, recall, F1, dan AP, bukan accuracy saja.
3. Buka halaman **Metodologi**. Jelaskan split stratified 70/10/20, preprocessing, arsitektur FNN, XGBoost, serta eksperimen hyperparameter tambahan.
4. Buka halaman **Prediksi**. Edit nilai tabel contoh akademik, klik **Bandingkan prediksi**. Tunjukkan bahwa kedua model memproses baris yang sama.
5. Tunjukkan pemilihan baris dan tombol **Jelaskan prediksi XGBoost**, grafik TreeSHAP, serta ekspor CSV.
6. Tutup dengan keterbatasan, link repository, dan live demo.

## Pertanyaan yang mungkin diajukan asisten

**Apa yang diklasifikasikan?**  
Fraud pembukaan rekening bank, dengan target fraud_bool: 0 bukan fraud, 1 fraud. Dataset tabular BAF memiliki 31 fitur masukan dan 1 target.

**Mengapa membandingkan FNN dan XGBoost?**  
FNN mempelajari pola nonlinear melalui jaringan neural, sedangkan XGBoost menggabungkan pohon keputusan secara bertahap. Keduanya termasuk pilihan untuk tabular dalam modul UAP (XGBoost secara teknis adalah gradient boosting, bukan deep learning).

**Bagaimana preprocessing?**  
Numerik diimputasi median; kategori diimputasi modus lalu one-hot encoding. FNN menggunakan standardisasi numerik, XGBoost tidak. Pipeline di-fit hanya pada training dan digunakan kembali pada validation, testing, serta input web.

**Mengapa accuracy tinggi belum tentu bagus?**  
Kelas fraud sangat sedikit. Jika semua data diprediksi bukan fraud, accuracy test sekitar 98,90%, tetapi recall dan F1 fraud = 0.

**Apa fungsi class weight dan scale_pos_weight?**  
Meningkatkan kontribusi kesalahan kelas minoritas ketika training. Pembobotan tidak menambah jumlah data dan tidak menjamin semua metrik membaik.

**Mengapa threshold diubah?**  
Threshold 0,5 menghasilkan recall fraud sangat rendah pada XGBoost tuned. Threshold dipilih untuk F1 fraud tertinggi di validation, lalu dikunci untuk test. Threshold 0,101534 menghasilkan recall 31,28% dan F1 24,15%, tetapi precision turun menjadi 19,66%.

**Model mana yang dipakai di web?**  
FNN class weight dan XGBoost tuned, dengan model utama XGBoost tuned yang memiliki AP validation 16,94%, AP testing 17,67%, ROC-AUC 89,84% dan F1 testing 24,15%. Model tuned dilatih ulang dari konfigurasi terbaik dan digunakan untuk prediksi serta TreeSHAP.

**Apa hasil hyperparameter tuning?**  
Dalam eksperimen penuh, AP validation baseline 16,71% dan kandidat depth 4 dengan regularisasi 16,94%. Kandidat terpilih memiliki F1 testing 24,15% dan recall 31,28%. Pemilihan dilakukan berdasarkan AP validation; F1 validation sedikit turun. Model XGBoost tuned sekarang aktif di Prediksi (threshold 0,101534). Dibanding baseline historis, recall test naik 3,40 poin persentase tetapi precision dan accuracy turun.

**Apa bedanya feature importance dan SHAP?**  
Feature importance total split gain menjelaskan kontribusi pemisahan fitur secara global pada pohon. TreeSHAP menjelaskan kontribusi fitur untuk satu prediksi XGBoost, dalam log-odds. Positif menaikkan raw margin, negatif menurunkan; bukan nilai risiko aktual atau hubungan sebab-akibat.

**Apakah data edit membuat model training ulang?**  
Tidak. Data hanya ditransform dengan preprocessor terlatih lalu diprediksi oleh dua artefak. Dataset asli tidak berubah. Jika CSV awal berlabel dan isinya diubah, label lama diabaikan untuk mencegah evaluasi yang tidak valid.

**Apa keterbatasan?**  
Model masih melewatkan banyak fraud dan menimbulkan false positive. Split acak belum menguji generalisasi waktu, skor belum terkalibrasi, dan fairness belum diaudit. Ini prototipe akademik, bukan keputusan operasional terhadap orang nyata.

## Sebelum dikumpulkan

- Jalankan `python tests/smoke_test.py` setelah instalasi.
- Pastikan halaman Perbandingan, Prediksi, Metodologi dan TreeSHAP berjalan di live demo.
- Masukkan URL GitHub dan live demo di README dan spreadsheet UAP; verifikasi topik unik.
- Demonstrasikan kepada asisten yang ditugaskan.
