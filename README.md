# Studi Ablasi Arsitektur CNN Berlapis untuk Klasifikasi Citra Mikroskopis Sel Darah pada Dataset BloodMNIST

Repositori ini berisi kode sumber, konfigurasi eksperimen, hasil evaluasi, dan catatan penelitian untuk proyek riset UAS Mata Kuliah Deep Learning (Kelas 7 INF A-B, 2026–2027).

- **Peneliti:** Muhamad Riza Rahmatullah (231730025)
- **Arsip Zenodo (DOI):** https://doi.org/10.5281/zenodo.25700023
- **Lisensi:** MIT License

---

## 1. Ringkasan Penelitian
Penelitian ini melakukan studi ablasi terhadap arsitektur *Convolutional Neural Network* (CNN) berlapis untuk klasifikasi 8 kelas citra mikroskopis sel darah perifer pada dataset **BloodMNIST** (28×28 RGB, total 17.092 citra). Empat skenario model dibandingkan menggunakan *random seed* dan *hyperparameter* identik (`seed=42`, Adam `lr=1e-3`, `batch_size=64`, `epochs=25`):

1. **Baseline_MLP:** 1 *hidden layer* `Dense(128)` setelah `Flatten`.
2. **Proposed_CNN:** 4 *hidden layer* terlatih dari 2 jenis layer (`Conv2D(32) → Conv2D(64) → Conv2D(128) → GAP → Dense(128)`).
3. **Var1_Shallow_CNN (Pengurangan Layer):** 3 *hidden layer* (`Conv2D(32) → Conv2D(64) → GAP → Dense(128)`).
4. **Var2_Separable_CNN (Penggantian Jenis Layer):** 4 *hidden layer* (`SeparableConv2D(32) → SeparableConv2D(64) → SeparableConv2D(128) → GAP → Dense(128)`).

---

## 2. Sumber Dataset
- **Dataset:** BloodMNIST dari kumpulan benchmark **MedMNIST v2** (Yang et al., 2023), yang bersumber dari dataset sel darah perifer mikroskopis oleh Acevedo et al. (2020).
- **Lisensi Dataset:** Creative Commons Attribution 4.0 (CC BY 4.0).
- **Pembagian Data Resmi:** Train = 11.959 citra | Validation = 1.712 citra | Test = 3.421 citra (8 kelas).
- **Cara Memperoleh:** Dataset otomatis diunduh saat menjalankan notebook melalui paket Python `medmnist` (`BloodMNIST(split=..., download=True)`).

---

## 3. Lingkungan & Cara Menjalankan Ulang (Reproduksibilitas)

### Versi Lingkungan Eksperimen
- **Python:** 3.13.18
- **Random Seed:** `42`
- **Library utama:** Lihat `requirements.txt` (`tensorflow==2.22.0`, `medmnist==3.0.2`, `numpy==2.4.6`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`, `seaborn==0.13.2`).
- **Akselerator:** Google Colab (T4 GPU).

### Langkah Menjalankan Ulang di Google Colab
1. Unggah `notebooks/UAS_DL_BloodMNIST.ipynb` ke Google Colab.
2. Pilih menu **Runtime → Change runtime type → T4 GPU**.
3. Jalankan seluruh sel secara berurutan (**Runtime → Run all**).
4. Seluruh metrik evaluasi (`.csv`), grafik (`.png`), dan bobot model terbaik (`.keras`) akan tersimpan otomatis di folder `uas_outputs/`.

### Langkah Menjalankan Ulang di Lokal
```bash
git clone https://github.com/rizarhmt/bloodmnist-cnn-ablation-uas.git
cd bloodmnist-cnn-ablation-uas
pip install -r requirements.txt
jupyter notebook notebooks/UAS_DL_BloodMNIST.ipynb
```

---

## 4. Ringkasan Hasil Eksperimen (Data Uji: 3.421 Citra)

| Model | Total Params | Train Time (s) | Best Epoch | Best Val Loss | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline_MLP | 302,216 | 23.94 | 23 | 0.6262 | 0.7662 | 0.7723 | 0.7055 | 0.7177 |
| Proposed_CNN | 111,688 | 73.77 | 20 | 0.2277 | 0.9278 | 0.9324 | 0.9099 | 0.9179 |
| Var1_Shallow_CNN | 29,128 | 39.91 | 22 | 0.2187 | 0.9126 | 0.8992 | 0.9142 | 0.9003 |
| **Var2_Separable_CNN** | **29,891** | **54.20** | **25** | **0.2062** | **0.9290** | **0.9339** | **0.9080** | **0.9186** |

---

## 5. Catatan Lanjutan Penelitian

### Hal yang Berhasil
- Penggunaan lapisan konvolusi + `GlobalAveragePooling2D` meningkatkan Macro-F1 secara drastis (+18,26 hingga +20,09 poin persentase dibanding `Baseline_MLP`) sambil memangkas jumlah parameter hingga 63–90%.
- Penggantian `Conv2D` standar ke `SeparableConv2D` (`Var2_Separable_CNN`) mencapai kinerja terbaik (Macro-F1 0,9186) sekaligus menurunkan parameter sebesar 73,24%, waktu latih 26,53%, dan menekan *overfitting* (*Final Val Loss* = 0,2062 tanpa *rebound*).
- Kelas dengan morfologi/warna khas (`platelet` F1 0,9958; `eosinophil` F1 0,9895) berhasil dikenali nyaris sempurna.

### Hal yang Gagal / Kurang Optimal
- Penambahan blok `Conv2D(128)` standar pada `Proposed_CNN` menyumbang 66,13% total parameter (73.856 parameter) dan memicu *overfitting* moderat setelah epoch 20 (*val_loss* naik dari 0,2277 ke 0,3486), sehingga rasio efisiensi terhadap `Var1_Shallow_CNN` kurang sepadan.
- Model masih kesulitan membedakan kelas yang memiliki kemiripan morfologi tinggi pada resolusi rendah, khususnya kesalahan klasifikasi `basophil` (54 kasus), `monocyte` (37 kasus), dan `neutrophil` (34 kasus) menjadi `immature granulocytes`, serta fenomena *overconfidence* Softmax (probabilitas 99–100% pada prediksi yang salah).

### Keterbatasan Penelitian
1. **Resolusi citra rendah (28×28 piksel):** Menghilangkan detail tekstur kromatin inti dan granula halus sel darah yang krusial secara hematologis.
2. **Evaluasi satu *seed*:** Pelatihan dilakukan pada satu nilai `seed=42` tanpa agregasi rata-rata multi-seed (*mean ± std*).
3. **Tanpa augmentasi data dan kalibrasi probabilitas:** Distribusi kelas BloodMNIST tidak seimbang (7,1% pada `lymphocyte`/`basophil` vs 19,5% pada `neutrophil`) dan output Softmax belum dikalibrasi.

### 3 Ide Pengembangan untuk Skripsi
1. **Klasifikasi Multi-Resolusi Berbasis *Depthwise Separable CNN* dengan *Attention Mechanism*:** Membandingkan dampak resolusi citra BloodMNIST (28×28, 64×64, 128×128, dan 224×224 pada MedMNIST+) dengan penambahan *Squeeze-and-Excitation* (SE) atau CBAM agar fitur granula halus pada `basophil` dan `immature granulocytes` lebih terpisah.
2. **Penanganan Ketidakseimbangan Kelas dan Kalibrasi Ketidakpastian (*Uncertainty Calibration*):** Menerapkan *Focal Loss* / *Class-Balanced Loss* serta *Temperature Scaling* atau *Monte Carlo Dropout* untuk mengurangi *overconfidence* pada kesalahan klinis berisiko tinggi.
3. **Explainable Deep Learning untuk Verifikasi Morfologi Hematologi:** Mengintegrasikan *Grad-CAM* atau *Score-CAM* pada model ringan `SeparableConv2D` serta menguji inferensi *edge-device* (misalnya Raspberry Pi atau aplikasi web lokal) untuk membantu *screening* awal di laboratorium berdaya komputasi terbatas.

---

## 6. Penggunaan Alat AI
Pengembangan kode awal, *debugging*, dan penyuntingan bahasa Inggris pada naskah dibantu oleh **Google Gemini**, sementara eksekusi eksperimen, validasi hasil, dan penyusunan akhir dilakukan oleh peneliti.
