# Pengenal penyakit daun yang tahu kapan harus ragu

Final Project Pembelajaran Mesin, Informatika (Sains Data), Universitas Muhammadiyah Malang.
ResNet18 (layer4 dan kepala dilatih) untuk 27 kelas penyakit daun. Dilatih dengan foto laboratorium PlantVillage
(augmentasi dan rekomposisi latar), lalu diadaptasi dengan foto lapangan PlantDoc. Setiap hasil disertai keyakinan terkalibrasi
dan zona keputusan: OK, tinjau, atau tolak.

## Isi dashboard
- **Periksa daun**: unggah, kamera, atau contoh. Pemeriksa kualitas foto (ketajaman, cahaya, ukuran daun, resolusi), zona keputusan,
  mode sederhana dan teknis (Grad-CAM, tiga dugaan teratas, perbandingan S1/S3/S4), ringkasan gejala bersumber, tombol koreksi dengan unduhan CSV.
- **Uji ketahanan**: slider kecerahan, rotasi, blur, dengan grafik titik mulai goyah.
- **Tukar latar**: daun yang sama pada enam latar, diuji pada S1, S3, S4.
- **Hasil riset**: perbandingan skenario, ambang keputusan interaktif, diagram kalibrasi, recall per kelas, konteks jurnal acuan.
- **Galeri kesalahan**: foto uji yang salah dengan keyakinan tinggi dan pasangan kelas yang tertukar.
- **Tentang**: model, data, batasan, sumber ringkasan gejala.

## Menjalankan aplikasi
    pip install -r requirements.txt
    streamlit run app.py
Aplikasi memuat `results/model_m3_s4.pt` (utama) dan, bila ada, `model_m3_s1.pt` dan `model_m3_s3.pt` untuk uji tukar latar dan perbandingan skenario.
Bobot disimpan setengah presisi (sekitar 22 MB per model). Aset evaluasi ada di `assets/`. Foto contoh ada di `contoh/` (PlantDoc, CC BY 4.0).

## Mengulang seluruh pelatihan
    pip install -r requirements-train.txt
    bash run_all.sh            # unduh data, persiapan, rekomposisi latar, bobot ImageNet, pelatihan S1/S3/S4, aset dashboard
Tahapan: `prep/download_data.py` (data), `prep/prep.py` (audit pHash, partisi terkunci, cache 112 px),
`prep/recompose.py` (skenario S3), `prep/convert_resnet.py` (bobot ImageNet dari ONNX), `train_final.py --scenario s1|s3|s4`
(pelatihan, kalibrasi, ambang zona), `make_assets.py` (galeri, kalibrasi, tukar latar, kualitas foto).
Pelatihan di CPU dua inti sekitar 4 menit untuk S1, 4 menit untuk S3, 10 menit untuk S4, setelah data siap.

## Hasil model yang disertakan (seed 42, satu kali latih, bobot setengah presisi)
| Skenario | macro-F1 uji lapangan | akurasi uji lapangan |
|---|---|---|
| S1 asli | 0,083 | 13,3% |
| S3 augmentasi + latar | 0,167 | 19,4% |
| S4 + adaptasi PlantDoc | 0,478 | 50,2% |

- S4: macro-F1 uji laboratorium PlantVillage 0,676. Suhu kalibrasi 1,115. Ambang zona dari validasi PlantDoc: OK mulai 77%, tolak di bawah 40%.
- Zona pada uji lapangan (769 foto): OK mencakup 19,5% foto dengan galat 8,7%; tinjau 38,4% dengan galat 46,1%; tolak 42,1% dengan galat 72,2%.
- Tukar latar (300 foto laboratorium x 6 latar): benar S1 43%, S3 78%, S4 49%.

Angka ini dari satu seed. Laporan memakai rata-rata tiga seed (macro-F1 S4 100% sekitar 0,455), jadi selisih kecil wajar.

## Batasan
Foto diubah ke 112 px dan model dilatih di CPU dengan subsampel PlantVillage. Kelas tomat paling sering salah.
Hasil bukan diagnosis. Zona tinjau dan tolak berarti pemeriksaan oleh ahli. Pemeriksa kualitas foto hanyalah heuristik;
pada uji lapangan terkunci penandanya belum terbukti meramalkan kesalahan model.
Foto PlantDoc di `contoh/` dan `assets/gallery/` berasal dari web; sebagian punya watermark penyedia foto. Periksa kembali lisensi sebelum dipublikasikan luas.
Ringkasan gejala di `info_kelas.py` bersumber dari halaman penyuluhan universitas (tautan di aplikasi); entri bertanda umum belum dicocokkan dengan sumber.
