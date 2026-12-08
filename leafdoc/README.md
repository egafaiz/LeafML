# Pengenal penyakit daun dengan aturan terima, tinjau, tolak

Final Project Pembelajaran Mesin, Informatika (Sains Data), Universitas Muhammadiyah Malang.
Model ResNet18 (layer4 dan kepala dilatih) untuk 27 kelas penyakit daun. Dilatih dengan foto laboratorium PlantVillage
(augmentasi dan rekomposisi latar), lalu diadaptasi dengan foto lapangan PlantDoc.

## Menjalankan aplikasi
    pip install -r requirements.txt
    streamlit run app.py
Aplikasi memuat `results/model_m3_s4.pt`. Foto contoh untuk uji ada di folder `contoh/` (PlantDoc, CC BY 4.0).

## Mengulang seluruh pelatihan
    pip install -r requirements-train.txt
    bash run_all.sh            # unduh data, persiapan, rekomposisi latar, bobot ImageNet, pelatihan
Tahapan: `prep/download_data.py` (data), `prep/prep.py` (audit pHash, partisi terkunci, cache 112 px),
`prep/recompose.py` (skenario S3), `prep/convert_resnet.py` (bobot ImageNet dari ONNX), `train_final.py` (S3 lalu S4, kalibrasi, ambang zona).
Pelatihan di CPU dua inti memakan sekitar 6 menit setelah data siap.

## Hasil model yang disertakan (seed 42, satu kali latih)
- Uji lapangan PlantDoc terkunci (769 foto): macro-F1 0.481, akurasi 50.3%, AUROC 0.924.
- Uji laboratorium PlantVillage (1.080 foto): macro-F1 0.930 setelah S3, 0.676 setelah adaptasi S4.
- Suhu kalibrasi 1.115. Ambang zona dari validasi PlantDoc: OK mulai 77%, tolak di bawah 40%.
- Zona pada uji lapangan: ok mencakup 19.5% foto dengan galat 8.7%; review mencakup 38.4% foto dengan galat 46.1%; reject mencakup 42.1% foto dengan galat 71.9%.

Angka ini dari satu seed. Laporan memakai rata-rata tiga seed (macro-F1 S4 100% sekitar 0,455), jadi selisih kecil wajar.

## Batasan
Foto diubah ke 112 px dan model dilatih di CPU dengan subsampel PlantVillage. Kelas tomat paling sering salah.
Hasil bukan diagnosis. Zona tinjau dan tolak berarti pemeriksaan oleh ahli.
