# -*- coding: utf-8 -*-
"""Ringkasan gejala per kelas. Hanya informasi umum untuk membantu pengamatan, bukan diagnosis atau anjuran pengendalian.
Entri bertanda src berasal dari halaman penyuluhan pertanian (lihat SUMBER); entri bertanda umum=True adalah pengetahuan umum
yang belum kami cocokkan dengan sumber tertentu."""

SUMBER = {
    'psu_tomat': ('Penn State Extension: penyakit tomat', 'https://extension.psu.edu/tomato-diseases-and-disorders-in-the-home-garden'),
    'umass_tomat': ('UMass Extension: mengenali hawar tomat', 'https://www.umass.edu/agriculture-food-environment/vegetable/fact-sheets/recognizing-tomato-blights'),
    'udel_tomat': ('University of Delaware: bercak daun tomat', 'https://udel.edu/academics/colleges/canr/cooperative-extension/fact-sheets/leaf-spots-tomatoes'),
    'ncsu_tomat': ('NC State Extension: hawar awal tomat', 'https://content.ces.ncsu.edu/early-blight-of-tomato'),
    'uky_tomat': ('University of Kentucky: hawar awal dan Septoria', 'https://plantpathology.ca.uky.edu/files/ppfs-vg-25.pdf'),
    'msu_tomat': ('Mississippi State Extension: tomat rumah kaca', 'https://extension.msstate.edu/agriculture/crops/commercial-horticulture/greenhouse-tomatoes/diseases-and-abiotic-problems-greenhouse-tomatoes'),
    'ncsu_tylcv': ('NC State Extension: tomato yellow leaf curl virus', 'https://content.ces.ncsu.edu/tomato-yellow-leaf-curl-virus'),
    'ncsu_virus': ('NC State Extension: virus pada tomat', 'https://content.ces.ncsu.edu/virus-diseases-of-greenhouse-tomato-and-their-management'),
    'umn_apel': ('University of Minnesota Extension: bercak daun apel', 'https://apps.extension.umn.edu/garden/diagnose/plant/fruit/apple/leavesspots.html'),
    'umass_karat': ('UMass Extension: karat cedar-apel', 'https://www.umass.edu/agriculture-food-environment/fruit/fact-sheets/apple-ipm-cedar-apple-rust'),
    'psu_jagung': ('Penn State Extension: penyakit daun jagung', 'https://extension.psu.edu/not-every-spot-is-the-same-identifying-corn-leaf-diseases'),
    'uw_jagung': ('University of Wisconsin: panduan penyakit jagung', 'https://corn.agronomy.wisc.edu/Management/pdfs/A3879-02.pdf'),
    'ncsu_jagung': ('NC State Extension: penyakit utama jagung', 'https://content.ces.ncsu.edu/major-corn-diseases-in-north-carolina'),
}

SEHAT = 'Tidak ada penyakit dari 27 kelas yang dikenali. Model tidak melihat bagian tanaman lain, jadi tetap periksa batang, buah, dan sisi bawah daun.'
UMUM = ('Langkah aman yang berlaku umum: pisahkan tanaman yang dicurigai, hindari menyiram dari atas daun, buang sisa daun terinfeksi, '
        'dan tanyakan ke penyuluh pertanian setempat sebelum memilih cara pengendalian.')
VIRUS = ('Virus tidak bisa disembuhkan dengan menyemprot. Langkah umum: cuci tangan dan alat sebelum berpindah tanaman, '
         'cabut tanaman yang jelas terinfeksi, dan konsultasikan ke penyuluh.')

INFO = {
    'Apple scab': dict(gejala='Bercak daun hijau zaitun sampai cokelat dengan tepi tidak beraturan atau berbulu, lama-lama menjadi cokelat tua hingga hitam.', src=['umn_apel'], tindakan=UMUM),
    'Apple cedar rust': dict(gejala='Daun menguning lalu muncul bercak jingga terang bertepi merah. Penyakit ini butuh dua inang: apel dan juniper atau cedar di dekatnya.', src=['umn_apel', 'umass_karat'], tindakan=UMUM),
    'Apple healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Pepper bacterial spot': dict(gejala='Bercak kecil berair yang kemudian mengering menjadi cokelat pada daun paprika atau cabai.', src=[], umum=True, tindakan=UMUM),
    'Pepper healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Blueberry healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Cherry healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Corn gray leaf spot': dict(gejala='Lesi memanjang abu-abu sampai cokelat pucat dengan sisi sejajar yang dibatasi tulang daun, sehingga tampak persegi panjang. Biasanya mulai dari daun bawah.', src=['ncsu_jagung', 'psu_jagung'], tindakan=UMUM),
    'Corn blight': dict(gejala='Lesi besar berbentuk cerutu, abu-hijau sampai cokelat muda, panjang sekitar 2,5 sampai 15 cm, sejajar tulang daun (hawar daun jagung utara).', src=['uw_jagung', 'psu_jagung'], tindakan=UMUM),
    'Corn rust': dict(gejala='Bintil-bintil cokelat karat menembus permukaan daun, bisa muncul di kedua sisi daun.', src=['uw_jagung'], tindakan=UMUM),
    'Peach healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Potato early blight': dict(gejala='Bercak cokelat bercincin pada daun, umumnya mulai dari daun tua.', src=[], umum=True, tindakan=UMUM),
    'Potato late blight': dict(gejala='Bercak gelap berminyak yang cepat meluas dan bisa mematikan batang sampai seluruh tanaman jika dibiarkan.', src=['udel_tomat'], tindakan=UMUM),
    'Raspberry healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Soybean healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Squash powdery mildew': dict(gejala='Lapisan putih seperti tepung di permukaan daun labu.', src=[], umum=True, tindakan=UMUM),
    'Strawberry healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Tomato early blight': dict(gejala='Bercak dengan cincin konsentris seperti sasaran, cokelat gelap, biasanya mulai dari daun tua dan sering berbingkai kuning.', src=['uky_tomat', 'umass_tomat', 'ncsu_tomat'], tindakan=UMUM),
    'Tomato septoria': dict(gejala='Bercak kecil bulat dengan pusat pucat atau keputihan dan titik hitam kecil di tengahnya. Mulai dari daun tua.', src=['psu_tomat', 'uky_tomat'], tindakan=UMUM),
    'Tomato healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Tomato bacterial spot': dict(gejala='Bercak lebih kecil (sekitar 1,5 mm), bisa tampak berair di sisi bawah daun, dan bagian tengah bercak kadang rontok.', src=['ncsu_tomat'], tindakan=UMUM),
    'Tomato late blight': dict(gejala='Bercak gelap berminyak yang menyebar cepat dan dapat mematikan batang dan seluruh tanaman jika tidak ditangani.', src=['udel_tomat'], tindakan=UMUM),
    'Tomato mosaic virus': dict(gejala='Bercak hijau tua dan kuning tidak merata (mosaik), daun mengecil atau berubah bentuk seperti pakis, tanaman kerdil.', src=['ncsu_virus'], tindakan=VIRUS),
    'Tomato yellow curl virus': dict(gejala='Daun muda menguning dan melengkung, tanaman kerdil dan tampak bersemak, bunga rontok sebelum menjadi buah. Ditularkan kutu kebul.', src=['ncsu_tylcv'], tindakan=VIRUS),
    'Tomato leaf mold': dict(gejala='Bercak hijau pucat atau kuning di daun tua, dan kapang hijau zaitun di sisi bawah daun.', src=['msu_tomat'], tindakan=UMUM),
    'Grape healthy': dict(gejala=SEHAT, src=[], tindakan=''),
    'Grape black rot': dict(gejala='Bercak cokelat bulat pada daun anggur dengan titik hitam kecil di dalamnya.', src=[], umum=True, tindakan=UMUM),
}
