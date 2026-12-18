<div align="center">

# Human Orientation

**Mendeteksi arah hadap orang dalam 8 arah dari kamera ZED 2, lengkap dengan visualisasi kerangka tubuh.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![ZED SDK](https://img.shields.io/badge/ZED%20SDK-5.4.1-0078D4?style=flat-square)
![Jetson](https://img.shields.io/badge/Jetson%20Orin%20Nano-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Body](https://img.shields.io/badge/Body%20Tracking-BODY__38-orange?style=flat-square)

</div>

---

## Fitur

- **Arah hadap 8 sektor:** DEPAN, DEPAN-KANAN, KANAN, BELAKANG-KANAN, BELAKANG, BELAKANG-KIRI, KIRI, DEPAN-KIRI (sektor 45 derajat dengan hysteresis supaya label tidak berkedip).
- **Dua sumber sudut hadap:** dari geometri keypoint (bahu, pinggul, hidung) atau dari quaternion `global_root_orientation`.
- **Kalibrasi FRONT = 0 derajat** dan verifikasi konvensi sumbu dari gerakan nyata, bukan asumsi.
- **Penghalusan sudut** melingkar (konstanta waktu bisa diatur) agar tidak loncat di batas 0/360.
- **Uji bawaan:** uji 8 arah dan uji putaran 360 derajat. Hasilnya dihitung dari data yang direkam.
- **Visualisasi kerangka tubuh** dengan mode berwarna atau hitam-putih.

## Cara Pakai

**Kebutuhan:** ZED 2, ZED SDK 5.4.1 + PyZED, Python 3, OpenCV, NumPy.

```bash
python3 human_orientation_zed2.py --model medium
```

Opsi umum:

| Opsi | Fungsi |
|---|---|
| `--source geometry\|quaternion` | Sumber sudut hadap |
| `--model fast\|medium\|accurate` | Model body tracking |
| `--tau` | Konstanta waktu smoothing (detik) |
| `--margin` | Hysteresis label (derajat) |
| `--bw` | Tampilan hitam-putih |
| `--svo` | Putar ulang file SVO |
| `--selftest` | Uji matematika tanpa kamera |

**Kontrol saat berjalan:**

| Tombol | Aksi |
|---|---|
| `c` | Kalibrasi FRONT (hadap depan, diam 1 detik) |
| `v` | Verifikasi: putar 90 derajat ke kanan badan sendiri, diam 1 detik |
| `t` | Mulai uji 8 arah (`SPASI` merekam arah saat ini) |
| `w` | Mulai/stop uji putaran penuh |
| `p` | Cetak quaternion dan arah sumbu lokal (diagnostik) |
| `x` | Hapus kalibrasi |
| `q` / `ESC` | Keluar |

## Pengujian

```bash
python3 human_orientation_zed2.py --selftest
```

Self-test memeriksa **matematika murni** (quaternion, geometri yaw, penanganan data hilang) tanpa kamera. Ini bukan hasil akurasi dari kamera. Akurasi pada orang nyata perlu diukur lewat uji 8 arah (`t`) dan uji putaran (`w`).

## Catatan

- Skrip ini diuji dengan kamera dipasang di ketinggian sekitar 2,4 m. Pada posisi kamera yang jauh berbeda, hasil bisa bergeser dan kalibrasi FRONT perlu diulang.
- Sistem tidak menebak: kalau bahu dan pinggul tidak terdeteksi, atau sinyal hidung bertentangan, arah dikembalikan sebagai tidak tersedia.
- Arah dihitung relatif terhadap kamera, jadi kalibrasi FRONT perlu diulang kalau kamera dipindah.

## Penulis

Dibuat oleh **Pertiwi Susliani Arnoldus** ([@pertiwiar](https://github.com/pertiwiar)).

## Lisensi

MIT. Lihat berkas [LICENSE](LICENSE).
