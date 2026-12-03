# Wheelbot `Skripsi_P2_Robot_MJCF` — Mission 1 (seimbang & jalan) dan Mission 2 (tanjakan & tangga)

Training di **MuJoCo**, evaluasi interaktif di **Meshcat** (simulator **Drake**). Riwayat semua percobaan:
`CATATAN_PERCOBAAN.md` (A–E: PPO murni, F–G: memanjat dari persamaan + koreksi PPO, H: paket ini).

| | Isi | Pengendali |
|---|---|---|
| **Mission 1** | berdiri, maju, mundur, belok, tahan dorongan | PPO |
| **Mission 2 – tanjakan** | naik tanjakan | PPO (bobot awal Mission 1) |
| **Mission 2 – tangga** | jalan ke tangga, naik, berhenti, diam seimbang | PPO jalan (Mission 1) → **aturan dari persamaan τ_tahan** (+ koreksi PPO) → PPO seimbang (Mission 2) |

```
WheelBot_Sc2/
├── Mission1/              configs/ (env, ppo), envs/seimbang_jalan_env.py, train_mission1.py
├── Mission2/
│   ├── configs/           env_config.yaml + ppo_config.yaml (bagian PPO), tangga.yaml (aturan memanjat, koreksi, batas teruji)
│   ├── envs/medan_env.py  lingkungan training PPO (tanjakan, datar, tangga PPO murni)
│   ├── memanjat/          pengendali.py (ATURAN), kendali.py (kendali hibrida), lingkungan.py (simulasi tangga),
│   │                      gym_koreksi.py (training koreksi)
│   ├── train_mission2.py  --bagian ppo | koreksi | semua
│   └── uji_tangga.py      uji tangga banyak episode (tanpa browser)
├── shared/                model massa + scene MuJoCo, env dasar, observasi, persamaan titik berat, trainer PPO
├── evaluasi/              eval_dorongan.py, eval_jalan.py (jalan + tanjakan), eval_tangga.py (Meshcat),
│                          eval_mujoco.py (MuJoCo viewer, keempat jenis)
├── validation/            model Drake, kontrol Meshcat, cek model, cek_pose_memanjat.py
├── robot_model/           robot.xml + mesh (tidak diubah)
├── eval.py                satu pintu evaluasi (Meshcat, atau MuJoCo viewer dengan --mujoco)
├── run_all.py             semua training berurutan
└── output_training/       model terlatih (sudah ada di repo; ditimpa bila training dijalankan tanpa --out)
    ├── mission1/best_model.zip                     PPO jalan/seimbang
    ├── mission2/ppo/best_model.zip                 PPO tanjakan + seimbang setelah naik anak tangga
    └── mission2/koreksi/koreksi_gesek2.1.zip, ...2.0.zip   koreksi PPO per gesekan ban
```

## Pasang

```bash
git clone https://github.com/Nagisa-ws/WheelBot_Sc2.git
cd WheelBot_Sc2
pip install -r requirements.txt
```

Model terlatih sudah ada di `output_training/`, jadi evaluasi bisa langsung dijalankan. Semua perintah dijalankan dari
folder `WheelBot_Sc2`.

Drake tidak tersedia untuk Windows asli: jalankan evaluasi Meshcat di WSL2, Linux atau macOS. Training (MuJoCo) jalan
di mana saja.

## Training

```bash
python Mission1/train_mission1.py                     # Mission 1
python Mission2/train_mission2.py                     # Mission 2: bagian ppo lalu koreksi
python Mission2/train_mission2.py --bagian ppo        #   hanya PPO tanjakan/seimbang
python Mission2/train_mission2.py --bagian koreksi    #   hanya koreksi tangga
python run_all.py                                     # Mission 1 -> Mission 2 ppo -> Mission 2 koreksi
python run_all.py --menit 30 90 60 --out output_coba        # batas waktu tiap bagian, keluaran ke folder lain
```

Pilihan umum: `--timesteps N`, `--max-minutes M`, `--out FOLDER`, `--n-envs N`; Mission 1 dan bagian ppo juga
`--resume`, `--mu`, `--payload-height`. **Tanpa `--out`, training menimpa model di `output_training/`.** Bagian koreksi
dilatih di atas model jalan dan seimbang yang ada; bila keduanya dilatih ulang, koreksi juga harus dilatih ulang
(`run_all.py` melakukannya). Mission 2 tangga **tidak butuh training** untuk berjalan: aturannya langsung dipakai.

## Evaluasi di Meshcat

```bash
python eval.py                    # menu: dorongan, jalan, tanjakan, tangga
python eval.py tangga             # isi jumlah, tinggi, injakan (Enter = bawaan), lalu auto / manual
python eval.py tangga --mu 2.1    # gesekan ban (bawaan 2,2); koreksi PPO dipakai otomatis bila ada modelnya
python eval.py tanjakan           # isi sudut tanjakan (boleh beberapa: "5 10 15")
python eval.py tangga --batch --episodes 10 --rise 12 --n-steps 2     # tanpa browser, angka di terminal
python eval.py dorongan --batch ; python eval.py jalan --batch ; python eval.py tanjakan --batch
python Mission2/uji_tangga.py --mu 2.2 --tinggi 9 12 15 --jumlah 1 2 3   # uji tangga MuJoCo, banyak episode
```

Buka alamat yang dicetak (biasanya `http://localhost:7000`) dan klik area 3D supaya keyboard terbaca.

- **dorongan** (Mission 1): panah = arah dorongan, `-` `=` atau slider = gaya, `R` ulang, `Q` keluar.
- **jalan** (Mission 1): panah atas/bawah = kecepatan, kiri/kanan = belok, spasi = berhenti.
- **tanjakan** (Mission 2 PPO): terminal menanyakan sudut; kendali seperti `jalan`.
- **tangga**: terminal menanyakan **jumlah anak tangga, tinggi, lebar/panjang injakan** (Enter = 1, 12 cm, 55 cm; bawaan 12 cm karena itu yang tertinggi yang naik di Drake), lalu
  **auto** (robot jalan sendiri, naik, berhenti) atau **manual** (Anda mengemudi; begitu roda tertahan anak tangga
  aturan memanjat mengambil alih). **Tinggi yang diisi menjadi masukan pengendali** (d = √(2rh − h²)). Bila isian di
  luar rentang yang sudah diuji, terminal menampilkan **PERINGATAN** (`Mission2/configs/tangga.yaml → teruji`).

### Evaluasi di MuJoCo viewer (simulator training)

```bash
python eval.py --mujoco                 # menu yang sama; macOS: mjpython eval.py --mujoco
python eval.py tangga --mujoco          # isi jumlah, tinggi, injakan (Enter = 1, 15 cm, 55 cm), auto / manual
```

Di jendela viewer hanya tombol panah yang dipakai (atas/bawah = kecepatan, kiri/kanan = belok; huruf dan angka adalah
tombol tampilan viewer). Perintah lain diketik di terminal: `w` `s` `a` `d` `x`, dorongan `dp 80` / `bl 80` / `ki 80` /
`ka 80`, `r` ulang, `q` keluar. Di viewer MuJoCo tangga 13–15 cm naik seperti di tabel MuJoCo di bawah (di Meshcat
belum). Butuh layar (tidak untuk server tanpa layar).

## Algoritma tangga (hasil CATATAN F10 + H3)

```
jalan     PPO Mission 1 berjalan ke tangga
          roda membentur dinding -> arm berayun; begitu arm < −36° (stopper + 90°):
condong   τ = τ_tahan + 4·(laju condong − 16 °/s), minimal 1 N·m       τ_tahan = M·g·x_G(θ, φ) / (2·N₂)
          (arm berhenti di tengah ayunan -> minimal 5 N·m)
          begitu arm bersandar ≥ 0,2 s DAN x_G/d + 0,006·(laju condong − 16) ≥ 0,87:
dorong    τ = 10 N·m sampai x_G turun 0,1 d dari puncaknya dan ≤ 0,5 d
seimbang  PPO Mission 2 (saklar mode = 0) menegakkan badan; setelah arm normal lagi -> `jalan` (anak tangga berikutnya)
koreksi   (opsional) PPO ±2 N·m ditambahkan pada fase condong dan dorong
```

## Hasil

### Mission 1 (model `mission1/best_model.zip`)

Training: semua level kurikulum lulus — seimbang, maju-mundur, belok, dorongan 40 N (97 %), 80 N (87 %), 120 N
(85 %); 2,1 juta langkah. Drake (`eval.py dorongan --batch --trials 2`, dorongan 0,15 s): pulih dari dorongan ke depan
sampai 60–80 N, ke belakang sampai 120 N, dari samping sampai 140 N. Jalan (`eval.py jalan --batch`): semua gerakan
(maju, mundur, berhenti, belok di tempat, belok sambil maju) mengikuti perintah.

### Mission 2 – tanjakan (model `mission2/ppo/best_model.zip`)

Training: tanjakan 5°, 10° (100 %), 15° (80 %) lulus; 20° berhenti di 50 %. Drake (`eval.py tanjakan --batch`, gesekan
1,6): **naik 5°, 10°, 15° berhasil; 20° dan 25° tidak sampai**. **Turun: 5° berhasil, 10° dan 15° jatuh.**

### Mission 2 – tangga, MuJoCo (`uji_tangga.py`, 100 episode per sel, dengan pengacakan massa/motor/derau)

Berhasil = semua anak tangga dinaiki, berhenti, diam seimbang 1 s, tidak jatuh. Injakan 50–60 cm.

| Gesekan 2,2, tanpa koreksi | 1 anak tangga | 2 anak tangga | 3 anak tangga |
|---|---|---|---|
| 9 cm | 87 % | 82 % | 73 % |
| 12 cm | 91 % | 64 % | 59 % |
| 13 cm | 93 % | 70 % | 60 % |
| 15 cm | 94 % | 84 % | 79 % |

| Gesekan ban (1 anak tangga) | 9 cm | 12 cm | 13 cm | 15 cm |
|---|---|---|---|---|
| 1,2 | 83 % | **0 %** | – | – |
| 1,6 | 81 % | 87 % | **1 %** | – |
| 2,0 | 89 % | 90 % | 94 % | **0 %** (dengan koreksi 28 %) |
| 2,1 | – | – | – | 64 % (dengan koreksi **89 %**; 2 anak tangga 79 %) |
| 2,2 | 87 % | 91 % | 93 % | 94 % |
| 2,4 | – | – | – | 94 % (3 anak tangga 73 %) |

Lebar injakan (15 cm, 2 anak tangga): 40 cm 76 %, 50–60 cm 84 %, 80 cm 93 %.
Pola gesekan: berhasil bila gesekan ≥ kira-kira **d / (r − h)** (9 cm 1,17; 12 cm 1,61; 13 cm 1,79; 15 cm 2,23).

### Mission 2 – tangga, Drake / Meshcat (`eval.py tangga --batch`, tanpa pengacakan)

| Gesekan 2,2 | 1 anak tangga | 2 | 3 |
|---|---|---|---|
| 9 cm | 10/10 | 10/10 | 5/5 |
| 12 cm | 10/10 | 4/10 | 1/10 |
| 13 cm | 0/5 (gesekan 3,0: 5/5) | – | – |
| 15 cm | **0/10** (juga 0 pada 2,1 + koreksi, 4,0 dan 6,0) | – | – |

Gesekan 1,6: 9 cm 10/10, 12 cm 0/10.

## Batas — yang berhasil dan yang belum

**Berhasil (MuJoCo):** 1 anak tangga 9–15 cm pada gesekan 2,2 (87–94 %); 15 cm sampai gesekan 2,1 dengan koreksi
(89 %); 9 cm sampai 1,2; 12 cm sampai 1,6; 13 cm sampai 2,0. Tiga anak tangga 15 cm: 79 %.

**Belum / terbatas:**
- **15 cm di gesekan 2,0**: 0 % tanpa koreksi, 28 % dengan koreksi. 2,0 di bawah batas statis 2,23.
- **Beberapa anak tangga 9–13 cm**: 59–82 % (lebih rendah dari 15 cm).
- **Drake ≠ MuJoCo untuk ≥ 13 cm**: di Meshcat robot naik 9 dan 12 cm, tetapi 13 cm butuh gesekan 3,0 dan
  **15 cm tidak naik sama sekali** (roda tidak terangkat, juga pada gesekan 6). Penyebabnya belum diketahui (dugaan:
  model kontak ban di Drake berupa bola). Evaluasi Meshcat 15 cm saat ini **tidak** menunjukkan kemampuan robot yang
  terlihat di MuJoCo.
- **Turun tanjakan ≥ 10°** jatuh di Drake; tanjakan ≥ 20° tidak sampai.
- Belum diuji: tinggi < 9 cm atau > 15 cm, injakan < 40 cm atau > 80 cm, lebih dari 3 anak tangga, turun tangga,
  robot asli. Gesekan ban karet biasa di lantai kemungkinan jauh di bawah 2,2.
- Seimbang setelah naik memakai PPO Mission 2, bukan Mission 1 (Mission 1 tidak pernah dilatih dari pose arm di
  stopper; CATATAN F8).

## Yang diuji untuk paket ini

Dari folder kosong (paket diekstrak), lalu sekali lagi dari repo ini setelah di-push (`git clone`): semua perintah training dijalankan dengan anggaran sangat kecil (hanya memastikan
tanpa galat — **bukan** training penuh), evaluasi `dorongan`, `jalan`, `tanjakan`, `tangga` dijalankan dalam mode
`--batch` dan `--headless`, pertanyaan terminal (tangga dan tanjakan) diisi lewat masukan otomatis, dan
`uji_tangga.py`. Tampilan 3D di browser **tidak** dilihat (tidak ada browser di lingkungan uji). Training penuh dengan
kode paket ini **belum** dijalankan; model yang disertakan berasal dari run sebelumnya dengan kode yang sama
(Mission 1 = Tahap 1, Mission 2 ppo = Tahap 2, koreksi = putaran G4). Model bawaan memakai 17/18 masukan; training
ulang dengan paket ini memakai 19 masukan (ditambah titik berat hasil hitung). Keduanya bisa dipakai oleh evaluasi.
