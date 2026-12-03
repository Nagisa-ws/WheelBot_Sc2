# Catatan percobaan: masalah, solusi, dan hasil

Catatan ini merekam semua masalah yang ditemui selama membuat model PPO untuk robot `Skripsi_P2_Robot_MJCF`, solusi
yang dicoba, dan hasilnya, termasuk yang gagal. Urutannya kronologis.

**Aturan menilai hasil.** Sebuah perbaikan baru disebut berhasil bila success rate **terus naik** selama latihan.
Angka yang naik-turun di sekitar satu nilai dianggap belum berhasil. Semua angka berasal dari simulasi (latihan di
MuJoCo, CPU 2 inti, 8 lingkungan paralel).

**Istilah.**
- *Titik berat di depan poros* (x_G): jarak mendatar titik berat robot dari poros roda, ke arah anak tangga.
- *Jarak ke tepi* (d): jarak mendatar tepi anak tangga dari poros roda saat ban menempel, `d = √(2rh − h²)`.
  Untuk 14 cm d = 22,7 cm, untuk 15 cm d = 23,2 cm.
- *Pose memanjat*: robot ditaruh di depan anak tangga, arm bersandar di stopper depan, badan condong.
- *Tingkat pose-86, pose-82, pose-78, ...*: titik berat awal diacak antara 86 % (82 %, 78 %, ...) dan 93 % dari d.
  Makin kecil angkanya, makin banyak condong yang harus ditambah robot sendiri.

---

## A. Menyamakan model dengan model supervisor

| # | Masalah | Solusi | Hasil |
|---|---|---|---|
| A1 | Model kita gagal di tangga tinggi, model supervisor naik 12–13 cm. | Massa disamakan (badan 4,34 kg, arm + motor 3,04 kg, roda 3,50 kg) + beban 2 kg di 0,85 m atas pivot arm, gesekan ban 1,6, kurva motor linear. | Cek fisik tanpa policy (torsi tetap dari pose memanjat): 3–13 cm naik, 14–15 cm tidak. **Sama dengan hasil supervisor.** Model sudah setara. |
| A2 | Apakah menggeser beban 2 kg mengubah batas tinggi? | Cek fisik pada 0,75 / 0,95 / 1,05 m. | Batas tinggi tidak berubah; hanya condong yang diperlukan di 12 cm berubah (43° / 39° / 37°). Batas 14–15 cm ditentukan gesekan (15 cm baru naik pada gesekan 2,0). |

## B. Tahap 2 (tanjakan dan tangga, kurikulum 3 → 15 cm)

| # | Masalah | Solusi | Hasil |
|---|---|---|---|
| B1 | Episode tangga sering habis waktu padahal roda sudah di atas. | Waktu episode diperpanjang, jarak awal dipendekkan, kecepatan perintah dinaikkan. | Membantu sedikit; 3 cm lulus. |
| B2 | Robot nyaman tertahan di depan anak tangga (hadiah per langkah positif). | Penalti waktu dinaikkan, hadiah titik berat diperkuat. | Robot berhenti diam, tetapi beralih ke "menabrak". |
| B3 | Robot naik dengan satu roda, berputar, keluar jalur. | Kenaikan dihitung dari roda yang lebih rendah; penalti selisih tinggi roda dan simpangan arah. | Berhasil: kedua roda naik bersama. |
| B4 | Robot hampir tidak pernah mengalami pose condong yang benar. | 35 % episode tangga dimulai dari pose memanjat. | Dari pose itu keberhasilan 6 cm naik 33 % → 47–62 %; dari jalan biasa tidak membaik. |
| B5 | Kemampuan jalan di lantai datar rusak setelah belajar tangga. | Saklar "mode memanjat" (masukan ke-18, diatur operator). | Jalan pulih (perintah 0,5 m/s → 0,50 m/s; sebelumnya 0,83). Tangga tidak berubah. |
| B6 | Kemampuan lama hilang di awal Tahap 2. | Derau eksplorasi saat pindah tahap diturunkan (log_std −1,0 → −1,6). | 3 cm lulus pada 0,9 juta langkah (sebelumnya 1,4 juta); jalan datar terjaga. |
| B7 | Setelah di atas robot lama sekali baru diam (7,5 s). | Bonus berhasil dinaikkan (60 → 300). | Waktu sampai diam turun ke 2,5 s. |
| B8 | Robot tiba di atas terlalu cepat dan condong, lalu jatuh ke depan. | Penalti kecepatan dan condong setelah di atas. | **Gagal:** robot berhenti mencoba memanjat, 6 cm turun ke 0 %. Penalti dimatikan. |

**Akhir Tahap 2:** tangga 3 cm andal (5–6 dari 6 di Drake), 6 cm 0–1 dari 6; tanjakan sampai 15°.

## C. Tahap 3 (langsung di anak tangga tinggi, gesekan 3,0)

| # | Tinggi | Masalah | Solusi | Hasil |
|---|---|---|---|---|
| C1 | 15 cm | Dari pose dengan titik berat 90–100 % d, robot selalu naik tetapi jatuh ke depan (berhasil 6–10 %). | Uji pengendali tulis-tangan: torsi penuh dari berbagai pose. | Ditemukan: bila titik berat sudah tepat di atas tepi, motor tidak punya sisa torsi untuk menegakkan badan. Dari 80–90 % d, torsi penuh menaikkan robot dan tiba hampir seimbang. |
| C2 | 15 cm | Pose awal terlalu condong. | Pose awal 80–92 % d, sasaran titik berat 85 % d. | Berhasil langsung 46–63 %, **tetapi turun ke 18–25 % selama latihan.** |
| C3 | 15 cm | Dugaan: "hampir diam" lebih untung daripada selesai. | Episode tidak diakhiri saat berhasil. | Tetap turun (62 % → 21 %). Bukan penyebabnya. |
| C4 | 15 cm | Dugaan: pembaruan policy terlalu kasar saat pindah tahap. | Fungsi nilai dilatih dulu 300 ribu langkah, laju belajar 5e-5, clip 0,1. | Penurunan melambat (61 → 56 %), tidak naik. |
| C5 | 15 cm | Hasil ditentukan pose awal: ada jendela sempit yang selalu berhasil, di luarnya selalu gagal. | Peta keberhasilan terhadap condong awal dan sudut arm; tingkat pertama dipersempit ke 86–93 % d, arm 2–8° dari stopper. | **pose-86 lulus 87 %.** Robot mampu naik 15 cm dan berdiri diam bila pose awalnya pas. |
| C6 | 15 cm | Di luar jendela, robot langsung mengangkat roda (terlalu dini), naik 11–14 cm, lalu menggelinding turun. | Hadiah "roda naik" hampir dihapus, hukuman jatuh 60, penalti mengangkat terlalu dini. | Tidak naik (26–33 %, lalu 58 → 42 %). Belakangan diketahui hukuman jatuh 60 membuat robot main aman (lihat C9). |
| C7 | 15 cm | Dugaan: robot tidak bisa menghitung posisi titik beratnya cukup teliti. | Persamaan titik berat khusus robot ini (dari kemiringan badan + sudut arm, cocok 0,0 mm) diberikan sebagai masukan ke-19. | Tidak membantu (pose-78: 41 → 10–15 %). Masalahnya bukan mengetahui, melainkan melakukan. |
| C8 | 14 cm | Permintaan: turunkan tinggi. | Latihan diulang di 14 cm. | pose-86 89 %, pose-82 81 % (kemampuan bawaan dari 15 cm). pose-78: 44 → 28 %, jalan datar turun ke 1 %. Tembok yang sama. |
| C9 | 14 cm | Latihan selalu memperburuk robot; hadiah rata-rata ikut turun. | Sistem reward dirombak: hanya **kemajuan** yang dibayar (condong, roda naik, tiba seimbang, sampai titik berhenti, berdiri diam); saat jatuh hadiah kemajuan ditarik; hukuman jatuh 15; jangkauan pandang PPO 2 s → 6,7 s (gamma 0,997). | **Kerusakan berhenti:** pose-78 stabil 34 → 34 → 45 → 52 → 44 %, jalan datar pulih 27 → 60 %. Tetapi tidak menanjak: belum berhasil. |

### Kesimpulan sampai C9

1. Robot dan modelnya mampu: dari pose yang pas, PPO menaikkan robot ke 14–15 cm dan berdiri diam (87–89 %).
2. Yang belum dipelajari: **menambah condong sendiri lalu menunggu** sebelum mengangkat roda.
3. Motor tidak bisa mencondongkan badan ke depan secara langsung. Setelah arm mentok di stopper, reaksi motor
   mendorong badan ke belakang; condong ke depan hanya datang dari gravitasi saat torsi dikurangi.
4. Sistem reward lama memang salah (C9). Setelah diperbaiki latihan tidak lagi merusak, tetapi belum memperbaiki.

### Persamaan titik berat robot ini (hasil C7, tetap dipakai sebagai masukan policy)

```
x_G = 0,1998·sin θ − 0,0008·cos θ − 0,0574·sin(θ + φ) + 0,0564·cos(θ + φ)      [m]
τ_tahan = M·g·x_G / (2·N₂) ≈ 32,1 · x_G                                        [N·m per motor]
```

θ = kemiringan badan (IMU), φ = sudut arm (encoder). Berlaku untuk massa 19,64 kg dengan beban 2 kg di 0,85 m;
koefisien dihitung ulang otomatis oleh `shared/com_model.py` bila massa diubah.

---

## D. Putaran dengan sistem reward baru (14 cm, gesekan 3,0, tingkat pose-78)

Angka di bawah adalah success rate per 500 episode berturut-turut, supaya naik-turun sesaat tidak menipu.

| # | Masalah | Solusi | Hasil | Status |
|---|---|---|---|---|
| D1 | Robot tidak pernah mengalami "dorong lebih lemah selama setengah detik": derau coba-coba berganti 50 kali per detik dan saling menghapus. | Eksplorasi ditahan (gSDE): derau diganti tiap 0,32 s. | 50 → 55 → 61 → 62 → 60 → 64 → 64 → 66 → 62 → 64 → 62 → 56 % (0,3–3,4 juta langkah). Sebelumnya datar di ~45 %. Jatuh turun 27 → 13 %. | **Naik nyata +15 poin, lalu datar di ~62 %.** Belum berhasil. |
| D2 | Tanpa derau, policy tetap mengangkat roda dalam 0,06 s, berapa pun condongnya (refleks). | Kenaikan roda hanya dibayar bila saat roda mulai terangkat titik berat sudah ≥ 87 % jarak ke tepi; di bawah 80 % tidak dibayar. | 58 → 59 → 63 → 61 → 61 → 56 → 60 → 63 → 61 % (4,6–6,7 juta). Perilaku berubah: dari pose kurang condong robot kini menambah condong, tetapi kebablasan dan jatuh ke depan ("tidak naik" 30 → 15–21 %, jatuh 13 → 25 %). | Perilaku bergerak ke arah yang benar, **angka tetap datar ~60 %.** Belum berhasil. |
| D3 | Robot kebablasan saat menambah condong. | Penalti laju condong, dan jendela pengangkatan dari dua sisi (terlalu condong juga tidak dibayar). | 58 → 55 → 53 → 51 → 49 → 42 → 45 → 44 % (7,6–9,4 juta). "Tidak naik" hampir hilang (1–3 %), tetapi jatuh naik sampai 34 %. | **Memburuk.** Dimatikan di konfigurasi (bobot 0). |

## E. Robot datang sambil berjalan (14 cm, gesekan 3,0)

| # | Masalah | Solusi | Hasil | Status |
|---|---|---|---|---|
| E1 | Mulai dari diam memaksa robot menambah condong dengan mengurangi torsi, gerakan yang paling sulit dipelajari. | Tingkat pose diganti: robot mulai berdiri tegak 15–35 cm dari anak tangga dan datang sambil berjalan (0,3–0,5 m/s), dengan harapan badan terbawa maju saat roda tertahan. Hadiah kemajuan ditambah bagian "mendekat". 35 % episode tetap latihan ulang dari pose pas. | 0 → 8 → 13 → 6 → 7 → 2 → 4 % per 400 episode (0,4–2,4 juta langkah). 86–89 % kegagalan roda tidak naik; titik berat paling jauh hanya 14,4 cm di depan poros (perlu ~20 cm). Latihan ulang dari pose pas tetap 79 %. | **Sempat 13 %, lalu turun.** Momentum pada kecepatan ini tidak cukup untuk membawa badan ke condong yang diperlukan. Belum berhasil. |

### Keadaan terakhir

| Tingkat (14 cm) | Titik berat awal | Success rate |
|---|---|---|
| pose-86 | 86–93 % jarak ke tepi | 89 % |
| pose-82 | 82–93 % | 81 % |
| pose-78 | 78–93 % | terbaik ~62 % (D1), datar |
| mulai berdiri tegak 15–35 cm dari tangga (E1) | — | 2–13 %, tidak naik |

**Belum ada putaran yang menghasilkan kenaikan yang terus berlanjut.** Menurut aturan menilai di atas, model belum
layak diteruskan dengan latihan panjang.

### Yang sudah terjawab

1. Robot dan modelnya mampu naik 14–15 cm (gesekan 3,0) bila pose saat roda diangkat pas.
2. Sistem reward lama merusak kemampuan robot; sistem berbasis kemajuan (C9) menghentikannya.
3. Derau coba-coba yang ditahan (D1) adalah satu-satunya perubahan yang menaikkan angka secara nyata.
4. Robot bisa dibuat menambah condong sendiri (D2), tetapi belum bisa berhenti di condong yang pas.

### Masalah yang masih terbuka

Jendela condong yang berhasil sempit (sekitar 86–93 % jarak ke tepi, ±1,5 cm) karena motor bekerja di ~73 % torsi
stall. Robot harus menambah condong dengan **mengurangi** torsi, lalu berhenti tepat di jendela itu dengan
**menambah** torsi. Dua arah yang berlawanan dalam waktu ~0,3 s ini belum berhasil dipelajari PPO.

### Yang belum dicoba

- Datang dengan kecepatan lebih tinggi (E1 memakai 0,3–0,5 m/s); perlu dicek dulu dengan pengendali tulis-tangan apakah momentum bisa cukup.
- Masukan policy berupa riwayat beberapa langkah terakhir.
- Stopper arm di −90° (condong yang diperlukan turun ~5°; belum diketahui apakah jendelanya melebar).
- Rasio pulley roda 1:4 (kebutuhan torsi di 15 cm turun dari 7,4 ke 5,6 N·m; perubahan hardware).
- Gesekan diturunkan dari 3,0: belum dimulai karena tugas penuh belum lulus.

### Letak hasil (di ruang kerja, belum diserahkan)

- Policy terbaik untuk pose yang pas: `tahap3_percobaan4/checkpoints/tangga_level0_lulus.zip`
- Policy setelah C9: `tahap3_14cm_C9/final_model.zip`; akhir D1: `tahap3_14cm_D/checkpoints/step_3022848.zip`; setelah E1: `tahap3/final_model.zip`
- Konfigurasi akhir: `Tahap3/configs/` (reward kemajuan + gSDE + syarat condong saat mengangkat; D3 dimatikan)

---

## F. Rancangan baru: memanjat dari persamaan, jalan dan seimbang oleh PPO (15 cm)

Aturan "PPO murni" dicabut untuk bagian memanjat. Kode: `shared/climb_controller.py` (aturan),
`Tahap4/envs/hibrida_env.py` (lingkungan), `Tahap4/uji_hibrida.py` (uji tugas penuh), `Tahap4/configs/`.

```
x_G(θ, φ)  dari shared/com_model.py          τ_tahan = M·g·x_G / (2·N₂)          d = √(2rh − h²),  h = masukan operator
jalan      PPO Tahap 1 berjalan ke tangga
condong    roda tertahan dikenali dari sudut arm -> torsi sedikit di bawah τ_tahan, badan condong pelan-pelan
dorong     x_G ≥ ~0,88 d -> torsi maksimum sampai roda di atas
seimbang   kendali kembali ke PPO, berhenti dan diam di atas
```

Semua angka F adalah **tugas penuh**: mulai berdiri 0,3–0,9 m dari posisi ban menyentuh tepi, jalan (perintah
0,3–0,5 m/s), naik satu anak tangga 15 cm, berhenti, diam seimbang 1 s, tidak jatuh sampai 12 s. Pengacakan sama
seperti training (massa ±5 %, gain motor ±8 %, jeda aktuasi 0–8 ms, redaman sendi, derau sensor). Pengendali hanya
memakai IMU, encoder dan tinggi anak tangga; posisi dan tinggi roda tidak dipakai.

| # | Masalah | Solusi | Hasil | Status |
|---|---|---|---|---|
| F1 | Versi tepat seperti rancangan. | Tertahan = arm < stopper + 25°; condong τ = 0,9·τ_tahan; dorong pada x_G ≥ 0,88 d. | Gesekan 2,4: **0 / 20 berhasil, semua jatuh ke belakang saat condong.** Saat arm membentur stopper badan terpental ke belakang (−16 … −25 °/s) dengan x_G baru 0,17–0,24 d; kelebihan gravitasi dengan 0,9·τ_tahan hanya ~0,8 N·m, tidak cukup menghentikan pentalan. | Gagal |
| F2 | Pentalan ke belakang. | Laju condong diatur: τ = τ_tahan + 4·(laju − 20 °/s), minimal 0,3 N·m. | Arm terlepas dari stopper dan robot terlipat. Cek statis (pose di tepi, torsi tetap 0,1 s): **arm hanya tetap bersandar bila τ ≥ ~1 N·m**; pada condong kecil jendela torsi yang menahan arm sekaligus mencondongkan badan hanya ~1,0–1,5 N·m. | Gagal |
| F3 | Pentalan terjadi karena arm berayun bebas ke stopper di bawah kendali PPO. | Aturan mengambil alih **lebih awal**: arm < −36° (stopper + 90°; saat jalan arm tidak pernah < 0°), selagi arm masih berayun. Laju condong diatur ke 16–20 °/s, τ ≥ 1 N·m. | Badan sudah condong selama arm berayun dan tiba di stopper pada ~26° lalu terus condong ~20 °/s. Gesekan 2,4: **roda naik 40 / 40**, berhasil 52 %. Sisanya jatuh setelah di atas: torsi maksimum diteruskan sampai x_G < 0,1 d sehingga robot melaju 1,5–2 m/s dan motor kehabisan torsi (kurva torsi-kecepatan). | Naik terbukti, tugas penuh belum |
| F4 | Kapan kendali dikembalikan ke PPO. | Serah pada x_G ≤ 0,1 … 0,8 d; juga syarat x_G sudah turun dari puncaknya (roda sedang naik). | Semua 45–55 % (n = 40 tiap nilai; peta 300 episode juga ~50 % di seluruh rentang). Peta keadaan **saat roda tiba di atas** (2 200 episode): berhasil ~100 % hanya bila x_G 0,5–0,7 d dan badan berputar balik 65–76 °/s; berputar balik terlalu cepat (< −86 °/s) 16 %; masih condong (> −52 °/s, x_G > 0,7 d) 0 %. | Bukan titik serahnya |
| F5 | Keadaan tiba ditentukan pemicu. | Peta x_G pemicu (0,66–0,95 d) × laju condong (n = 600); pemicu x_G diperkirakan 0,48 s ke depan; pemicu dikoreksi laju; pengaturan laju balik selama dorong. | Berhasil membentuk diagonal (pemicu rendah butuh condong cepat); sel terbaik 60–83 % tetapi sampelnya kecil. Pemicu perkiraan menyala saat benturan arm-stopper (laju 90 °/s) -> ditambah syarat arm bersandar ≥ 0,2 s, tetap 13–21 %. Koreksi laju menurunkan roda naik. Pengaturan laju balik: 50–65 %. | Tidak dipakai |
| F6 | Mengapa keadaan tiba menyebar. | Gagal dikelompokkan terhadap pengacakan (200 episode). | Dua kelompok: **terlalu cepat berputar balik** (gain motor rata-rata 1,03, condong saat pemicu 12,7 °/s) dan **masih condong** (gain 0,97, massa +2,6 %, 20 °/s). Berhasil per kuartil gain motor: 59 / 63 / 31 / 20 %. Dengan gain tetap pun ≤ ~50 %. | Penyebab ditemukan |
| F7 | Konfigurasi bawaan (F3 + serah 0,5 d), 200 episode tiap gesekan. | — | Gesekan 2,4: roda naik 97 %, **berhasil 42 %**. 2,2: 95,5 %, 39 %. **2,0: roda naik 2 %** (85 % selip di dinding). Untuk 15 cm gesekan minimal statis = d / (r − h) = 2,23 (`cek_pose_memanjat.py`), jadi 2,0 di bawah batas statis. | Mulai dari 2,4 |
| F8 | PPO Tahap 1 tidak pernah dilatih mulai dari arm bersandar di stopper (Tahap 1 `p_arm_up` = 0). Model Tahap 2 pernah (`p_arm_up` 0,3 di jalur datar). | Jalan ke tangga tetap PPO Tahap 1; **seimbang setelah naik memakai model Tahap 2 dengan saklar mode = 0** (perilaku jalan datar). `climb.base_policy_after`. | Gesekan 2,4: **80,5 %** (roda naik 96,5 %); 2,2: **80 %** (n = 200, seed sama dengan F7). Tahap 2 untuk jalan juga: 63 %, roda naik hanya 75 % (n = 60). | **Naik nyata 42 -> 80 %** (menyimpang dari "model Tahap 1", lihat catatan di bawah) |
| F9 | Gesekan 2,0. | Peta pemicu 0,62–0,90 d × laju condong 10–40 °/s (400 episode). | Roda naik hanya bila condong cepat 25–32 °/s (81–93 %), tetapi tiba dengan x_G ≈ 1 d tanpa berputar balik -> berhasil 0–20 %. Di 2,0 roda naik hanya dengan momentum, bukan dengan torsi. | Terbuka |
| F10 | Kelompok "masih condong" (F6) tetap gagal: robot berat / motor lemah tiba di atas masih condong ke depan. | Laju condong saat pemicu adalah perkiraan beban yang baik (korelasi 0,90 dengan massa/gain motor; pengatur laju sengaja lunak). Syarat picu menjadi **x_G/d + 0,006·(laju condong − 16 °/s) ≥ 0,87**: robot yang condong lebih cepat (lebih berat / motor lebih lemah) dipicu lebih awal. Peta gain × ambang 400 episode, lalu diuji pada seed lain. | Gesekan 2,4: **94 %** (roda naik 97,5 %, jatuh 4 %); 2,2: **94 %** (n = 200 tiap gesekan). Dengan ambang 0,85: 86,5 % / 79,5 %. Seed baru: 2,1: **54,5 %** (28 % selip); 2,0: 0,5 % (93,5 % selip). | **Naik nyata 80 -> 94 %** |

**Catatan F8.** Rancangan meminta "PPO (model Tahap 1)" untuk jalan dan seimbang. Model Tahap 2 adalah kelanjutan
Tahap 1 (bobotnya ditransfer) yang juga dilatih jalan datar mulai dari pose sesudah memanjat; dengan saklar mode = 0
ia berperilaku sebagai pengendali jalan/seimbang biasa. Mengembalikan ke Tahap 1 cukup dengan
`base_policy_after: null` di `Tahap4/configs/env_config.yaml` (hasilnya 42 %, F7).

## G. Koreksi PPO di atas torsi persamaan (Tahap 4)

`Tahap4/train_tahap4.py`: policy baru (26 masukan: 19 biasa + fase + tinggi anak tangga + x_G/d + torsi dasar) yang
keluarannya **ditambahkan** ke torsi aturan selama fase condong dan dorong, paling besar ±2 N·m per motor (20 %
stall). Lapisan aksi dinolkan di awal, jadi perilaku awal = memanjat murni. Langkah jalan dan seimbang (koreksi tidak
berpengaruh) dijalankan di dalam `env.step` sehingga PPO hanya melihat ~100–160 langkah per episode. Hadiah: hasil
akhir saja (berhasil +100, jatuh −30) ditambah biaya koreksi. Mulai G3, tiap 60 ribu langkah policy **deterministik**
diuji pada 100 episode dengan seed tetap (`eval_log.csv`), karena success rate training ikut terganggu derau eksplorasi.

| # | Masalah | Solusi | Hasil | Status |
|---|---|---|---|---|
| G1 | Koreksi di atas F7 (seimbang setelah naik = Tahap 1). | Hadiah: naik +20, berhasil +100, jatuh −30, biaya 0,5·a²; derau awal log_std −1. | Per 500 episode: 40 → 43 → 42 → 46 → 39 % (0,35 juta langkah). | Datar. Dihentikan |
| G2 | Sama, di atas F8 (80 %). | — | Per 300 episode: 80 → 75 → 70 → 69 % (0,15 juta). Policy deterministik akhir 83 % (memanjat murni 80,5 %, seed sama). | **Memburuk** saat training: derau eksplorasi ±0,7 N·m tiap 0,02 s di fase condong sering melepas arm dari stopper (batas ~1 N·m, F2) |
| G3 | Derau terlalu besar. | log_std −2 (±0,27 N·m); uji deterministik berkala. | Uji deterministik: 80 → 80 → 78 → 58 → 66 → 73 %. Training per 400 episode: 78 → 78 → 64 → 67 → 77 %. | Memburuk lalu naik-turun. Dugaan: biaya koreksi per langkah membuat policy mempersingkat fase condong (condong lebih cepat), dan hadiah "naik" +20 membayar naik-lalu-jatuh. Dihentikan |
| G4 | Ulang di atas F10 (94 %). | Hadiah "naik" dihapus, biaya koreksi 0,05·a² (dari 0,5); log_std −2; kurikulum 2,4 → 2,2 → 2,1 → 2,0, naik bila 200 episode ≥ 86 %. | 2,4 dan 2,2 lulus langsung (uji 97 %). **Gesekan 2,1**, training per 400 episode: 61 → 66 → 73 → 74 → 78 → 75 → 76 → 82 % (lulus 86 % pada 0,45 juta langkah); roda naik 79 → 98 %. Uji deterministik: 70 → 68 → 81 → 82 → 75 → 81 % (murni pada seed yang sama: 59 %). **Gesekan 2,0**, training per 400 episode: 24 → 22 → 25 → 26 → 34 → 30 → 31 → 30 → 32 → 34 %; uji: 29 → 18 → 27 → 28 → 33 → 31 → 32 → 42 % (murni: 0,5 %). | **2,1: naik nyata dan lulus.** 2,0: naik dari 0 ke ~30 %, lalu pelan |

Uji akhir G4 pada seed baru (200 episode, `uji_hibrida.py --seed 30000`):

| Gesekan | Murni (F10) | Model lulus 2,1 | Model akhir (0,91 juta langkah, di 2,0) |
|---|---|---|---|
| 2,2 | 94 % | 88,5 % | — |
| 2,1 | 54,5 % (roda naik 66,5 %) | **85,5 %** (roda naik 98 %) | — |
| 2,0 | 0,5 % (roda naik 2 %) | — | **38,5 %** (roda naik 62 %, selip 30,5 %, jatuh setelah naik 23,5 %) |

### Kesimpulan sampai G4

1. Rancangan baru berhasil di gesekan 2,4–2,2: memanjat murni dari persamaan + PPO jalan/seimbang 94 % tugas penuh,
   tanpa training. Dua perubahan dari rancangan awal yang menentukan: aturan mengambil alih **saat arm mulai berayun**
   (bukan saat sudah di stopper, F3) dan pemicu torsi maksimum **dikoreksi laju condong** (F10). Ambang tetap ~0,87 d,
   sesuai 86–90 % pada rancangan.
2. Seimbang setelah naik memakai model Tahap 2 (mode 0), bukan Tahap 1 (F8): Tahap 1 tidak pernah dilatih dari pose
   arm di stopper.
3. Koreksi PPO berguna tepat di tempat persamaan tidak cukup, yaitu batas gesekan: di 2,1 roda naik 66 → 98 % dan
   berhasil 55 → 86 %. Di 2,2 model 2,1 sedikit lebih buruk dari murni (88,5 vs 94 %), jadi model koreksi sebaiknya
   dipakai sesuai gesekannya.
4. Gesekan 2,0 berada di bawah batas statis 15 cm (2,23). Roda hanya naik dengan momentum; koreksi menaikkan
   keberhasilan 0 → ~30–40 % tetapi kenaikannya melambat. Menurut aturan menilai, 2,0 **belum berhasil**.

### Yang belum dicoba (lanjutan)

- Gesekan 2,0: latihan lebih lama; koreksi lebih besar dari ±2 N·m; koreksi juga di fase seimbang awal (23 % jatuh
  setelah naik); level antara 2,05.
- Hardware (dari bagian E): stopper arm −90°, pulley roda 1:4 — keduanya menurunkan kebutuhan gesekan.
- Tinggi lain selain 15 cm; validasi di Drake/Meshcat (`eval.py` belum mengenal pengendali hibrida).

### Letak hasil

- Kode: `shared/climb_controller.py`, `Tahap4/` (envs, configs, `uji_hibrida.py`, `train_tahap4.py`).
- Model koreksi: `output_training/tahap4/model_lulus_gesek2.1.zip` (pakai di 2,1), `model_akhir_gesek2.0.zip` (2,0);
  log `episodes.csv`, `eval_log.csv`. Putaran G1–G3 tidak disertakan (lebih buruk).

## H. Paket Mission 1 / Mission 2: beberapa anak tangga, tinggi lain, dan Drake

Kode tangga dipindah ke `Mission2/memanjat/` (aturan, kendali hibrida yang sama untuk MuJoCo dan Drake, simulasi
tangga). Angka MuJoCo: 100 episode per sel, pengacakan seperti training, seed 30000–30099, lebar injakan 50–60 cm.

| # | Masalah | Solusi | Hasil | Status |
|---|---|---|---|---|
| H1 | Aturan hanya untuk satu anak tangga: setelah dorong, fase tetap `seimbang`. | Setelah arm kembali > 0° selama 0,3 s, fase kembali ke `jalan` (siap anak tangga berikutnya). | Gesekan 2,2, 15 cm: 1 / 2 / 3 anak tangga = 94 / 68 / 49 %. Kegagalan: anak tangga kedua didatangi pelan oleh PPO seimbang; arm berhenti di tengah ayunan (−90°) atau tiba di stopper dengan badan tegak lalu jatuh ke belakang (pola F1). | Naik, tetapi turun cepat per anak tangga |
| H2 | Arm berhenti di tengah ayunan. | Bila arm tidak bergerak ke stopper > 0,3 s di fase condong: torsi minimal 5 N·m. | 94 / 66 / 48 %. | Tidak berpengaruh (tetap dipakai, tidak merugikan) |
| H3 | Anak tangga berikutnya didatangi oleh PPO seimbang (Mission 2). | PPO seimbang hanya selama fase `seimbang`; setelah arm normal lagi, PPO **jalan** (Mission 1) yang mendatangi anak tangga berikutnya, seperti anak tangga pertama. Batas waktu +8 s per anak tangga. | 15 cm: **94 / 84 / 79 %**. | **Naik nyata** |
| H4 | Tinggi lain (2,2). | Uji 9, 12, 13 cm × 1–3 anak tangga. | 1 anak tangga: 9 cm 87 %, 12 cm 91 %, 13 cm 93 %. 2: 82 / 64 / 70 %. 3: 73 / 59 / 60 %. | 1 anak tangga berhasil di semua tinggi |
| H5 | Batas gesekan per tinggi. | 9 cm: 1,2 / 1,6 / 2,0; 12 cm: 1,2 / 1,6 / 2,0; 13 cm: 1,6 / 2,0. | 9 cm: 83 / 81 / 89 %. 12 cm: **0** / 87 / 90 %. 13 cm: **1** / 94 %. Pola: berhasil bila gesekan ≥ kira-kira d / (r − h) (9 cm 1,17; 12 cm 1,61; 13 cm 1,79; 15 cm 2,23). | Batas tercatat di `tangga.yaml -> teruji` |
| H6 | Lebar injakan (15 cm, 2 anak tangga). | 40 cm dan 80 cm. | 76 % dan 93 % (50–60 cm: 84 %). | — |
| H7 | Koreksi PPO dengan kendali baru. | Model G4 tanpa dilatih ulang. | 15 cm, gesekan 2,1: 1 anak tangga 89 %, 2 anak tangga 79 %; gesekan 2,0: 28 %. | Sama dengan G4 |
| H8 | **Drake** (simulator evaluasi Meshcat): pengendali belum pernah diuji di sana. | Evaluasi batch Drake (tanpa pengacakan, 5–10 episode). | Gesekan 2,2: 9 cm 10/10 (2 anak tangga 10/10, 3: 5/5); 12 cm 10/10 (2: 4/10, 3: 1/10); 13 cm 0/5; **15 cm 0/10**. 13 cm naik pada gesekan 3,0 (5/5); **15 cm tidak naik bahkan pada gesekan 4,0 dan 6,0**: roda tidak terangkat sama sekali saat dorong. 9 cm pada 1,6: 10/10; 12 cm pada 1,6: 0/10. | **Terbuka**: Drake dan MuJoCo berbeda di ≥ 13 cm |

Dugaan H8 (belum diperiksa): di Drake ban dimodelkan sebagai bola dengan kontak titik lunak, di MuJoCo silinder.
Karena 15 cm tetap gagal pada gesekan 6, penyebabnya bukan gesekan saja.
