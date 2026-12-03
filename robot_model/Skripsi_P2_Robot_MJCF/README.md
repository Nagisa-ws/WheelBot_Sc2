# Model MuJoCo (MJCF): robot inverted pendulum pemanjat tangga dengan planetary wheel

Dibuat dari `Skripsi_P2_Robot.step`. Konsep mekanismenya mengikuti kedua jurnal: satu motor per sisi
memutar roda lewat belt (R = 3) dan, lewat torsi reaksi statornya, sekaligus memutar arm
(Wardana dkk., 2019 dan Peng dkk.).

## Isi folder
| File | Isi |
|---|---|
| `robot.xml` | Model MJCF utama |
| `meshes/*.stl` | Mesh per link (meter, dalam frame link masing-masing) |
| `demo.py` | Membuka model di viewer MuJoCo dengan kontroler keseimbangan sederhana |
| `geometry_mm.json` | Titik sumbu (mm, koordinat STEP) dan perhitungan limiter |
| `preview.png` | Gambar model |

Cara menjalankan: `pip install mujoco`, lalu `python demo.py` dari dalam folder ini.
Bisa juga: `python -m mujoco.viewer --mjcf=robot.xml`.

## Link, joint, dan warna (kanan `_R` dan kiri `_L` sama)
| Body MJCF | Dari komponen STEP | Joint terhadap induk | Warna |
|---|---|---|---|
| `base` | Body + Base Body | free joint | abu gelap / abu terang |
| `arm_*` | Base Motor | hinge di sumbu A (pasif), dengan **limit dari batang limiterdown** | biru |
| `stator_*` | MotorStator (Large pulley 100T + motor) | hinge di sumbu M (pasif) | oranye |
| `rotor_*` | MotorRotor (Wheel Small Pulley 30T) | hinge `motor_*` terhadap **stator** (diaktuasi) | merah |
| `wheel_*` | Wheel (roda + Wheel Large Pulley 90T) | hinge di sumbu W | hijau |
| `encoder_*` | smallpuly (GT2 30T) | hinge di sumbu E | ungu |
| `limiterup_*` | limiterup | hinge di pin badan | kuning |
| `limiterdown_*` | limiterdown (batang + pin arm) | slide menembus limiterup, lalu disambung ke arm (`connect`) | emas |

## Belt (di `<equality>` dan `<tendon>`)
| Belt | Persamaan |
|---|---|
| 25T (di base, sumbu A) – 100T (stator, sumbu M), dibawa arm | `q_stator = −0,25 · q_arm` |
| 30T (rotor) – 90T (roda), dibawa arm | `3·q_wheel − q_stator − q_motor = 0` (fixed tendon) |
| GT2 100T (arm) – 30T (encoder) | `q_encoder = (10/3) · q_arm` |

Semua sudut diukur dari pose di file STEP (qpos = 0).
Dengan joint tersusun seperti ini, torsi motor `τm` terbagi menjadi: roda `3τm`, arm `−2,75τm`, body `−0,25τm`.
Bandingkan dengan persamaan (1) di jurnal Wardana, yang memakai rasio k = 1.

## Limit ayunan arm (batang limiterdown)
- Batang limiterdown dipasang dengan engsel di pin arm (100 mm dari sumbu A) dan meluncur menembus
  pin limiterup di badan (150 mm dari sumbu A).
- Panjang batang dari pin arm ke ujungnya 205,1 mm. Arm berhenti ketika ujung batang mencapai pin
  limiterup (r = 10 mm), yaitu saat jarak antar-pin mencapai **195,1 mm**.
- Itu sama dengan ±100,7° dari posisi pin arm segaris di antara sumbu A dan pin badan. Relatif terhadap pose STEP:
  - kanan: **−125,8° sampai +75,5°**
  - kiri: **−128,8° sampai +72,6°**
- Limit ini dipasang dua kali dan nilainya sama: sebagai `range` pada joint `limiter_slide_*` (batang
  benar-benar habis) dan sebagai `range` pada joint `arm_*`.

## Sensor dan aktuator
- `motor_R`, `motor_L`: torsi antara rotor dan stator, ±10 N·m (M1502E_111: rated 2 N·m, stall ≥ 10 N·m).
- IMU di body: `body_quat`, `body_gyro`, `body_acc`.
- Per sisi: `arm_angle`, `wheel_angle`, `motor_angle`, `arm_encoder`, beserta kecepatan dan torsinya.

## Asumsi yang perlu Anda ganti
1. **Massa link** diambil dari properti CAD (Fusion, densitas 1,0 g/cm³; batang limiter aluminium 2,7 g/cm³),
   kecuali rotor motor yang disesuaikan supaya motor = 1,86 kg seperti datasheet:
   - body 3,617 kg dan base 2,018 kg
   - arm 1,032 kg, stator 1,112 kg, rotor 0,748 kg (CAD: 0,190 kg), roda 3,521 kg
   - batang limiter 0,085 kg, pin limiter 0,018 kg, pulley encoder 0,008 kg
   - total 18,68 kg (CAD: 17,567 kg; selisih 1,12 kg = dua motor yang di CAD dihitung 1,30 kg)
   Dengan massa CAD murni, model ini menghasilkan massa 17 566,90 g, pusat massa (-145,80; 101,15; 107,42) mm dan
   inersia di pusat massa 2,595e9 / 1,875e9 / 1,139e9 g·mm² — sama dengan properti CAD sampai 0,1 %.
   Inersia tiap link dihitung dari bentuk mesh. Inersia putar rotor = 3,14e-3 kg·m² (datasheet: 3140 kg·mm²).
2. **Tabrakan:** hanya ban (silinder r = 254 mm, yaitu jari-jari LUAR ban 20 × 1,5 inci; 197 mm adalah jari-jari velg) yang bertumbukan dengan lantai dan anak tangga.
   Bagian lain hanya tampilan, jadi tabrakan arm atau badan dengan tangga belum dihitung.
3. **Pose limiterup/limiterdown:** di file STEP kedua part ini bebas, sehingga batangnya tidak tepat
   menembus pin badan (meleset 16,6 mm). Keduanya saya putar di sekitar pinnya masing-masing supaya batang lurus menembus pin.
4. **Anak tangga** setinggi 120 mm (seperti di jurnal Wardana) diletakkan di x = 0,85 m. Pindahkan sesuai kebutuhan.
5. **`demo.py`** hanya PD sederhana untuk mengecek model; robot tetap tegak tetapi pelan-pelan bergeser.
   Untuk menanjak, pakai kontroler sesuai jurnal (state feedback/LQR dan mode climbing).

## Pemeriksaan yang sudah dilakukan
- Model ter-compile di MuJoCo 4.0.1 (16 body, 8 equality). Semua constraint terpenuhi di pose awal.
- Badan ditahan di udara, motor diberi ±3 N·m:
  - ketiga rasio belt terpenuhi, dengan galat < 0,03°;
  - loop limiter tertutup (celah < 0,01 mm);
  - arm berhenti tepat di limit di atas, dan batang tepat habis.
- Robot bebas di lantai dengan `demo.py`: tetap tegak selama 10 detik.
