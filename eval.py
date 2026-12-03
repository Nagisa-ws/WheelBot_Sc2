"""Evaluasi di Meshcat (simulator Drake): pilih jenis evaluasinya.

    python eval.py                  # menu pilihan
    python eval.py tangga           # langsung; argumen berikutnya diteruskan apa adanya
    python eval.py tangga --batch --episodes 10 --rise 12 --n-steps 2
    python eval.py tanjakan --slopes 10 15
    python eval.py dorongan --batch
    python eval.py tangga --mujoco  # di MuJoCo viewer (simulator training), bukan Meshcat; macOS: mjpython eval.py ...

Jenis evaluasi dan model yang dipakai:
    dorongan   Mission 1  robot berdiri seimbang, Anda mendorongnya (panah, gaya - / = atau slider)
    jalan      Mission 1  Anda mengendalikan robot dengan keyboard di lantai datar
    tanjakan   Mission 2  pilih sudut tanjakan, lalu kendalikan robot dengan keyboard (PPO Mission 2, saklar mode nyala)
    tangga     Mission 2  isi jumlah, tinggi, injakan anak tangga; auto atau manual
                          (PPO jalan -> aturan memanjat dari persamaan + koreksi PPO -> PPO seimbang)
Buka alamat Meshcat yang dicetak di terminal (biasanya http://localhost:7000).
Dengan --mujoco evaluasi berjalan di jendela MuJoCo viewer (evaluasi/eval_mujoco.py): di sana tangga 13-15 cm naik
seperti pada hasil training; di Meshcat/Drake belum (README).
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVS = {"dorongan": ("eval_dorongan.py", ["--mission", "1"]),
        "jalan": ("eval_jalan.py", ["--mission", "1", "--slopes"]),
        "tanjakan": ("eval_jalan.py", ["--mission", "2"]),
        "tangga": ("eval_tangga.py", [])}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] in ("-h", "--help"):
        print(__doc__); sys.exit(0)
    if "--mujoco" in args:                                       # MuJoCo viewer: satu skrip untuk keempat jenis
        args.remove("--mujoco")
        sys.argv = [str(ROOT / "evaluasi" / "eval_mujoco.py")] + args
        runpy.run_path(sys.argv[0], run_name="__main__")
        sys.exit(0)
    if args and args[0] in ENVS:
        name, rest = args[0], args[1:]
    else:
        names = list(ENVS)
        print("Pilih jenis evaluasi:")
        for i, n in enumerate(names, 1):
            print(f"  {i}. {n}")
        ans = input("Nomor atau nama [4 = tangga]: ").strip().lower() or "4"
        name, rest = (names[int(ans) - 1] if ans.isdigit() and 1 <= int(ans) <= len(names) else ans), args
        if name not in ENVS:
            sys.exit(f"jenis evaluasi '{name}' tidak dikenal")
    script, extra = ENVS[name]
    if "--mission" in rest or "--model" in rest:              # pilihan model dari pengguna menang
        extra = [e for i, e in enumerate(extra) if e != "--mission" and (i == 0 or extra[i - 1] != "--mission")]
    if "--slopes" in rest:
        extra = [e for e in extra if e != "--slopes"]
    sys.argv = [str(ROOT / "evaluasi" / script)] + extra + rest
    runpy.run_path(sys.argv[0], run_name="__main__")
