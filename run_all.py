"""Menjalankan SEMUA training berurutan: Mission 1 -> Mission 2 (ppo) -> Mission 2 (koreksi).

    python run_all.py                                  # anggaran penuh tiap bagian (lihat configs)
    python run_all.py --menit 30 90 60                 # batas waktu tiap bagian (menit)
    python run_all.py --langkah 2000000 6000000 1000000
    python run_all.py --out ../output_coba             # keluaran ke folder lain (model bawaan tidak tertimpa)

Tiap bagian memakai hasil bagian sebelumnya dari folder keluaran yang sama. PERHATIAN: tanpa --out, model di
output_training/ (termasuk model yang disertakan) ditimpa."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def jalankan(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable] + cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"gagal: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "output_training"))
    ap.add_argument("--menit", type=float, nargs=3, default=None, metavar=("M1", "M2_PPO", "M2_KOREKSI"))
    ap.add_argument("--langkah", type=int, nargs=3, default=None, metavar=("M1", "M2_PPO", "M2_KOREKSI"))
    ap.add_argument("--n-envs", type=int, default=None, help="simulasi paralel tiap bagian")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    extra = lambda i: ((["--timesteps", str(a.langkah[i])] if a.langkah else [])
                       + (["--max-minutes", str(a.menit[i])] if a.menit else [])
                       + (["--n-envs", str(a.n_envs)] if a.n_envs else []))
    jalankan(["Mission1/train_mission1.py", "--out", str(out / "mission1")] + extra(0))
    jalankan(["Mission2/train_mission2.py", "--bagian", "ppo", "--out", str(out / "mission2"),
              "--init-from", str(out / "mission1" / "best_model.zip")] + extra(1))
    jalankan(["Mission2/train_mission2.py", "--bagian", "koreksi", "--out", str(out / "mission2"),
              "--jalan", str(out / "mission1" / "best_model.zip")] + extra(2))
    print(f"\nSelesai. Model: {out}/mission1/best_model.zip, {out}/mission2/ppo/best_model.zip, "
          f"{out}/mission2/koreksi/koreksi_gesek*.zip")


if __name__ == "__main__":
    main()
