"""Mission 1: belajar SEIMBANG DAN JALAN (berdiri, maju, mundur, belok, tahan dorongan). PPO dari nol.

    python Mission1/train_mission1.py                       # anggaran penuh (Mission1/configs/ppo_config.yaml)
    python Mission1/train_mission1.py --timesteps 2000000 --max-minutes 120
    python Mission1/train_mission1.py --resume

Keluaran: output_training/mission1/ (best_model.zip dipakai Mission 2 dan evaluasi `dorongan` / `jalan`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Mission1.envs.seimbang_jalan_env import Mission1Env  # noqa: E402
from shared.trainer import run_training  # noqa: E402

if __name__ == "__main__":
    run_training("mission1", Mission1Env, Path(__file__).resolve().parent)
