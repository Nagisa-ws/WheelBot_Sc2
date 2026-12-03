"""Alat evaluasi bersama: memuat policy PPO, menjalankan episode terekam, mengukur waktu pemulihan, gaya grafik."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from .robot_spec import ROOT  # noqa: E402

OUT_ROOT = ROOT / "output_training"

# warna (dipakai konsisten di semua grafik)
C_SIM = "#1f6fb4"      # torsi / besaran dari simulasi
C_EQ = "#d1495b"       # pembanding
C_AUX = "#3a8f5c"
C_GREY = "#7a7f87"


def style():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False})


STAGES = ("mission2/ppo", "mission1")   # urutan pencarian model bawaan


def find_model(model: str | None = None, stages=STAGES) -> Path:
    if model:
        p = Path(model)
        return p if p.exists() else OUT_ROOT / model
    for st in stages:
        for name in ("best_model.zip", "final_model.zip"):
            p = OUT_ROOT / st / name
            if p.exists():
                return p
    raise FileNotFoundError(f"model belum ada di {OUT_ROOT} ({', '.join(stages)}) - jalankan training dulu")


def add_common_args(ap):
    ap.add_argument("--model", default=None,
                    help="model .zip (bawaan menurut lingkungan: mission1 untuk dorongan/jalan, mission2/ppo untuk tanjakan)")
    ap.add_argument("--mission", type=int, choices=[1, 2], default=None,
                    help="pakai model PPO hasil mission ini")
    ap.add_argument("--port", type=int, default=None, help="port Meshcat (bawaan 7000)")
    ap.add_argument("--mu", type=float, default=None, help="koefisien gesek ban (bawaan: nilai training)")
    ap.add_argument("--payload-height", type=float, default=None,
                    help="tinggi massa tambahan di atas pivot arm (m) (bawaan: nilai training)")


def setup(args, stages=STAGES):
    """(path model, policy, cfg, pembuat dunia Drake) -- model massa/motor/gesekan sama dengan training."""
    from validation.drake_sim import world_from_cfg
    from .config import load_env_config
    if getattr(args, "mission", None):
        st = "mission1" if args.mission == 1 else "mission2/ppo"
        stages = (st,) + tuple(s for s in stages if s != st)
    model = find_model(args.model, stages)
    cfg = load_env_config(ROOT / "Mission2" / "configs" / "env_config.yaml")
    used = model.parent / "config_used.json"
    if not used.exists():
        used = model.parent.parent / "config_used.json"
    ph = args.payload_height
    if ph is None and used.exists():                       # massa tambahan pada posisi yang dipakai saat training
        import json
        ph = json.load(open(used))["env"].get("model", {}).get("payload", {}).get("height")
    make = lambda terrain=None, mc=None: world_from_cfg(cfg, terrain, mc, mu=args.mu, payload_height=ph)
    mu = args.mu if args.mu is not None else float(np.mean(cfg["domain_randomization"]["tyre_friction"]))
    print(f"Model: {model}\nGesekan ban {mu:.2f} | massa tambahan {cfg['model']['payload']['mass']:.1f} kg pada "
          f"{ph if ph is not None else cfg['model']['payload']['height']:.2f} m di atas pivot arm")
    return model, Policy(model), cfg, make


def passed_levels(track: str, stage: str = "mission2/ppo") -> tuple[list, str]:
    """(level yang lulus pada jalur itu, nama level terakhir) dari curriculum_state.json hasil training."""
    import json
    f = OUT_ROOT / stage / "curriculum_state.json"
    if not f.exists():
        return [], "belum ada hasil training"
    tr = json.load(open(f)).get("tracks", {}).get(track, {})
    return tr.get("passed_levels", []), tr.get("level_name", "?")


class Policy:
    """Pembungkus tipis policy PPO (deterministik): obs 18-dim -> aksi 2-dim di [-1, 1].
    Model lama tanpa saklar mode (17 masukan) tetap bisa dipakai: masukan ke-18 diabaikan."""

    def __init__(self, path):
        torch.set_num_threads(1)
        self.path = Path(path)
        self.model = PPO.load(self.path, device="cpu")
        self.n_in = int(self.model.observation_space.shape[0])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a, _ = self.model.predict(np.asarray(obs)[:self.n_in], deterministic=True)
        return np.clip(a, -1.0, 1.0)


def run_episode(env, policy, options: dict | None = None, seed: int | None = None, record: bool = True,
                on_step=None):
    """Menjalankan satu episode. Mengembalikan (info episode, DataFrame jejak per langkah kontrol)."""
    env.record = record
    obs, _ = env.reset(seed=seed, options=options or {})
    while True:
        obs, r, term, trunc, info = env.step(policy(obs))
        if on_step is not None:
            on_step(env)
        if term or trunc:
            break
    return info["ep"], pd.DataFrame(env.trace)


def first_sustained(t: np.ndarray, ok: np.ndarray, hold_s: float, t_from: float = 0.0):
    """Waktu pertama (>= t_from) ketika `ok` bernilai benar terus-menerus selama hold_s. None bila tidak pernah."""
    start = None
    for ti, good in zip(t, ok):
        if ti < t_from:
            continue
        if good:
            if start is None:
                start = ti
            if ti - start >= hold_s:
                return float(start)
        else:
            start = None
    return None


def balanced_mask(df: pd.DataFrame, tilt_deg: float = 5.0, rate: float = 0.5, speed: float = 0.25) -> np.ndarray:
    return ((df["tilt"].to_numpy() < np.radians(tilt_deg)) & (np.abs(df["pitch_rate"].to_numpy()) < rate)
            & (np.abs(df["v"].to_numpy() - df["v_ref"].to_numpy()) < speed))


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  grafik -> {path}")
