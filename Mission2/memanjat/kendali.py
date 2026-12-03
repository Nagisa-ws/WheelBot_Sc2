"""KENDALI HIBRIDA tangga: satu objek yang menerima 19 masukan sensor dan mengeluarkan aksi kedua motor.

    fase jalan     -> PPO jalan      (Mission 1, beku)
    fase condong   -> aturan (pengendali.py) + koreksi PPO (opsional)
    fase dorong    -> aturan + koreksi PPO (opsional)
    fase seimbang  -> PPO seimbang   (Mission 2 bagian PPO, saklar mode = 0, beku)

Dipakai sama persis oleh simulasi MuJoCo (lingkungan.py, uji_tangga.py, training koreksi) dan oleh evaluasi Meshcat
(Drake, evaluasi/eval_tangga.py): keduanya cukup memanggil `aksi = kendali(obs)`."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from shared import obs as O
from shared.robot_spec import ROOT

from .pengendali import FASE, PengendaliMemanjat, jarak_tepi

OBS_KOREKSI = O.OBS_DIM + len(FASE) + 3          # 26 masukan policy koreksi


def path_model(p) -> Path:
    """Path model: absolut, relatif folder kerja, atau relatif folder induk script_murni."""
    p = Path(p)
    return p if p.is_absolute() or p.exists() else ROOT / p


class PolicyBeku:
    """Policy PPO deterministik (tidak dilatih lagi). Masukan dipotong sesuai jumlah masukan model."""
    _cache: dict = {}

    def __init__(self, path):
        from stable_baselines3 import PPO
        path = path_model(path)
        if not path.exists():
            raise FileNotFoundError(f"model {path} tidak ada (jalankan training, atau ekstrak output_training.zip "
                                    f"di samping folder script_murni)")
        if str(path) not in self._cache:
            torch.set_num_threads(1)
            self._cache[str(path)] = PPO.load(path, device="cpu")
        self.path = path
        self.m = self._cache[str(path)]
        self.n_in = int(self.m.observation_space.shape[0])

    def __call__(self, obs):
        with torch.no_grad():
            t = torch.as_tensor(np.asarray(obs, np.float32)[None, :self.n_in])
            return np.clip(self.m.policy._predict(t, deterministic=True).numpy()[0], -1.0, 1.0)


def model_koreksi(cfg: dict, mu: float | None, toleransi: float = 0.05):
    """Model koreksi yang dilatih pada gesekan ini (+- 0,05) di tangga.yaml; None bila tidak ada.
    (Model 2,1 dipakai di 2,2 lebih buruk daripada tanpa koreksi, jadi tidak dipilih di luar gesekannya.)"""
    tersedia = {float(m): p for m, p in (cfg["model"].get("koreksi") or {}).items()}
    if mu is None or not tersedia:
        return None
    m = min(tersedia, key=lambda x: abs(x - mu))
    return tersedia[m] if abs(m - mu) <= toleransi and path_model(tersedia[m]).exists() else None


class KendaliHibrida:
    def __init__(self, cfg: dict, com_model: dict, arm_stop: float, tinggi: float, koreksi=None, dt: float = 0.02):
        self.cfg, self.dt = cfg, dt
        self.stall = float(cfg["motor"]["stall_torque"])
        self.ctrl = PengendaliMemanjat(com_model, arm_stop, cfg["pengendali"])
        self.jalan = PolicyBeku(cfg["model"]["jalan"])
        self.seimbang = PolicyBeku(cfg["model"]["seimbang"])
        self.koreksi = PolicyBeku(koreksi) if isinstance(koreksi, (str, Path)) else koreksi
        self.koreksi_nm = float(cfg["koreksi"]["torsi_maks"])
        self.reset(tinggi)

    def reset(self, tinggi: float | None = None):
        if tinggi is not None:
            self.tinggi = float(tinggi)
        self.ctrl.reset()
        self.tau_dasar = 0.0

    @property
    def fase(self):
        return self.ctrl.fase

    @staticmethod
    def sensed(obs):
        """(kemiringan badan, laju condong, sudut arm) dari masukan sensor."""
        return O.pitch_from_up(obs[0:3]), float(obs[4]) / O.S_GYRO, float(np.mean(obs[6:8]))

    @staticmethod
    def laju_arm(obs):
        return float(np.mean(obs[8:10])) / O.S_ARM_VEL

    def obs_koreksi(self, obs) -> np.ndarray:
        theta, _, phi = self.sensed(obs)
        ph = np.zeros(len(FASE), np.float32)
        ph[FASE.index(self.ctrl.fase)] = 1.0
        extra = np.array([5.0 * self.tinggi, self.ctrl.xg(theta, phi) / max(jarak_tepi(self.tinggi), 1e-3),
                          self.tau_dasar / self.stall], np.float32)
        return np.clip(np.concatenate([np.asarray(obs, np.float32), ph, extra]), -5.0, 5.0)

    def __call__(self, obs, aksi_koreksi=None) -> np.ndarray:
        """obs: 19 masukan (shared/obs.py; indeks 17 = saklar mode). Mengembalikan aksi [-1, 1] kedua motor.
        aksi_koreksi: dipakai saat training koreksi; None = dari model koreksi (bila ada)."""
        obs = np.asarray(obs, np.float32)
        if aksi_koreksi is None and self.koreksi is not None and self.ctrl.fase != "seimbang":
            aksi_koreksi = self.koreksi(self.obs_koreksi(obs))
        theta, laju, phi = self.sensed(obs)
        tau = self.ctrl.update(theta, laju, phi, self.tinggi, self.dt, self.laju_arm(obs))
        if tau is None:
            raw = obs.copy()
            raw[O.MODE_IDX] = 0.0             # PPO dipakai dalam mode jalan biasa (memanjat diurus aturan)
            # PPO seimbang (dilatih juga mulai dari pose arm di stopper) hanya setelah dorong, sampai arm kembali
            # normal; lalu PPO jalan lagi menuju anak tangga berikutnya
            pol = self.seimbang if self.ctrl.fase == "seimbang" else self.jalan
            tau = pol(raw) * self.stall
        else:
            tau = np.full(2, float(tau))
        self.tau_dasar = float(np.mean(tau))
        if aksi_koreksi is not None and self.ctrl.fase in ("condong", "dorong"):
            tau = tau + self.koreksi_nm * np.clip(np.asarray(aksi_koreksi, float)[:2], -1.0, 1.0)
        return np.clip(tau / self.stall, -1.0, 1.0)
