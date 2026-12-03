"""Lingkungan Gymnasium untuk MELATIH policy koreksi (Mission2/train_mission2.py --bagian koreksi).

Aksi policy (2 angka, x torsi_maks N m) ditambahkan ke torsi aturan memanjat selama fase condong dan dorong.
Langkah jalan dan seimbang (koreksi tidak berpengaruh) dijalankan di dalam step() sekaligus, jadi PPO hanya melihat
langkah fase condong dan dorong (~100-160 per episode). Hadiah = hasil akhir: berhasil +100, jatuh -30, biaya koreksi."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .kendali import OBS_KOREKSI, KendaliHibrida
from .lingkungan import RobotTangga


class KoreksiGym(gym.Env):
    def __init__(self, cfg: dict, seed: int = 0):
        self.r = RobotTangga(cfg, acak=True, seed=seed)
        self.k = KendaliHibrida(cfg, self.r.com_model, self.r.arm_stop, cfg["tangga"]["tinggi"], dt=self.r.dt)
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (OBS_KOREKSI,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.hd = cfg["koreksi"]["hadiah"]
        self.mu = float(cfg["koreksi"]["gesekan_kurikulum"][0])

    def set_mu(self, mu):
        self.mu = float(mu)

    def _aktif(self):
        return self.k.fase in ("condong", "dorong")

    def _langkah(self, a):
        ok0 = self.r.succeeded                    # self.obs = masukan sensor yang juga dilihat policy koreksi
        done, fell = self.r.step(self.k(self.obs, aksi_koreksi=a))
        self.obs = self.r.observasi()
        r = self.hd["berhasil"] if (self.r.succeeded and not ok0) else 0.0
        return done, fell, r

    def reset(self, *, seed=None, options=None):
        for _ in range(20):
            self.r.reset(self.mu, seed)
            self.k.reset(self.r.rise)
            self.obs = self.r.observasi()
            seed, done = None, False
            while not done and not self._aktif():
                done, _, _ = self._langkah(np.zeros(2))
            if not done:                          # (gagal sebelum fase memanjat sangat jarang: ulangi episode)
                break
        return self.k.obs_koreksi(self.obs), {}

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        rew = -self.hd["biaya_koreksi"] * float(np.mean(a ** 2))
        done, fell, r = self._langkah(a)
        rew += r
        while not done and not self._aktif():
            done, fell, r = self._langkah(np.zeros(2))
            rew += r
        info = {}
        if done:
            rew -= self.hd["jatuh"] if fell else 0.0
            info["ep"] = dict(berhasil=self.r.berhasil, naik=self.r.steps_done, jatuh=fell, mu=self.mu)
        return self.k.obs_koreksi(self.obs), float(rew), bool(done and fell), bool(done and not fell), info
