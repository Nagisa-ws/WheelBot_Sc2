"""Medan: datar, heightfield (tanjakan / bergelombang / berbatu) dan tangga balok yang diubah saat runtime."""
from __future__ import annotations

import mujoco
import numpy as np

from .robot_spec import Names

HALF_Z = 0.5        # setengah tinggi balok tangga (tertanam di bawah lantai; hanya sisi atas yang dipakai)
PARK_Z = -20.0


class Terrain:
    def __init__(self, m: mujoco.MjModel, n_stairs: int):
        self.m = m
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.floor = gid(Names.floor)
        self.hf_geom = gid(Names.hfield)
        self.hf_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_HFIELD, Names.hfield)
        self.stairs = [gid(Names.stair.format(i=i)) for i in range(n_stairs)]
        self.stair_set = set(self.stairs)
        self.half_y = float(m.geom_size[self.stairs[0]][1])
        self.nrow, self.ncol = int(m.hfield_nrow[self.hf_id]), int(m.hfield_ncol[self.hf_id])
        rx, ry, self.zmax, _ = m.hfield_size[self.hf_id]
        self.x0 = float(m.geom_pos[self.hf_geom][0] - rx)
        self.length, self.width = 2 * float(rx), 2 * float(ry)
        self.xs = self.x0 + np.linspace(0.0, self.length, self.ncol)
        self.ys = np.linspace(-ry, ry, self.nrow)
        self.adr = int(m.hfield_adr[self.hf_id])
        self.mode = "flat"
        self.profile = np.zeros(self.ncol)          # tinggi rata-rata per kolom x (untuk referensi)
        self.steps: list[tuple[float, float, float]] = []   # (x_awal, x_akhir, tinggi_atas)
        self.set_flat()

    # ------------------------------------------------------------------ mode
    def _park_stairs(self):
        m = self.m
        for g in self.stairs:
            m.geom_pos[g] = [0.0, 0.0, PARK_Z]
            m.geom_size[g] = [0.1, self.half_y, 0.1]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            m.geom_aabb[g] = [0, 0, 0, *m.geom_size[g]]
        self.steps = []

    # MuJoCo menentukan pasangan tabrakan saat kompilasi, jadi geom medan yang tidak dipakai DIPARKIR jauh di bawah
    # (bukan dimatikan lewat contype/conaffinity).
    def _floor(self, on: bool):
        self.m.geom_pos[self.floor][2] = 0.0 if on else -100.0

    def _hfield(self, on: bool):
        self.m.geom_pos[self.hf_geom][2] = 0.0 if on else -60.0

    def _midphase(self, on: bool):
        """BVH badan-dunia dibuat saat kompilasi; geom medan yang dipindah/diubah saat runtime tidak ada di dalamnya,
        jadi midphase dimatikan selama medan non-datar dipakai (uji tabrakan langsung per pasangan geom)."""
        bit = int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        if on:
            self.m.opt.disableflags &= ~bit
        else:
            self.m.opt.disableflags |= bit

    def set_flat(self):
        self._park_stairs(); self._hfield(False); self._floor(True); self._midphase(True)
        self.mode = "flat"; self.profile[:] = 0.0

    def set_heightfield(self, heights: np.ndarray):
        """heights: (nrow, ncol) dalam meter, >= 0."""
        self._park_stairs(); self._floor(False); self._hfield(True); self._midphase(False)
        h = np.clip(heights, 0.0, self.zmax)
        self.m.hfield_data[self.adr: self.adr + self.nrow * self.ncol] = (h / self.zmax).astype(np.float32).ravel()
        self.profile = h.mean(axis=0)
        self.mode = "hfield"

    def set_stairs(self, x0: float, n: int, rise: float, tread: float, landing: float = 4.0):
        if n > len(self.stairs):
            raise ValueError(f"butuh {n} balok tangga, scene hanya punya {len(self.stairs)} (ubah scene.n_stairs)")
        self._park_stairs(); self._hfield(False); self._floor(True); self._midphase(False)
        m = self.m
        x_end = x0 + n * tread + landing
        for i in range(n):
            g = self.stairs[i]
            xa, top = x0 + i * tread, (i + 1) * rise
            m.geom_pos[g] = [0.5 * (xa + x_end), 0.0, top - HALF_Z]
            m.geom_size[g] = [0.5 * (x_end - xa), self.half_y, HALF_Z]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            m.geom_aabb[g] = [0, 0, 0, *m.geom_size[g]]
            self.steps.append((xa, x_end, top))
        self.mode = "stairs"

    # ------------------------------------------------------------------ query
    def height_at(self, x: float) -> float:
        if self.mode == "hfield":
            return float(np.interp(x, self.xs, self.profile))
        h = 0.0
        for xa, xb, top in self.steps:
            if xa <= x <= xb:
                h = max(h, top)
        return h

    def slope_at(self, x: float, dx: float = 0.15) -> float:
        """Kemiringan rata-rata (rad) di sekitar x."""
        return float(np.arctan2(self.height_at(x + dx) - self.height_at(x - dx), 2 * dx))


# ---------------------------------------------------------------------- generator profil heightfield
def _smooth(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return a
    k = np.ones(n) / n
    pad = np.pad(a, (n, n), mode="edge")
    return np.convolve(pad, k, mode="same")[n:-n]


def make_heightfield(terr: Terrain, rng: np.random.Generator, kind: str, *, slope_deg: float = 0.0,
                     rough: float = 0.0, wave: float = 0.0, x_start: float = 1.5, ramp_len: float = 4.0,
                     transition: float = 0.30) -> np.ndarray:
    """Membuat peta tinggi (nrow, ncol).

    kind: "flat" | "slope" | "wave" | "rough" | "mixed"
    slope_deg : sudut tanjakan (mulai di x_start, panjang datar-nya ramp_len, lalu dataran atas)
    rough     : amplitudo batu/benjolan acak (m)      wave : amplitudo gelombang (m)
    """
    xs, ys = terr.xs, terr.ys
    dx = xs[1] - xs[0]
    base = np.zeros_like(xs)
    if kind in ("slope", "mixed") and slope_deg > 0:
        g = np.tan(np.radians(slope_deg))
        ramp = np.clip(xs - x_start, 0.0, ramp_len) * g
        base = _smooth(ramp, max(1, int(round(transition / dx))))     # sudut kaki/puncak tanjakan dibulatkan
    H = np.tile(base, (len(ys), 1))
    fade = np.clip((xs - (x_start - 0.6)) / 0.6, 0.0, 1.0)            # area awal selalu datar
    if kind in ("wave", "mixed") and wave > 0:
        w = np.zeros_like(xs)
        for _ in range(3):
            lam = rng.uniform(0.6, 2.0)
            w += np.sin(2 * np.pi * xs / lam + rng.uniform(0, 2 * np.pi)) / 3.0
        phase_y = rng.uniform(-0.6, 0.6)                              # gelombang sedikit serong
        Wm = np.stack([np.interp(xs + phase_y * y, xs, w) for y in ys])
        H = H + wave * (Wm + 1.0) * fade
    if kind in ("rough", "mixed") and rough > 0:
        n = rng.standard_normal((len(ys), len(xs)))
        kx = max(1, int(round(0.10 / dx)))
        n = np.stack([_smooth(r, kx) for r in n])                     # batu ~10 cm
        n = (n - n.min()) / max(n.max() - n.min(), 1e-9)
        H = H + rough * n * fade
    return np.maximum(H, 0.0)
