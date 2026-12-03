"""Perangkat evaluasi interaktif di Meshcat (dijalankan dari terminal, dibuka di browser).

Kontrol = tombol dan slider Meshcat. Tiap tombol/slider punya tombol keyboard; keyboard hanya terbaca ketika
jendela browser Meshcat sedang aktif (klik dulu area 3D-nya).

`Controls` juga bisa berjalan TANPA Meshcat dengan masukan terjadwal (`script`) -- dipakai mode --demo dan untuk uji.
"""
from __future__ import annotations

import sys
import time

import numpy as np


def open_meshcat(port: int | None = None):
    from pydrake.geometry import Meshcat
    mc = Meshcat(port) if port else Meshcat()
    print("\n" + "=" * 78)
    print(f"  Meshcat aktif. Buka alamat ini di browser:   {mc.web_url()}")
    print("  (klik area 3D sekali supaya tombol keyboard terbaca; panel kontrol ada di kanan atas)")
    print("=" * 78 + "\n", flush=True)
    return mc


class Controls:
    """Tombol + slider. Dengan meshcat=None nilainya disimpan lokal dan digerakkan oleh `script`:
    daftar (waktu_s, "click", nama) atau (waktu_s, "set", nama, nilai)."""

    def __init__(self, meshcat=None, script: list | None = None):
        self.mc = meshcat
        self.script = sorted(script or [], key=lambda e: e[0])
        self._i = 0
        self._seen: dict[str, int] = {}
        self._fake_clicks: dict[str, int] = {}
        self._fake_val: dict[str, float] = {}
        self._range: dict[str, tuple] = {}
        if meshcat is not None:
            meshcat.DeleteAddedControls()

    def button(self, name: str, key: str = ""):
        self._seen[name] = 0
        self._fake_clicks[name] = 0
        if self.mc is not None:
            self.mc.AddButton(name, key)

    def slider(self, name: str, lo: float, hi: float, step: float, value: float, dec_key: str = "", inc_key: str = ""):
        self._fake_val[name] = value
        self._range[name] = (lo, hi)
        if self.mc is not None:
            self.mc.AddSlider(name, lo, hi, step, value, dec_key, inc_key)

    def poll(self, t: float):
        """Menjalankan masukan terjadwal yang waktunya sudah lewat."""
        while self._i < len(self.script) and self.script[self._i][0] <= t:
            e = self.script[self._i]; self._i += 1
            if e[1] == "click":
                self._fake_clicks[e[2]] += 1
            else:
                self.set(e[2], e[3])

    def clicks(self, name: str) -> int:
        """Jumlah klik BARU sejak pemanggilan terakhir."""
        n = self._fake_clicks[name] + (self.mc.GetButtonClicks(name) if self.mc is not None else 0)
        new = n - self._seen[name]
        self._seen[name] = n
        return new

    def get(self, name: str) -> float:
        return float(self.mc.GetSliderValue(name)) if self.mc is not None else float(self._fake_val[name])

    def set(self, name: str, value: float):
        lo, hi = self._range[name]
        value = float(np.clip(value, lo, hi))
        self._fake_val[name] = value
        if self.mc is not None:
            self.mc.SetSliderValue(name, value)

    def script_done(self, t: float) -> bool:
        return bool(self.script) and self._i >= len(self.script) and t > self.script[-1][0] + 4.0


class Pacer:
    """Menahan loop supaya waktu simulasi = waktu nyata x speed."""

    def __init__(self, dt: float, realtime: bool = True, speed: float = 1.0):
        self.dt, self.realtime, self.speed = dt, realtime, speed
        self.t_next = time.perf_counter()

    def wait(self):
        if not self.realtime:
            return
        self.t_next += self.dt / self.speed
        lag = self.t_next - time.perf_counter()
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.5:                       # tertinggal jauh (komputer lambat): jangan dikejar
            self.t_next = time.perf_counter()


class Status:
    """Satu baris status yang ditimpa terus di terminal."""

    def __init__(self, period: float = 0.25, enabled: bool = True):
        self.period, self.enabled, self.t_last = period, enabled, -1e9

    def show(self, t: float, text: str):
        if self.enabled and t - self.t_last >= self.period:
            self.t_last = t
            sys.stdout.write("\r" + text.ljust(118)[:118]); sys.stdout.flush()

    def event(self, text: str):
        sys.stdout.write(("\r" + " " * 118 + "\r" if self.enabled else "") + text + "\n"); sys.stdout.flush()


def follow_camera(meshcat, s: dict, offset=(-2.4, -2.6, 1.5), height: float = 0.45):
    if meshcat is not None:
        target = np.array([s["x"], s["y"], s["z"] + height])
        meshcat.SetCameraPose(target + np.asarray(offset, float), target)


def show_push(meshcat, world, force):
    """Garis merah dari titik dorong searah gaya (panjang sebanding besar gaya)."""
    if meshcat is None:
        return
    from pydrake.geometry import Rgba
    if force is None:
        meshcat.Delete("/dorongan")
        return
    X = world._base()[0]
    p = X.translation() + X.rotation().matrix() @ np.array([0.0, 0.0, world.push_height])
    f = np.asarray(force, float)
    tail = p - f / max(np.linalg.norm(f), 1e-9) * (0.15 + 0.004 * np.linalg.norm(f))
    meshcat.SetLine("/dorongan", np.column_stack([tail, p]), 8.0, Rgba(0.9, 0.1, 0.1, 1.0))


def slew(cur: float, goal: float, rate: float, dt: float) -> float:
    return cur + float(np.clip(goal - cur, -rate * dt, rate * dt))


class DriveKeys:
    """Kendali gerak dengan keyboard (lingkungan jalan/tanjakan dan mode manual tangga):
        M                 : saklar mode memanjat nyala / mati
        panah atas/bawah  : tambah/kurangi kecepatan maju v_ref     panah kiri/kanan : belok kiri/kanan (w_ref)
        spasi             : berhenti (v_ref = w_ref = 0)
    """
    V, W = "Kecepatan v_ref (m/s)  [panah atas / bawah]", "Belok w_ref (rad/s)  [panah kiri / kanan]"
    STOP = "BERHENTI  [spasi]"
    MODE = "MODE MEMANJAT nyala / mati  [M]"

    def __init__(self, c: Controls, v_max: float = 0.7, v_back: float = 0.5, w_max: float = 1.0,
                 accel: float = 1.0, yaw_accel: float = 3.0, mode: float = 0.0):
        self.c, self.accel, self.yaw_accel = c, accel, yaw_accel
        self.mode = float(mode)            # saklar mode memanjat: tombol M membaliknya
        c.button(self.MODE, "KeyM")
        c.slider(self.V, -v_back, v_max, 0.1, 0.0, "ArrowDown", "ArrowUp")
        c.slider(self.W, -w_max, w_max, 0.25, 0.0, "ArrowRight", "ArrowLeft")
        c.button(self.STOP, "Space")
        self.cmd = np.zeros(2)

    def reset(self):
        self.c.set(self.V, 0.0); self.c.set(self.W, 0.0); self.cmd[:] = 0.0

    def update(self, dt: float) -> np.ndarray:
        if self.c.clicks(self.STOP):
            self.c.set(self.V, 0.0); self.c.set(self.W, 0.0)
        if self.c.clicks(self.MODE) % 2:
            self.mode = 1.0 - self.mode
            print(f"  mode memanjat: {'NYALA' if self.mode else 'mati'}", flush=True)
        self.cmd[0] = slew(self.cmd[0], self.c.get(self.V), self.accel, dt)
        self.cmd[1] = slew(self.cmd[1], self.c.get(self.W), self.yaw_accel, dt)
        return self.cmd


def ask(prompt: str, default, cast=float, lo=None, hi=None):
    """Tanya di terminal; Enter = nilai bawaan."""
    while True:
        try:
            raw = input(f"  {prompt} [{default}]: ").strip()
        except EOFError:
            raw = ""
        if raw == "":
            return default
        try:
            v = cast(raw.replace(",", "."))
        except ValueError:
            print("    masukan tidak dikenali, coba lagi"); continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            print(f"    harus antara {lo} dan {hi}"); continue
        return v
