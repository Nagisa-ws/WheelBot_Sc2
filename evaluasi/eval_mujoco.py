"""Evaluasi di MuJoCo VIEWER (simulator yang sama dengan training): dorongan, jalan, tanjakan, tangga.

    python evaluasi/eval_mujoco.py                    # menu
    python evaluasi/eval_mujoco.py tangga             # isi jumlah, tinggi, injakan (Enter = bawaan), lalu auto/manual
    python evaluasi/eval_mujoco.py tangga --rise 15 --n-steps 2 --tread 55 --mode auto --mu 2.2
    python evaluasi/eval_mujoco.py tanjakan --slope 10
    python eval.py tangga --mujoco                    # sama, lewat pintu evaluasi utama
    (macOS: ganti `python` dengan `mjpython`)

Model: dorongan & jalan = Mission 1; tanjakan = Mission 2 PPO (saklar mode nyala);
tangga = PPO jalan (Mission 1) -> aturan memanjat dari persamaan (+ koreksi PPO) -> PPO seimbang (Mission 2).
Tinggi yang diisi operator juga menjadi MASUKAN pengendali memanjat. Di luar rentang teruji -> PERINGATAN.

KENDALI
  di jendela viewer : panah atas / bawah = kecepatan +-0,1 m/s, panah kiri / kanan = belok
                      (huruf dan angka TIDAK dipakai: itu tombol tampilan viewer MuJoCo; spasi = jeda tampilan)
  di terminal       : ketik perintah lalu Enter
      w / s   kecepatan +-0,1 m/s        a / d   belok kiri / kanan       x   berhenti
      dp N / bl N / ki N / ka N          dorong N newton dari depan / belakang / kiri / kanan (mis. "dp 80")
      r       ulang dari awal            q       keluar
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from Mission2.memanjat.kendali import KendaliHibrida, PolicyBeku, model_koreksi  # noqa: E402
from Mission2.memanjat.lingkungan import RobotTangga  # noqa: E402
from Mission2.memanjat.pengendali import jarak_tepi  # noqa: E402
from shared import obs as O  # noqa: E402
from shared.config import load_env_config  # noqa: E402
from shared.robot_spec import ROOT  # noqa: E402

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262          # kode tombol GLFW
JENIS = ("dorongan", "jalan", "tanjakan", "tangga")
DV, DW, V_MAX, W_MAX, PUSH_S = 0.1, 0.25, 0.8, 1.5, 0.15


def ask(prompt, default, cast=float, lo=None, hi=None):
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


# ====================================================================== perintah operator
class Perintah:
    """Kecepatan/belok dari tombol panah (viewer) dan perintah terminal (thread terpisah)."""

    def __init__(self, terminal: bool):
        self.v, self.w, self.q = 0.0, 0.0, queue.Queue()
        if terminal:
            threading.Thread(target=self._baca, daemon=True).start()

    def _baca(self):
        while True:
            try:
                line = input()
            except EOFError:
                return
            if line.strip():
                self.q.put(line.strip().lower())

    def on_key(self, key):                       # dipanggil viewer
        if key == KEY_UP:
            self.v = min(self.v + DV, V_MAX)
        elif key == KEY_DOWN:
            self.v = max(self.v - DV, -V_MAX)
        elif key == KEY_LEFT:
            self.w = min(self.w + DW, W_MAX)
        elif key == KEY_RIGHT:
            self.w = max(self.w - DW, -W_MAX)

    def proses(self):
        """Perintah terminal yang tertunda -> daftar aksi ('ulang' / 'keluar' / ('dorong', arah, N))."""
        out = []
        while not self.q.empty():
            p = self.q.get().split()
            c = p[0]
            if c == "w": self.v = min(self.v + DV, V_MAX)
            elif c == "s": self.v = max(self.v - DV, -V_MAX)
            elif c == "a": self.w = min(self.w + DW, W_MAX)
            elif c == "d": self.w = max(self.w - DW, -W_MAX)
            elif c == "x": self.v = self.w = 0.0
            elif c == "r": out.append("ulang")
            elif c == "q": out.append("keluar")
            elif c in ("dp", "bl", "ki", "ka"):
                try:
                    out.append(("dorong", c, float(p[1]) if len(p) > 1 else 80.0))
                except ValueError:
                    print("  contoh: dp 80")
            else:
                print("  perintah tidak dikenal (w s a d x | dp/bl/ki/ka N | r q)")
            print(f"  -> v_ref {self.v:+.1f} m/s, belok {self.w:+.2f} rad/s", flush=True)
        return out


# ====================================================================== simulasi: datar / tanjakan (lingkungan training)
class SimMedan:
    """Mission 1/2 PPO pada lingkungan training (lantai datar atau tanjakan), perintah dari operator."""

    def __init__(self, jenis, slope=None, mu=None, auto=False):
        from Mission2.envs.medan_env import Mission2Env
        self.cfg = load_env_config(ROOT / "Mission2" / "configs" / "env_config.yaml")
        tg = load_env_config(ROOT / "Mission2" / "configs" / "tangga.yaml")
        self.env = Mission2Env(self.cfg, eval_mode=True, seed=0)
        self.m, self.d = self.env.m, self.env.d
        self.jenis, self.slope, self.mu, self.auto = jenis, slope, mu, auto
        self.pol = PolicyBeku(tg["model"]["seimbang"] if jenis == "tanjakan" else tg["model"]["jalan"])
        print(f"Model: {self.pol.path}")
        self.hfield = jenis == "tanjakan"

    def reset(self):
        if self.jenis == "tanjakan":
            opt = dict(track="tanjakan", slope_deg=float(self.slope), direction="naik", v_ref=0.0, mode=1.0)
        else:
            opt = dict(track="datar", v_ref=0.0, w_ref=0.0, no_push=True, mode=0.0)
        self.obs, _ = self.env.reset(seed=0, options=opt)
        if self.mu is not None:
            self.env.set_tyre_friction(self.mu)
        self.env.pushes = []

    def dorong(self, arah, F):
        # arah gaya relatif arah hadap robot: dari depan -> ke belakang, dari kiri -> ke kanan, dst.
        ang = {"dp": np.pi, "bl": 0.0, "ki": -np.pi / 2, "ka": np.pi / 2}[arah]
        psi = O.heading(self.env.R)
        f = F * np.array([np.cos(psi + ang), np.sin(psi + ang), 0.0])
        self.env.pushes = [dict(t0=self.env.t, dur=PUSH_S, force=f)]
        return f"dorongan {F:.0f} N dari {dict(dp='depan', bl='belakang', ki='kiri', ka='kanan')[arah]}"

    def step(self, v, w):
        e = self.env
        if self.auto and self.jenis == "tanjakan":
            v, w = (0.0 if e.wheel_x() > e.x_goal else 0.4), 0.0
        e.cmd_fixed = (float(v), float(w))
        self.obs, _, _, _, _ = e.step(self.pol(self.obs))
        tilt = O.tilt_from_up(O.up_in_body(e.R))
        teks = (f"v_ref {e.cmd[0]:+.2f}  v {e.forward_speed():+.2f} m/s | belok {e.cmd[1]:+.2f} | miring "
                f"{np.degrees(tilt):4.1f} deg | arm {np.degrees(e.arm_angles().mean()):+5.0f} deg")
        if self.jenis == "tanjakan":
            teks += f" | x {e.wheel_x():5.2f} m (puncak {e.x_ramp + e.ramp_len:.1f})"
        return dict(t=e.t, jatuh=bool(e.fell), teks=teks, base=e.base_id,
                    selesai=self.jenis == "tanjakan" and e.wheel_x() > e.x_goal)


# ====================================================================== simulasi: tangga (pengendali hibrida)
class RobotTanggaManual(RobotTangga):
    """RobotTangga dengan perintah dari operator (mode manual)."""
    manual = False
    goal = (0.0, 0.0)

    def _update_command(self):
        if not self.manual:
            return super()._update_command()
        dv, dw = self.cfg["tangga"]["percepatan_perintah"] * self.dt, 3.0 * self.dt
        self.cmd[0] += float(np.clip(self.goal[0] - self.cmd[0], -dv, dv))
        self.cmd[1] += float(np.clip(self.goal[1] - self.cmd[1], -dw, dw))
        self.stop_cmd = self.t_top is not None and abs(self.goal[0]) < 1e-6 and abs(self.goal[1]) < 1e-6


def peringatan(cfg, h_cm, n, t_cm, mu, koreksi):
    t, out = cfg["teruji"], []
    if not t["tinggi_cm"][0] <= h_cm <= t["tinggi_cm"][1]:
        out.append(f"tinggi {h_cm:.1f} cm di luar rentang yang diuji ({t['tinggi_cm'][0]:.0f}-{t['tinggi_cm'][1]:.0f} cm)")
    if n > t["jumlah_maks"]:
        out.append(f"{n} anak tangga: yang diuji paling banyak {t['jumlah_maks']}")
    if not t["injakan_cm"][0] <= t_cm <= t["injakan_cm"][1]:
        out.append(f"injakan {t_cm:.0f} cm di luar rentang yang diuji ({t['injakan_cm'][0]:.0f}-{t['injakan_cm'][1]:.0f} cm)")
    tabel = {float(h): float(m) for h, m in t["gesekan_min"].items()}
    if koreksi:
        tabel.update({float(h): float(m) for h, m in t["gesekan_min_koreksi"].items()})
    atas = [h for h in sorted(tabel) if h >= h_cm - 1e-6]
    if atas and mu < tabel[atas[0]] - 1e-6:
        out.append(f"gesekan {mu:.2f}: untuk {atas[0]:.0f} cm yang teruji berhasil mulai gesekan {tabel[atas[0]]:.1f}"
                   + ("" if koreksi else " (tanpa koreksi)"))
    if n > 1:
        out.append("beberapa anak tangga: tingkat berhasilnya lebih rendah daripada satu anak tangga (README)")
    return out


class SimTangga:
    def __init__(self, cfg, n, rise, tread, mu, koreksi, auto, acak):
        self.cfg, self.n, self.rise, self.tread, self.mu, self.auto = cfg, n, rise, tread, mu, auto
        self.r = RobotTanggaManual(cfg, acak=acak, seed=0)
        self.r.manual = not auto
        self.m, self.d = self.r.m, self.r.d
        self.k = KendaliHibrida(cfg, self.r.com_model, self.r.arm_stop, rise, koreksi=koreksi, dt=self.r.dt)
        self.hfield, self.seed, self.fase, self.lapor = False, 0, None, set()

    def reset(self):
        self.r.reset(self.mu, self.seed, n=self.n, tinggi=self.rise, injakan=self.tread)
        self.seed += 1
        self.k.reset(self.rise)
        self.obs = self.r.observasi()
        self.fase, self.lapor = None, set()

    def dorong(self, arah, F):
        return "dorongan hanya untuk jenis evaluasi 'dorongan'"

    def step(self, v, w):
        r, k = self.r, self.k
        r.goal = (v, w)
        r.step(k(self.obs))
        self.obs = r.observasi()
        ev = []
        if k.fase != self.fase:
            self.fase = k.fase
            ev.append(f"t = {r.t:5.2f} s : fase {k.fase.upper()}")
        for i in range(1, r.steps_done + 1):
            if i not in self.lapor:
                self.lapor.add(i); ev.append(f"t = {r.t:5.2f} s : anak tangga ke-{i} terdaki")
        if r.succeeded and "ok" not in self.lapor:
            self.lapor.add("ok"); ev.append(f"BERHASIL: {self.n} anak tangga, diam seimbang di atas (t = {r.t:.2f} s)")
        tilt = O.tilt_from_up(O.up_in_body(r.R))
        teks = (f"fase {k.fase:8s} | v_ref {r.cmd[0]:+.2f}  v {r.forward_speed():+.2f} m/s | tinggi roda "
                f"{r.wheel_bottom_each().min() * 100:5.1f} cm ({r.steps_done}/{self.n}) | miring {np.degrees(tilt):4.1f} deg"
                f" | arm {np.degrees(np.mean(r.d.qpos[r.qa['arm']])):+5.0f}"
                f" deg | torsi {np.mean(r.tau_applied):+5.1f} N m")
        return dict(t=r.t, jatuh=bool(r.fell), teks=teks, base=r.base_id, ev=ev, selesai=bool(r.succeeded))


# ====================================================================== loop utama
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jenis", nargs="?", choices=JENIS)
    ap.add_argument("--rise", type=float, default=None, help="[tangga] tinggi anak tangga (cm)")
    ap.add_argument("--tread", type=float, default=None, help="[tangga] lebar/panjang injakan (cm)")
    ap.add_argument("--n-steps", type=int, default=None, help="[tangga] jumlah anak tangga")
    ap.add_argument("--mode", choices=["auto", "manual"], default=None, help="[tangga, tanjakan]")
    ap.add_argument("--slope", type=float, default=None, help="[tanjakan] sudut (derajat)")
    ap.add_argument("--mu", type=float, default=None, help="gesekan ban (tangga: bawaan 2,2; lainnya: konfigurasi)")
    ap.add_argument("--tanpa-koreksi", action="store_true", help="[tangga] jangan pakai koreksi PPO")
    ap.add_argument("--acak", action="store_true", help="[tangga] acak massa/motor/derau seperti training")
    ap.add_argument("--yes", action="store_true", help="semua nilai bawaan tanpa bertanya")
    ap.add_argument("--headless", type=float, default=None, metavar="DETIK",
                    help="tanpa jendela dan tanpa jeda waktu-nyata, berhenti setelah DETIK waktu simulasi (uji)")
    a = ap.parse_args()
    quiet = a.yes or a.headless is not None

    jenis = a.jenis
    if jenis is None:
        print("Pilih jenis evaluasi (MuJoCo):")
        for i, n in enumerate(JENIS, 1):
            print(f"  {i}. {n}")
        ans = "4" if quiet else (input("Nomor atau nama [4 = tangga]: ").strip().lower() or "4")
        jenis = JENIS[int(ans) - 1] if ans.isdigit() and 1 <= int(ans) <= 4 else ans
        if jenis not in JENIS:
            sys.exit(f"jenis evaluasi '{jenis}' tidak dikenal")

    tg = load_env_config(ROOT / "Mission2" / "configs" / "tangga.yaml")
    if jenis == "tangga":
        if not quiet and None in (a.rise, a.tread, a.n_steps):
            print("\nAtur anak tangga (tekan Enter untuk nilai bawaan):")
        n = a.n_steps if a.n_steps is not None else (1 if quiet else ask("Jumlah anak tangga", 1, int, 1, 12))
        h = a.rise if a.rise is not None else (15.0 if quiet else ask("Tinggi anak tangga (cm)", 15.0, float, 1.0, 20.0))
        t = a.tread if a.tread is not None else (55.0 if quiet else ask("Lebar/panjang injakan (cm)", 55.0, float, 25.0, 150.0))
        mu = float(a.mu if a.mu is not None else 2.2)
        kor = None if a.tanpa_koreksi else model_koreksi(tg, mu)
        print(f"\nTangga {n} x {h:.1f} cm, injakan {t:.0f} cm | gesekan ban {mu} | koreksi PPO: {kor or 'tidak'}")
        print(f"Masukan pengendali: tinggi {h:.1f} cm -> jarak tepi d = {jarak_tepi(h / 100) * 100:.1f} cm")
        for p in peringatan(tg, h, n, t, mu, kor):
            print(f"  PERINGATAN: {p}")
    elif jenis == "tanjakan":
        slope = a.slope if a.slope is not None else (10.0 if quiet else ask("Sudut tanjakan (derajat)", 10.0, float, 1.0, 35.0))
        if slope > 15.0:
            print(f"  PERINGATAN: tanjakan {slope:.0f} deg lebih curam dari yang lulus saat training (15 deg)")
    mode = a.mode
    if mode is None and jenis in ("tangga", "tanjakan"):
        mode = "auto" if quiet else ("manual" if str(ask("auto = jalan sendiri, manual = Anda kendalikan (a/m)", "a",
                                                          str)).lower().startswith("m") else "auto")
    auto = mode == "auto"

    sim = (SimTangga(tg, n, h / 100, t / 100, mu, kor, auto, a.acak) if jenis == "tangga"
           else SimMedan(jenis, slope if jenis == "tanjakan" else None, a.mu, auto))
    sim.reset()
    cmd = Perintah(terminal=a.headless is None)
    if a.headless is not None:
        if jenis == "dorongan":                                # skenario uji tanpa jendela
            for t0, arah in ((2.0, "dp"), (4.0, "bl"), (6.0, "ki")):
                cmd.q.put(f"@{t0} {arah} 60")
        elif jenis == "jalan" or not auto:
            cmd.v = 0.3
        hasil = putar(sim, cmd, None, jenis, a.headless)
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=cmd.on_key) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = int(mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_BODY, "base"))
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.5, -15.0, 120.0
            if sim.hfield:
                viewer.update_hfield(0)
            print(__doc__[__doc__.index("KENDALI"):])
            print(f"Jenis {jenis.upper()}" + (f", mode {mode.upper()}" if mode else "") + ". Jendela viewer MuJoCo "
                  "terbuka (klik jendelanya supaya tombol panah terbaca).", flush=True)
            hasil = putar(sim, cmd, viewer, jenis, None)
    print(f"Selesai. Jatuh {hasil.count(False)} kali" + (f", berhasil {hasil.count(True)} kali" if jenis == "tangga" else "")
          + ".", flush=True)
    sys.stderr.flush()
    import os
    os._exit(0)          # keluar langsung: menutup GLFW + thread masukan terminal kadang membuat Python crash saat exit


def putar(sim, cmd, viewer, jenis, batas_s):
    """Loop simulasi. Dengan viewer: waktu-nyata; bila gambar lambat, beberapa langkah fisika per gambar
    (gerak robot tetap waktu-nyata, hanya gambarnya yang lebih jarang)."""
    terjadwal = []
    while not cmd.q.empty():
        terjadwal.append(cmd.q.get())
    dt = float(sim.r.dt if jenis == "tangga" else sim.env.dt)
    kunci = viewer.lock if viewer is not None else _null
    t0_wall, n_langkah, t_print, hasil = time.time(), 0, 0.0, []
    while viewer is None or viewer.is_running():
        for c in cmd.proses():
            if c == "keluar":
                return hasil
            if c == "ulang":
                with kunci():
                    sim.reset()
                cmd.v = cmd.w = 0.0
                t0_wall, n_langkah = time.time(), 0
                print("-- diulang dari awal --", flush=True)
            else:
                print("  " + sim.dorong(c[1], c[2]), flush=True)
        n = 1 if viewer is None else int(np.clip((time.time() - t0_wall) / dt - n_langkah, 1, 25))
        ev, jatuh = [], False
        with kunci():
            for _ in range(n):
                st = sim.step(cmd.v, cmd.w)
                n_langkah += 1
                ev += st.get("ev", [])
                if st["jatuh"]:
                    jatuh = True
                    break
        for c in list(terjadwal):                              # dorongan terjadwal (uji tanpa jendela)
            t0, arah, F = c.split()
            if st["t"] >= float(t0[1:]):
                print("  " + sim.dorong(arah, float(F)), flush=True)
                terjadwal.remove(c)
        for e in ev:
            print(e, flush=True)
        if jenis == "tangga" and st["selesai"] and (not hasil or hasil[-1] is not True):
            hasil.append(True)
        if jatuh:
            hasil.append(False)
            print(f"robot JATUH pada t = {st['t']:.2f} s -> diulang", flush=True)
            if viewer is not None:
                viewer.sync(); time.sleep(1.0)
            with kunci():
                sim.reset()
            cmd.v = cmd.w = 0.0
            t0_wall, n_langkah = time.time(), 0
            if viewer is None and len(hasil) >= 2:
                return hasil
            continue
        if viewer is not None:
            if hasattr(viewer, "set_texts"):
                viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"{jenis}  t {st['t']:5.1f} s", st["teks"]))
            viewer.sync()
            time.sleep(max(0.0, t0_wall + n_langkah * dt - time.time()))
        if st["t"] - t_print >= 1.0:
            t_print = st["t"]
            print(f"  t {st['t']:5.1f} s | {st['teks']}", flush=True)
        if batas_s is not None and st["t"] >= batas_s:
            return hasil
    return hasil


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
