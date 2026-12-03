"""Evaluasi TANGGA di Meshcat (simulator Drake) dengan pengendali memanjat Mission 2:
PPO jalan (Mission 1) -> aturan dari persamaan tau_tahan (+ koreksi PPO) -> PPO seimbang (Mission 2).

    python evaluasi/eval_tangga.py                     # tanya jumlah, tinggi, injakan (Enter = bawaan), lalu auto/manual
    python evaluasi/eval_tangga.py --n-steps 2 --rise 12 --tread 55 --mode auto
    python evaluasi/eval_tangga.py --batch --episodes 10 --rise 9      # tanpa browser, hasil di terminal

Tinggi yang diisi operator juga menjadi MASUKAN pengendali memanjat (robot tidak punya sensor tinggi).
Gesekan ban: --mu (bawaan 2,2). Koreksi PPO dipakai otomatis bila ada model untuk gesekan itu (2,1 atau 2,0).
Bila isian berada di luar rentang yang sudah diuji, terminal menampilkan PERINGATAN.

Mode AUTO: robot berjalan sendiri ke tangga, memanjat semua anak tangga, lalu berhenti seimbang di atas.
Mode MANUAL (klik area 3D Meshcat dulu): panah atas/bawah = kecepatan, kiri/kanan = belok, spasi = berhenti.
Memanjat tetap otomatis: begitu roda tertahan anak tangga, aturan mengambil alih. R = ulang, Q = keluar.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from Mission2.memanjat.kendali import KendaliHibrida, model_koreksi  # noqa: E402
from Mission2.memanjat.pengendali import jarak_tepi  # noqa: E402
from Mission2.uji_tangga import muat_konfigurasi  # noqa: E402
from shared.com_model import fit_com_model  # noqa: E402
from shared.scene import load_scene, scene_config_from  # noqa: E402
from validation import interactive as I  # noqa: E402
from validation.drake_sim import world_from_cfg  # noqa: E402

X_FIRST = 1.5           # dinding anak tangga pertama (m di depan robot)
FALL_DEG = 75.0
S_CAM, B_RESET, B_QUIT = "Kamera ikut robot (0/1)", "Ulang  [R]", "Keluar  [Q]"


def peringatan(cfg, tinggi_cm, n, injakan_cm, mu, koreksi) -> list[str]:
    """Daftar peringatan bila isian di luar yang sudah diuji (tangga.yaml -> teruji)."""
    t, out = cfg["teruji"], []
    lo, hi = t["tinggi_cm"]
    if not lo <= tinggi_cm <= hi:
        out.append(f"tinggi {tinggi_cm:.1f} cm di luar rentang yang diuji ({lo:.0f}-{hi:.0f} cm)")
    if n > t["jumlah_maks"]:
        out.append(f"{n} anak tangga: yang diuji paling banyak {t['jumlah_maks']}")
    lo, hi = t["injakan_cm"]
    if not lo <= injakan_cm <= hi:
        out.append(f"injakan {injakan_cm:.0f} cm di luar rentang yang diuji ({lo:.0f}-{hi:.0f} cm)")
    tabel = {float(h): float(m) for h, m in t["gesekan_min"].items()}
    if koreksi:
        tabel.update({float(h): float(m) for h, m in t["gesekan_min_koreksi"].items()})
    atas = [h for h in sorted(tabel) if h >= tinggi_cm - 1e-6]
    if atas and mu < tabel[atas[0]] - 1e-6:
        out.append(f"gesekan {mu:.2f}: untuk {atas[0]:.0f} cm yang teruji berhasil mulai gesekan {tabel[atas[0]]:.1f}"
                   + ("" if koreksi else " (tanpa koreksi)"))
    if tinggi_cm > t["drake_tinggi_maks_cm"] + 1e-6:
        out.append(f"di Drake (simulator Meshcat ini) pengendali teruji naik sampai {t['drake_tinggi_maks_cm']:.0f} cm "
                   f"(gesekan 2,2); 13 cm baru naik pada gesekan 3,0 dan 15 cm belum naik sama sekali, walaupun di "
                   f"MuJoCo 13-15 cm berhasil (lihat README)")
    if n > 1:
        out.append("beberapa anak tangga berturut-turut: tingkat berhasilnya lebih rendah daripada satu anak tangga "
                   "(README, tabel tangga)")
    return out


class Penilai:
    """Mencatat anak tangga yang terdaki dan diam seimbang 1 s di atas (kriteria sama dengan uji_tangga.py)."""

    def __init__(self, cfg, n, rise, tread):
        self.b, self.n, self.rise, self.tread = cfg["berhasil"], n, rise, tread
        self.reset()

    def reset(self):
        self.naik, self.t_top, self.t_ok, self.hold_from, self.dilaporkan = 0, None, None, None, False

    def update(self, s, berhenti):
        ev = []
        while (self.naik < self.n and s["z_min"] + 0.012 >= (self.naik + 1) * self.rise
               and s["x"] > X_FIRST + self.naik * self.tread):
            self.naik += 1
            ev.append(f"  t = {s['t']:5.2f} s : anak tangga ke-{self.naik} terdaki")
        if self.t_top is None and self.naik >= self.n:
            self.t_top = s["t"]
        if self.t_top is not None and self.t_ok is None:
            b = self.b
            diam = (s["tilt"] < np.radians(b["miring_deg"]) and abs(s["pitch_rate"]) < b["laju_condong"]
                    and abs(s["v"] - s["v_ref"]) < b["kecepatan"])
            if berhenti and diam:
                self.hold_from = s["t"] if self.hold_from is None else self.hold_from
                if s["t"] - self.hold_from >= b["diam_s"]:
                    self.t_ok = s["t"]
            else:
                self.hold_from = None
        return ev


def siapkan(cfg, n, rise, tread, mu, koreksi, mc=None):
    world = world_from_cfg(cfg, [dict(kind="stairs", x0=X_FIRST, n=n, rise=rise, tread=tread, landing=5.0)], mc, mu=mu)
    world.mode = 1.0
    cm = fit_com_model(load_scene(scene_config_from(cfg)))        # persamaan x_G robot ini (model massa yang sama)
    kendali = KendaliHibrida(cfg, cm, float(world.rob.arm_range[:, 0].max()), rise, koreksi=koreksi, dt=world.dt)
    return world, kendali


def perintah_auto(world, pen, cur, v_auto, x_stop, accel):
    s = world.state()
    stop = pen.t_top is not None and s["x"] > x_stop
    cur[0] = I.slew(cur[0], 0.0 if stop else v_auto, accel, world.dt)
    cur[1] = 0.0
    return cur, stop


def batch(cfg, n, rise, tread, mu, koreksi, episodes, v_auto):
    world, k = siapkan(cfg, n, rise, tread, mu, koreksi)
    pen = Penilai(cfg, n, rise, tread)
    x_stop = X_FIRST + (n - 1) * tread + cfg["tangga"]["batas_berhenti"]
    T = cfg["sim"]["max_episode_s"] + cfg["sim"]["tambah_per_anak_tangga_s"] * (n - 1)
    rng, ok = np.random.default_rng(0), 0
    print(f"\nDrake, {episodes} episode: {n} x {rise * 100:.1f} cm, injakan {tread * 100:.0f} cm, gesekan {mu}, "
          f"koreksi {'ya' if koreksi else 'tidak'}")
    for ep in range(episodes):
        world.reset(x=rng.uniform(-0.3, 0.3), pitch=np.radians(rng.uniform(-2, 2)))
        k.reset(rise); pen.reset()
        cur, fell = np.zeros(2), False
        while world.t < T and pen.t_ok is None:
            cur, stop = perintah_auto(world, pen, cur, v_auto, x_stop, cfg["tangga"]["percepatan_perintah"])
            s = world.step(k, cur)
            pen.update(s, stop)
            if s["tilt"] > np.radians(FALL_DEG):
                fell = True
                break
        ok += pen.t_ok is not None
        print(f"  episode {ep + 1:2d}: " + ("BERHASIL" if pen.t_ok is not None else ("jatuh" if fell else "waktu habis"))
              + f", anak tangga terdaki {pen.naik}/{n}, fase akhir {k.fase}", flush=True)
    print(f"Berhasil {ok}/{episodes}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rise", type=float, default=None, help="tinggi anak tangga (cm)")
    ap.add_argument("--tread", type=float, default=None, help="lebar/panjang injakan (cm)")
    ap.add_argument("--n-steps", type=int, default=None, help="jumlah anak tangga")
    ap.add_argument("--mode", choices=["auto", "manual"], default=None)
    ap.add_argument("--mu", type=float, default=None, help="gesekan ban (bawaan 2,2)")
    ap.add_argument("--tanpa-koreksi", action="store_true", help="jangan pakai koreksi PPO")
    ap.add_argument("--v-auto", type=float, default=0.4, help="kecepatan maju mode auto (m/s)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--yes", action="store_true", help="pakai semua nilai bawaan tanpa bertanya")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--demo", action="store_true", help="--yes --mode auto, lalu keluar sendiri")
    ap.add_argument("--headless", action="store_true", help="tanpa Meshcat dan tanpa jeda waktu-nyata (uji)")
    args = ap.parse_args()
    cfg = muat_konfigurasi()
    quiet = args.yes or args.batch or args.demo or args.headless
    # bawaan tinggi = yang teruji naik di Drake (simulator evaluasi ini); 13-15 cm naik di MuJoCo tetapi belum di Drake
    d_n, d_h, d_t = 1, float(cfg["teruji"]["drake_tinggi_maks_cm"]), 55.0
    if not quiet and None in (args.rise, args.tread, args.n_steps):
        print("\nAtur anak tangga (tekan Enter untuk nilai bawaan):")
    n = args.n_steps if args.n_steps is not None else (d_n if quiet else I.ask("Jumlah anak tangga", d_n, int, 1, 12))
    h_cm = args.rise if args.rise is not None else (d_h if quiet else I.ask("Tinggi anak tangga (cm)", d_h, float, 1.0, 20.0))
    t_cm = args.tread if args.tread is not None else (d_t if quiet else I.ask("Lebar/panjang injakan (cm)", d_t, float, 25.0, 150.0))
    mu = float(args.mu if args.mu is not None else 2.2)
    kor = None if args.tanpa_koreksi else model_koreksi(cfg, mu)
    print(f"\nTangga {n} x {h_cm:.1f} cm, injakan {t_cm:.0f} cm | gesekan ban {mu} | koreksi PPO: {kor or 'tidak'}")
    print(f"Masukan pengendali: tinggi {h_cm:.1f} cm -> jarak tepi d = {jarak_tepi(h_cm / 100) * 100:.1f} cm")
    for w in peringatan(cfg, h_cm, n, t_cm, mu, kor):
        print(f"  PERINGATAN: {w}")
    rise, tread = h_cm / 100.0, t_cm / 100.0
    if args.batch:
        batch(cfg, n, rise, tread, mu, kor, args.episodes, args.v_auto)
        return
    mode = args.mode or ("auto" if quiet else None)
    if mode is None:
        m = I.ask("\nauto = jalan sendiri, manual = Anda kendalikan dengan keyboard (a/m)", "a", str)
        mode = "manual" if str(m).lower().startswith("m") else "auto"

    mc = None if args.headless else I.open_meshcat(args.port)
    world, k = siapkan(cfg, n, rise, tread, mu, kor, mc)
    script = [(60.0, "click", B_QUIT)] if (args.demo or args.headless) else None
    c = I.Controls(mc, script)
    acc = cfg["tangga"]["percepatan_perintah"]
    drive = I.DriveKeys(c, accel=acc, yaw_accel=3.0, mode=1.0) if mode == "manual" else None
    c.slider(S_CAM, 0.0, 1.0, 1.0, 1.0)
    c.button(B_RESET, "KeyR"); c.button(B_QUIT, "KeyQ")
    pen = Penilai(cfg, n, rise, tread)
    x_stop = X_FIRST + (n - 1) * tread + cfg["tangga"]["batas_berhenti"]
    print(f"Mode {mode.upper()}. Anak tangga pertama {X_FIRST:.1f} m di depan robot.  R = ulang, Q = keluar")
    st, pacer = I.Status(enabled=not args.headless), I.Pacer(world.dt, realtime=not args.headless)
    cur, t_wall, hasil, fase = np.zeros(2), 0.0, [], None
    if mode == "auto" and mc is not None:
        I.follow_camera(mc, world.state(), offset=(0.8, -4.2, 1.3))
        for _ in range(100):                               # 2 s jeda supaya browser sempat terbuka
            pacer.wait()

    def ulang():
        world.reset(); k.reset(rise); pen.reset(); cur[:] = 0.0
        if drive:
            drive.reset()

    while True:
        c.poll(t_wall)
        if c.clicks(B_QUIT):
            break
        if c.clicks(B_RESET):
            ulang(); st.event("-- diulang dari awal --")
        if mode == "auto":
            cur, stop = perintah_auto(world, pen, cur, args.v_auto, x_stop, acc)
        else:
            cur = drive.update(world.dt)
            stop = abs(c.get(I.DriveKeys.V)) < 1e-6 and abs(c.get(I.DriveKeys.W)) < 1e-6
        s = world.step(k, cur)
        t_wall += world.dt
        if k.fase != fase:
            fase = k.fase
            st.event(f"  t = {s['t']:5.2f} s : fase {fase.upper()}")
        for e in pen.update(s, stop):
            st.event(e)
        if pen.t_ok is not None and not pen.dilaporkan:
            pen.dilaporkan = True
            hasil.append(True)
            st.event(f"BERHASIL: {n} anak tangga, diam seimbang di atas pada t = {pen.t_ok:.2f} s")
            if script:
                break
        if s["tilt"] > np.radians(FALL_DEG):
            hasil.append(False)
            st.event(f"robot JATUH pada t = {s['t']:.2f} s (fase {k.fase}), anak tangga terdaki {pen.naik}/{n} -> diulang")
            for _ in range(25):
                pacer.wait()
            ulang()
            if script and len(hasil) >= 2:
                break
        if c.get(S_CAM) > 0.5 and mc is not None:
            I.follow_camera(mc, s, offset=(0.8, -4.2, 1.3))
        st.show(t_wall, f"t {s['t']:5.1f} s | fase {k.fase:8s} | v_ref {cur[0]:+.2f} -> v {s['v']:+.2f} m/s | tinggi roda "
                        f"{s['z'] * 100:5.1f} cm ({pen.naik}/{n}) | miring {np.degrees(s['tilt']):4.1f} deg | arm "
                        f"{np.degrees(s['arm']):+5.0f} deg | torsi {s['tau_R']:+5.1f}/{s['tau_L']:+5.1f} N m")
        if script and c.script_done(t_wall):
            break
        pacer.wait()
    st.event(f"Selesai. Percobaan: {len(hasil)}, berhasil: {sum(hasil)}.")


if __name__ == "__main__":
    main()
