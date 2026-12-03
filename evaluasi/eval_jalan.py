"""Evaluasi JALAN DAN TANJAKAN di Meshcat (simulator Drake): Anda mengendalikan robot dengan keyboard.

    python evaluasi/eval_jalan.py --slopes              # JALAN: lantai datar saja (tanpa tanjakan)
    python evaluasi/eval_jalan.py                       # TANJAKAN: terminal menanyakan sudutnya (Enter = 10 derajat)
    python evaluasi/eval_jalan.py --slopes 5 10 15      # tanjakan langsung dipilih (tanpa pertanyaan)
    python evaluasi/eval_jalan.py --batch               # tanpa browser: uji jalan + tiap tanjakan, hasil di terminal
    python evaluasi/eval_jalan.py --demo                # gerak otomatis terjadwal (tanpa keyboard)

Kontrol (klik area 3D Meshcat dulu):
    panah atas / bawah  : tambah / kurangi kecepatan maju (negatif = mundur), langkah 0.1 m/s
    panah kiri / kanan  : belok kiri / kanan, langkah 0.25 rad/s
    spasi               : berhenti        R : kembali ke titik awal        Q : keluar
Di depan robot ada jalur-jalur tanjakan (naik - datar - turun); warnanya dijelaskan di terminal.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from shared import evaluate as E  # noqa: E402
from validation import interactive as I  # noqa: E402

HERE = Path(__file__).resolve().parent
FALL_DEG = 65.0
LANE, X_RAMP, RAMP_LEN, TOP_LEN = 2.4, 3.0, 2.5, 2.0
COLOR_NAMES = ["hijau", "biru", "kuning", "jingga", "merah", "ungu"]
S_CAM, B_RESET, B_QUIT = "Kamera ikut robot (0/1)", "Ulang  [R]", "Keluar  [Q]"


def ramps(slopes):
    """Jalur tanjakan berdampingan: yang paling landai di tengah (lurus di depan robot)."""
    order = sorted(range(len(slopes)), key=lambda i: slopes[i])
    ys, k = {}, 0
    for rank, i in enumerate(order):                     # 0, +1, -1, +2, -2, ...
        ys[i] = ((rank + 1) // 2) * LANE * (1 if rank % 2 else -1) if rank else 0.0
    return [dict(kind="ramp", x0=X_RAMP, y=ys[i], slope_deg=float(a), length=RAMP_LEN, top_len=TOP_LEN, descend=True)
            for i, a in enumerate(slopes)]


def trained_slopes():
    """Sudut tanjakan yang lulus saat training (dari curriculum_state.json), untuk keterangan di terminal."""
    out = []
    for p in E.passed_levels("tanjakan")[0]:
        out += p["cfg"].get("slopes_deg", [])
    return sorted(set(out))


def run_segment(world, policy, cmd, seconds, slew=(1.0, 3.0), until=None):
    """Menjalankan perintah tetap selama `seconds`; mengembalikan (jatuh?, jejak)."""
    cur, tr = world.cmd.copy(), []
    for _ in range(int(round(seconds / world.dt))):
        cur[0] = I.slew(cur[0], cmd[0], slew[0], world.dt); cur[1] = I.slew(cur[1], cmd[1], slew[1], world.dt)
        s = world.step(policy, cur)
        tr.append(s)
        if s["tilt"] > np.radians(FALL_DEG):
            return True, tr
        if until is not None and until(s):
            break
    return False, tr


def batch(policy, make, slopes, v_slope=0.4):
    print("\n(a) Lantai datar - mengikuti perintah (simulator Drake)")
    world = make()
    tests = [("maju 0.5 m/s", (0.5, 0.0)), ("mundur 0.4 m/s", (-0.4, 0.0)), ("berhenti", (0.0, 0.0)),
             ("belok kiri 0.75 rad/s di tempat", (0.0, 0.75)), ("belok kanan 0.75 rad/s di tempat", (0.0, -0.75)),
             ("maju 0.5 m/s sambil belok kiri 0.5 rad/s", (0.5, 0.5)), ("maju 0.5 m/s sambil belok kanan", (0.5, -0.5))]
    for name, cmd in tests:
        world.reset()
        fell, tr = run_segment(world, policy, cmd, 6.0)
        tail = tr[len(tr) // 2:]
        v, w = np.mean([s["v"] for s in tail]), np.mean([s["yaw_rate"] for s in tail])
        print(f"  {name:42s}: {'JATUH' if fell else 'ok   '}  v = {v:+.2f} m/s (perintah {cmd[0]:+.2f}), "
              f"laju belok = {w:+.2f} rad/s (perintah {cmd[1]:+.2f}), miring maks "
              f"{np.degrees(max(s['tilt'] for s in tr)):.1f} deg")
    print(f"\n(b) Tanjakan - naik lalu turun dengan v_ref {v_slope:.2f} m/s")
    for a in slopes:
        world = make([dict(kind="ramp", x0=1.2, slope_deg=float(a), length=RAMP_LEN, top_len=3.0, descend=True)])
        world.mode = 1.0               # tanjakan: saklar mode memanjat menyala
        h = world.terrain[0]["height"]
        world.reset()
        fell, tr = run_segment(world, policy, (v_slope, 0.0), 20.0, until=lambda s: s["x"] > 1.2 + RAMP_LEN + 1.0)
        up = (not fell) and tr[-1]["x"] > 1.2 + RAMP_LEN + 1.0
        res = f"  tanjakan {a:4.0f} deg (tinggi {h:.2f} m): naik {'BERHASIL' if up else ('JATUH' if fell else 'tidak sampai')}"
        if up:
            res += f" dalam {tr[-1]['t']:.1f} s, torsi motor rata-rata di tanjakan " \
                   f"{np.mean([abs(s['tau_R']) + abs(s['tau_L']) for s in tr if 1.4 < s['x'] < 1.0 + RAMP_LEN]) / 2:.1f} N m"
            x_end = 1.2 + 2 * RAMP_LEN + 3.0 + 0.8
            fell2, tr2 = run_segment(world, policy, (v_slope, 0.0), 22.0, until=lambda s: s["x"] > x_end)
            down = (not fell2) and tr2[-1]["x"] > x_end
            res += f" | turun {'BERHASIL' if down else ('JATUH' if fell2 else 'tidak sampai')}"
        print(res, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    E.add_common_args(ap)
    ap.add_argument("--slopes", type=float, nargs="*", default=None,
                    help="sudut tanjakan (derajat); tanpa nilai = lantai datar; tidak diisi = ditanyakan")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--headless", action="store_true", help="tanpa Meshcat dan tanpa jeda waktu-nyata (uji)")
    args = ap.parse_args()
    model, policy, cfg, make = E.setup(args)
    ok = trained_slopes()
    print("Tanjakan yang lulus saat training: " + (", ".join(f"{a:.0f} deg" for a in ok) if ok else "belum ada"))
    if args.slopes is None:
        if args.batch:
            args.slopes = [5, 10, 15, 20, 25]
        elif args.demo or args.headless:
            args.slopes = [10]
        else:
            while True:
                raw = I.ask("Sudut tanjakan (derajat, boleh beberapa dipisah spasi)", "10", str)
                try:
                    args.slopes = [float(x.replace(",", ".")) for x in str(raw).split()]
                    if args.slopes and all(1.0 <= a <= 35.0 for a in args.slopes):
                        break
                except ValueError:
                    pass
                print("    isi angka 1-35, mis. 10 atau 5 15")
    top = max(ok) if ok else 0.0
    for a in args.slopes:
        if a > top + 1e-6:
            print(f"  PERINGATAN: tanjakan {a:.0f} deg lebih curam dari yang lulus saat training ({top:.0f} deg)")
    if args.batch:
        batch(policy, make, args.slopes)
        return

    terr = ramps(args.slopes)
    script = None
    if args.demo or args.headless:
        V, W = I.DriveKeys.V, I.DriveKeys.W
        script = [(1.0, "set", V, 0.5), (4.0, "set", W, 0.75), (6.0, "set", W, 0.0), (8.0, "set", V, -0.3),
                  (11.0, "click", I.DriveKeys.STOP), (13.0, "click", B_RESET), (14.0, "set", V, 0.5),
                  (30.0, "click", B_QUIT)]
    mc = None if args.headless else I.open_meshcat(args.port)
    world = make(terr, mc)
    c = I.Controls(mc, script)
    tk = cfg["task"]
    drive = I.DriveKeys(c, accel=tk["cmd_accel"], yaw_accel=tk["cmd_yaw_accel"], mode=1.0 if args.slopes else 0.0)
    print(f"Saklar mode memanjat: {'NYALA' if drive.mode else 'mati'} (tombol M untuk mengubah)")
    c.slider(S_CAM, 0.0, 1.0, 1.0, 1.0)
    c.button(B_RESET, "KeyR"); c.button(B_QUIT, "KeyQ")
    print("Kontrol" + __doc__.split("Kontrol")[1])
    for i, t in enumerate(terr):
        side = "lurus di depan" if t["y"] == 0 else (f"{abs(t['y']):.1f} m di kiri" if t["y"] > 0 else f"{abs(t['y']):.1f} m di kanan")
        print(f"  tanjakan {t['slope_deg']:4.0f} deg : warna {COLOR_NAMES[i % len(COLOR_NAMES)]:7s} ({side}), tinggi {t['height']:.2f} m")
    st, pacer = I.Status(enabled=not args.headless), I.Pacer(world.dt, realtime=not args.headless)
    t_wall, n_fall = 0.0, 0
    while True:
        c.poll(t_wall)
        if c.clicks(B_QUIT):
            break
        if c.clicks(B_RESET):
            world.reset(); drive.reset(); st.event("-- kembali ke titik awal --")
        cmd = drive.update(world.dt)
        world.mode = drive.mode
        s = world.step(policy, cmd)
        t_wall += world.dt
        if s["tilt"] > np.radians(FALL_DEG):
            n_fall += 1
            st.event(f"robot JATUH di x = {s['x']:.2f} m, y = {s['y']:.2f} m (v_ref {cmd[0]:+.2f} m/s) -> kembali ke titik awal")
            for _ in range(25):
                pacer.wait()
            world.reset(); drive.reset()
        if c.get(S_CAM) > 0.5:
            I.follow_camera(mc, s)
        st.show(t_wall, f"v_ref {cmd[0]:+.2f} -> v {s['v']:+.2f} m/s | belok {cmd[1]:+.2f} -> {s['yaw_rate']:+.2f} rad/s | "
                        f"posisi ({s['x']:+.1f}, {s['y']:+.1f}, {s['z']:.2f}) m | miring {np.degrees(s['tilt']):4.1f} deg | "
                        f"torsi {s['tau_R']:+5.1f}/{s['tau_L']:+5.1f} N m")
        if script and c.script_done(t_wall):
            break
        pacer.wait()
    st.event(f"Selesai. Robot jatuh {n_fall} kali.")


if __name__ == "__main__":
    main()
