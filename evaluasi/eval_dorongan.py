"""Evaluasi DORONGAN di Meshcat (simulator Drake): robot berdiri seimbang, Anda memberi gaya dorong sesaat.

    python evaluasi/eval_dorongan.py                # interaktif: buka alamat Meshcat yang dicetak di terminal
    python evaluasi/eval_dorongan.py --batch        # tanpa browser: tabel "dorongan x N -> seimbang lagi dalam t s"
    python evaluasi/eval_dorongan.py --demo         # dorongan otomatis (tanpa keyboard), tetap tampil di Meshcat

Kontrol (klik area 3D Meshcat dulu):
    panah atas / bawah / kiri / kanan : dorong robot ke depan / belakang / kiri / kanan
    tombol  -  dan  =                 : kurangi / tambah besar gaya dorong (atau geser slider di layar)
    R : ulang dari posisi berdiri     Q : keluar
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from shared import evaluate as E  # noqa: E402
from validation import interactive as I  # noqa: E402
from validation.drake_sim import balanced  # noqa: E402

HERE = Path(__file__).resolve().parent
HOLD_S = 0.5            # "seimbang lagi" = miring < 5 deg, laju pitch < 0.5 rad/s, laju < 0.25 m/s selama 0.5 s
FALL_DEG = 70.0
DIRS = {"depan": 0.0, "kiri": np.pi / 2, "belakang": np.pi, "kanan": -np.pi / 2}
B = {"depan": "Dorong ke DEPAN  [panah atas]", "belakang": "Dorong ke BELAKANG  [panah bawah]",
     "kiri": "Dorong ke KIRI  [panah kiri]", "kanan": "Dorong ke KANAN  [panah kanan]"}
KEY = {"depan": "ArrowUp", "belakang": "ArrowDown", "kiri": "ArrowLeft", "kanan": "ArrowRight"}
S_FORCE, S_DUR, S_CAM = "Gaya dorong (N)  [ - / = ]", "Lama dorongan (s)", "Kamera ikut robot (0/1)"
B_RESET, B_QUIT = "Ulang  [R]", "Keluar  [Q]"


class PushTracker:
    """Mengukur waktu dari awal dorongan sampai robot seimbang lagi (terus-menerus selama HOLD_S)."""

    def __init__(self):
        self.active = None

    def start(self, t, force_n, name, dur, s):
        self.active = dict(t0=t, F=force_n, name=name, dur=dur, x0=s["x"], y0=s["y"], tilt=0.0, disp=0.0,
                           hold_from=None)

    def update(self, t, s):
        """Mengembalikan teks hasil bila pengukuran selesai."""
        a = self.active
        if a is None:
            return None
        a["tilt"] = max(a["tilt"], s["tilt"])
        a["disp"] = max(a["disp"], float(np.hypot(s["x"] - a["x0"], s["y"] - a["y0"])))
        if s["tilt"] > np.radians(FALL_DEG):
            self.active = None
            return (f"Terhadap dorongan {a['F']:.0f} N ke {a['name']} ({a['dur']:.2f} s) robot JATUH", None, a)
        if t < a["t0"] + a["dur"]:
            return None
        if balanced(s):
            if a["hold_from"] is None:
                a["hold_from"] = t
            if t - a["hold_from"] >= HOLD_S:
                self.active = None
                t_rec = a["hold_from"] - a["t0"]
                return (f"Terhadap dorongan {a['F']:.0f} N ke {a['name']} ({a['dur']:.2f} s) robot seimbang lagi dalam "
                        f"{t_rec:.2f} s  (miring maks {np.degrees(a['tilt']):.1f} deg, bergeser {a['disp']:.2f} m)",
                        t_rec, a)
        else:
            a["hold_from"] = None
        return None


def push_force(world, force_n, name):
    psi = world.heading() + DIRS[name]
    return force_n * np.array([np.cos(psi), np.sin(psi), 0.0])


def batch(policy, make, forces, dur, trials):
    world = make()
    rng = np.random.default_rng(0)
    print(f"\nDorongan selama {dur:.2f} s pada badan (0.45 m di atas poros arm), simulator Drake, {trials} ulangan per arah")
    print(f"{'gaya (N)':>9s} | " + " | ".join(f"{n:^22s}" for n in DIRS))
    rows = []
    for F in forces:
        cells = []
        for name in DIRS:
            ts, ok = [], 0
            for k in range(trials):
                world.reset(pitch=np.radians(rng.uniform(-2, 2)))
                tr = PushTracker()
                t_push = 2.0 + rng.uniform(0, 0.5)
                res, force = None, None
                while world.t < t_push + 8.0:
                    t = world.t
                    if tr.active is None and force is None and t >= t_push:
                        force = push_force(world, F, name)
                        tr.start(t, F, name, dur, world.state())
                    push = force if (tr.active is not None and t < tr.active["t0"] + dur) else None
                    s = world.step(policy, (0.0, 0.0), push)
                    out = tr.update(world.t, s)
                    if out is not None:
                        res = out; break
                if res is not None and res[1] is not None:
                    ok += 1; ts.append(res[1])
            cells.append(f"{ok}/{trials}" + (f"  t = {np.mean(ts):.2f} s" if ts else "  jatuh"))
            rows.append((F, name, ok, trials, float(np.mean(ts)) if ts else float("nan")))
        print(f"{F:9.0f} | " + " | ".join(f"{c:^22s}" for c in cells), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    E.add_common_args(ap)
    ap.add_argument("--force", type=float, default=40.0, help="gaya dorong awal (N)")
    ap.add_argument("--batch", action="store_true", help="tanpa Meshcat: tabel gaya dorong -> waktu pulih")
    ap.add_argument("--forces", type=float, nargs="+", default=[20, 40, 60, 80, 100, 120, 140])
    ap.add_argument("--duration", type=float, default=0.15)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--demo", action="store_true", help="dorongan otomatis terjadwal (tanpa keyboard)")
    ap.add_argument("--headless", action="store_true", help="tanpa Meshcat dan tanpa jeda waktu-nyata (uji)")
    args = ap.parse_args()
    model, policy, cfg, make = E.setup(args)
    if args.batch:
        batch(policy, make, args.forces, args.duration, args.trials)
        return

    script = None
    if args.demo or args.headless:
        script = [(2.0, "click", B["depan"]), (6.0, "set", S_FORCE, 80.0), (6.5, "click", B["belakang"]),
                  (11.0, "click", B["kiri"]), (15.0, "set", S_FORCE, 120.0), (15.5, "click", B["depan"]),
                  (21.0, "click", B_QUIT)]
    mc = None if args.headless else I.open_meshcat(args.port)
    world = make(None, mc)
    c = I.Controls(mc, script)
    for name in DIRS:
        c.button(B[name], KEY[name])
    c.slider(S_FORCE, 5.0, 200.0, 5.0, args.force, "Minus", "Equal")
    c.slider(S_DUR, 0.05, 0.50, 0.05, args.duration)
    c.slider(S_CAM, 0.0, 1.0, 1.0, 1.0)
    c.button(B_RESET, "KeyR"); c.button(B_QUIT, "KeyQ")
    print("Kontrol" + __doc__.split("Kontrol")[1])
    st, pacer, tr = I.Status(enabled=not args.headless), I.Pacer(world.dt, realtime=not args.headless), PushTracker()
    force, t_wall, n_push, n_ok = None, 0.0, 0, 0
    while True:
        c.poll(t_wall)
        if c.clicks(B_QUIT):
            break
        if c.clicks(B_RESET):
            world.reset(); tr.active = None; force = None; I.show_push(mc, world, None)
            st.event("-- diulang dari posisi berdiri --")
        for name in DIRS:
            if c.clicks(B[name]) and tr.active is None:
                F, dur = c.get(S_FORCE), c.get(S_DUR)
                force = push_force(world, F, name)
                tr.start(world.t, F, name, dur, world.state()); n_push += 1
        pushing = tr.active is not None and world.t < tr.active["t0"] + tr.active["dur"]
        I.show_push(mc, world, force if pushing else None)
        s = world.step(policy, (0.0, 0.0), force if pushing else None)
        t_wall += world.dt
        out = tr.update(world.t, s)
        if out is not None:
            st.event(out[0]); n_ok += out[1] is not None
        if s["tilt"] > np.radians(FALL_DEG):
            if tr.active is None and out is None:
                st.event("robot JATUH")
            tr.active = None
            for _ in range(25):
                pacer.wait()
            world.reset(); force = None; I.show_push(mc, world, None)
            st.event("-- berdiri lagi --")
        if c.get(S_CAM) > 0.5:
            I.follow_camera(mc, s, offset=(0.4, -3.4, 1.0))
        st.show(t_wall, f"t {world.t:6.1f} s | gaya dorong {c.get(S_FORCE):5.0f} N | miring {np.degrees(s['tilt']):5.1f} deg | "
                        f"laju {s['v']:+.2f} m/s | torsi R/L {s['tau_R']:+5.1f}/{s['tau_L']:+5.1f} N m "
                        f"(RMS {world.tau_rms():.1f}, nominal {cfg['motor']['rated_torque']:.0f})")
        if script and c.script_done(t_wall):
            break
        pacer.wait()
    st.event(f"Selesai: {n_push} dorongan, {n_ok} kali robot seimbang lagi.")


if __name__ == "__main__":
    main()
