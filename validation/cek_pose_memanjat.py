"""Cek fisik TANPA policy: dari pose memanjat (ban di tepi anak tangga, arm dekat stopper, badan condong sampai pusat
massa ~90 % jarak ke tepi), apakah torsi motor TETAP sebesar 1,1 x torsi minimal sudah mengangkat kedua roda ke atas?

    python validation/cek_pose_memanjat.py
    python validation/cek_pose_memanjat.py --payload-height 0.95 --mu 1.2

Ini menguji syarat dari analisis supervisor pada model 3D kita (MuJoCo): pusat massa di atas tepi anak tangga dan
torsi tau = M g d / (2 N2). Robot tidak dikendalikan setelah roda naik, jadi ia jatuh sesudahnya -- yang dilihat hanya
apakah roda sampai di atas dan berapa torsi serta condong yang diperlukan."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from Mission2.envs.medan_env import Mission2Env, min_motor_torque, nosing_lead  # noqa: E402
from shared import obs as O  # noqa: E402
from shared.config import load_env_config  # noqa: E402
from shared.robot_spec import ROOT, WHEEL_RADIUS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--heights", type=float, nargs="+", default=[3, 6, 9, 12, 13, 14, 15])
    ap.add_argument("--payload-height", type=float, default=None)
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--gain", type=float, default=1.1, help="torsi = gain x torsi minimal")
    args = ap.parse_args()
    over = {"task": {"rsi_lead": [0.9, 0.9], "rsi_arm_margin_deg": [5, 5]}, "domain_randomization": {"enabled": False}}
    if args.payload_height is not None:
        over["model"] = {"payload": {"height": args.payload_height}}
    if args.mu is not None:
        over["domain_randomization"]["tyre_friction"] = [args.mu, args.mu]
    cfg = load_env_config(ROOT / "Mission2" / "configs" / "env_config.yaml", over)
    env = Mission2Env(cfg, seed=0)
    print(f"massa {env.total_mass():.2f} kg | gesekan ban {np.mean(cfg['domain_randomization']['tyre_friction']):.2f} | "
          f"massa tambahan {cfg['model']['payload']['mass']} kg pada {cfg['model']['payload']['height']} m")
    print(f"{'tinggi':>7s} {'d':>6s} {'gesek min':>9s} {'torsi min':>9s} {'torsi uji':>9s} {'condong':>8s} {'arm':>6s} | hasil")
    for h in args.heights:
        rise = h / 100.0
        env.reset(seed=0, options=dict(track="tangga", rise=rise, n_steps=1, rsi=True))
        pitch = np.degrees(O.pitch_from_up(O.up_in_body(env.R)))
        arm = np.degrees(env.arm_angles().mean())
        tmin = min_motor_torque(env.total_mass(), rise)
        tau = min(args.gain * tmin, env.stall)
        t_up = None
        for _ in range(150):                                    # 3 s torsi tetap
            env.step(np.full(2, tau / env.stall))
            if t_up is None and env.wheel_bottom_each().min() > rise - 0.012 and env.wheel_x() > env.x_first:
                t_up = env.t
            if env.fell:
                break
        d = nosing_lead(rise)
        print(f"{h:5.0f} cm {d * 1000:4.0f}mm {d / (WHEEL_RADIUS - rise):9.2f} {tmin:7.1f}Nm {tau:7.1f}Nm {pitch:6.1f}deg "
              f"{arm:5.0f}  | " + (f"kedua roda di atas setelah {t_up:.2f} s" if t_up else "roda TIDAK naik"))


if __name__ == "__main__":
    main()
