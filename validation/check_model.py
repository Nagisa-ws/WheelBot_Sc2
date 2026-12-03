"""Cek kesamaan model MuJoCo (training) dan Drake (evaluasi) TANPA policy: torsi motor konstan yang sama diberikan
pada kedua simulator dari pose berdiri yang sama, lalu geraknya dibandingkan. Juga mencetak massa dan galat
hubungan pulley di Drake.

    python validation/check_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from Mission1.envs.seimbang_jalan_env import Mission1Env  # noqa: E402
from shared import obs as O  # noqa: E402
from shared.config import load_env_config  # noqa: E402
from shared.robot_spec import ROOT  # noqa: E402
from validation.drake_sim import world_from_cfg  # noqa: E402


def mujoco_run(env, a, seconds, pitch0_deg=0.0):
    env.reset(seed=0, options=dict(no_push=True, v_ref=0.0))
    env.set_pose(0.0, 0.0, np.radians(pitch0_deg), env.arm_neutral)
    mujoco.mj_forward(env.m, env.d)
    out = []
    for _ in range(int(round(seconds / env.dt))):
        env.step(a)
        out.append((np.degrees(O.pitch_from_up(O.up_in_body(env.R))), np.degrees(env.arm_angles().mean()), env.wheel_x()))
    return np.array(out)


def main():
    cfg = load_env_config(ROOT / "Mission1" / "configs" / "env_config.yaml", {"termination": {"fall_tilt_deg": None}})
    env = Mission1Env(cfg, eval_mode=True, seed=1)
    world = world_from_cfg(cfg)
    env.reset(seed=0, options=dict(no_push=True, v_ref=0.0))
    env.set_pose(0.0, 0.0, 0.0, env.arm_neutral)
    world.reset()
    print(f"pusat massa di depan poros roda pada pose awal: MuJoCo {env.com_lead() * 1000:+.1f} mm | "
          f"Drake {world.com_lead() * 1000:+.1f} mm")
    print(f"massa MuJoCo {env.total_mass():.3f} kg | massa Drake {world.rob.mass:.3f} kg "
          f"(batang limiter tidak dimodelkan sebagai benda di Drake)")
    T = 0.6
    for amp in (2.0, -2.0):
        a = np.array([amp, amp]) / cfg["motor"]["stall_torque"]
        mj = mujoco_run(env, a, T)
        band = max(np.abs(mujoco_run(env, a, T, dp)[:, 0] - mj[:, 0]).max() for dp in (-0.3, 0.3))
        world.reset()
        dk = []
        for _ in range(len(mj)):
            s = world.step(lambda o: a)
            dk.append((np.degrees(s["pitch"]), np.degrees(s["arm"]), s["x"]))
        dk = np.array(dk)
        e = np.abs(mj - dk).max(axis=0)
        print(f"torsi konstan {amp:+.0f} N m per motor selama {T} s: selisih maks Drake-MuJoCo sudut badan {e[0]:.1f} deg, "
              f"sudut arm {e[1]:.1f} deg, posisi roda {e[2] * 1000:.0f} mm  "
              f"(pembanding: MuJoCo sendiri dengan sudut awal digeser 0.3 deg berubah {band:.1f} deg)")
    res = max(abs(v) for v in world.transmission_residuals().values())
    print(f"galat hubungan pulley di Drake setelah gerak itu: {res:.1e} rad (harus ~0)")


if __name__ == "__main__":
    main()
