"""Dunia simulasi Drake untuk EVALUASI: robot yang sama (validation/drake_model.py) + medan + policy PPO.

Policy (dilatih di MuJoCo) menerima observasi 17-dim yang SAMA (shared/obs.py) dari IMU + encoder model Drake:
kemiringan badan dan giroskop dari IMU, sudut ayun arm dari encoder di pulley kecil (30T) pada base
(q_enc = 10/3 q_arm), dan putaran roda dari encoder motor. Keluarannya torsi kedua motor, dibatasi kurva
torsi-kecepatan motor asli, lalu diteruskan ke roda lewat belt 30T:90T (1:3).
"""
from __future__ import annotations

import numpy as np
from pydrake.common.value import Value
from pydrake.geometry import MeshcatVisualizer, MeshcatVisualizerParams
from pydrake.math import RigidTransform, RollPitchYaw, RotationMatrix
from pydrake.multibody.math import SpatialForce
from pydrake.multibody.plant import ExternallyAppliedSpatialForce
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder

from shared import obs as O
from shared.robot_spec import K_STATOR, R_ENC, SIDES, WHEEL_RADIUS

from . import drake_model as DM

RAMP_COLORS = [[0.36, 0.62, 0.45, 1], [0.33, 0.55, 0.75, 1], [0.85, 0.70, 0.30, 1], [0.85, 0.52, 0.28, 1],
               [0.78, 0.36, 0.36, 1], [0.60, 0.45, 0.72, 1]]


class DrakeWorld:
    """terrain: daftar dict, mis.
        {"kind": "stairs", "x0": 1.0, "n": 3, "rise": 0.05, "tread": 0.45}
        {"kind": "ramp", "x0": 3.0, "y": 2.2, "slope_deg": 10, "length": 2.5, "top_len": 2.0, "descend": True}
    """

    def __init__(self, motor: dict, terrain: list | None = None, meshcat=None, control_hz: float = 50.0,
                 time_step: float = 0.002, tyre_mu: float = 1.1, push_height: float = 0.45, scene=None):
        self.motor = motor
        self.terrain = terrain or []
        self.dt_phys = time_step
        self.n_sub = int(round(1.0 / (control_hz * time_step)))
        self.dt = self.n_sub * time_step
        self.push_height = push_height
        builder = DiagramBuilder()
        self.tyre_mu = float(tyre_mu)
        self.mode = 0.0                    # saklar mode memanjat (masukan policy ke-18); diatur oleh skrip evaluasi
        self.rob = rob = DM.add_robot(builder, time_step=time_step, tyre_mu=tyre_mu, visual=meshcat is not None,
                                      scene=scene)
        DM.add_ground(rob, mu=tyre_mu)
        for i, t in enumerate(self.terrain):
            if t["kind"] == "stairs":
                DM.add_stairs(rob, t["x0"], t["n"], t["rise"], t["tread"], landing=t.get("landing", 4.0),
                              y=t.get("y", 0.0), half_width=t.get("half_width", 0.9))
            elif t["kind"] == "ramp":
                t["height"] = DM.add_ramp(rob, f"ramp{i}", t["x0"], t["slope_deg"], t["length"],
                                          top_len=t.get("top_len", 2.0), y=t.get("y", 0.0),
                                          half_width=t.get("half_width", 0.9), descend=t.get("descend", True),
                                          rgba=RAMP_COLORS[i % len(RAMP_COLORS)])
        rob.plant.Finalize()
        self.plant = rob.plant
        self.meshcat = meshcat
        if meshcat is not None:
            meshcat.Delete()
            MeshcatVisualizer.AddToBuilder(builder, rob.scene_graph, meshcat,
                                           MeshcatVisualizerParams(publish_period=1.0 / 30.0))
        self.diagram = builder.Build()
        self.sim = Simulator(self.diagram)
        self.ctx = self.sim.get_mutable_context()
        self.pctx = self.plant.GetMyMutableContextFromRoot(self.ctx)
        self.force_port = self.plant.get_applied_spatial_force_input_port()
        self.J = rob.joints
        self._set_force(None)
        self.plant.get_actuation_input_port().FixValue(self.pctx, np.zeros(4))
        self.sim.Initialize()
        self.t_sim = 0.0
        self.reset()

    # ------------------------------------------------------------------ keadaan
    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, pitch: float = 0.0, ground_z: float = 0.0,
              arm: float | None = None):
        """Robot berdiri diam: poros roda di (x, y), ban di atas ground_z, badan miring `pitch`."""
        arm = self.rob.arm_neutral if arm is None else arm
        self.plant.SetPositions(self.pctx, np.zeros(self.plant.num_positions()) + self.plant.GetDefaultPositions() * 0)
        self.plant.SetVelocities(self.pctx, np.zeros(self.plant.num_velocities()))
        c, s = np.cos(pitch + arm), np.sin(pitch + arm)
        w = np.array([self.rob.w0[0] * c + self.rob.w0[1] * s, -self.rob.w0[0] * s + self.rob.w0[1] * c])
        p = [x - w[0] * np.cos(yaw), y - w[0] * np.sin(yaw), ground_z + WHEEL_RADIUS + 0.003 - w[1]]
        R = RotationMatrix(RollPitchYaw(0.0, pitch, yaw))
        self.plant.SetFreeBodyPose(self.pctx, self.rob.base, RigidTransform(R, p))
        for sd in SIDES:
            self.J["arm"][sd].set_angle(self.pctx, arm)
            self.J["stator"][sd].set_angle(self.pctx, -K_STATOR * arm)
            self.J["encoder"][sd].set_angle(self.pctx, R_ENC * arm)
            self.J["rotor"][sd].set_angle(self.pctx, 0.0)
            self.J["wheel"][sd].set_angle(self.pctx, 0.0)
        self._set_force(None)
        self.t = 0.0                                   # waktu episode (waktu simulator tidak pernah mundur)
        self.prev_action = np.zeros(2)
        self.cmd = np.zeros(2)
        self.yaw_ref = self.heading()
        self.tau_applied = np.zeros(2)
        self.tau_sq_sum, self.tau_n = 0.0, 0
        self.tau_peak = 0.0
        self.sim.ForcedPublish() if hasattr(self.sim, "ForcedPublish") else self.diagram.ForcedPublish(self.ctx)

    def _set_force(self, force):
        lst = []
        if force is not None:
            f = ExternallyAppliedSpatialForce()
            f.body_index = self.rob.base.index()
            f.p_BoBq_B = np.array([0.0, 0.0, self.push_height])
            f.F_Bq_W = SpatialForce(np.zeros(3), np.asarray(force, float))
            lst = [f]
        self.force_port.FixValue(self.pctx, Value[list[ExternallyAppliedSpatialForce]](lst))

    # ------------------------------------------------------------------ sensor
    def _base(self):
        return (self.plant.EvalBodyPoseInWorld(self.pctx, self.rob.base),
                self.plant.EvalBodySpatialVelocityInWorld(self.pctx, self.rob.base))

    def motor_speed(self) -> np.ndarray:
        """Kecepatan rotor terhadap stator (yang dibaca encoder motor)."""
        return np.array([self.J["rotor"][s].get_angular_rate(self.pctx)
                         - self.J["stator"][s].get_angular_rate(self.pctx) for s in SIDES])

    def sensors(self):
        X, V = self._base()
        R = X.rotation().matrix()
        up_b = O.up_in_body(R)
        gyro = R.T @ V.rotational()
        arm = np.array([self.J["encoder"][s].get_angle(self.pctx) for s in SIDES]) / R_ENC       # encoder pulley kecil
        arm_v = np.array([self.J["encoder"][s].get_angular_rate(self.pctx) for s in SIDES]) / R_ENC
        wheel_v = O.wheel_rate_from_encoders(self.motor_speed(), arm_v)
        return R, up_b, gyro, arm, arm_v, wheel_v, V.translational()

    def heading(self) -> float:
        return float(O.heading(self._base()[0].rotation().matrix()))

    def state(self) -> dict:
        """Besaran untuk pengukuran / tampilan (bukan masukan policy)."""
        R, up_b, gyro, arm, arm_v, wheel_v, v = self.sensors()
        psi = O.heading(R)
        pws = [self.plant.EvalBodyPoseInWorld(self.pctx, w).translation() for w in self.rob.wheels]
        pw = np.mean(pws, axis=0)
        return dict(t=self.t, x=float(pw[0]), y=float(pw[1]), z=float(pw[2] - WHEEL_RADIUS), yaw=float(psi),
                    z_min=float(min(p[2] for p in pws) - WHEEL_RADIUS),
                    pitch=float(O.pitch_from_up(up_b)), tilt=float(O.tilt_from_up(up_b)), pitch_rate=float(gyro[1]),
                    v=float(v[0] * np.cos(psi) + v[1] * np.sin(psi)), yaw_rate=float(gyro[2]),
                    arm=float(arm.mean()), arm_R=float(arm[0]), arm_L=float(arm[1]),
                    tau_R=float(self.tau_applied[0]), tau_L=float(self.tau_applied[1]),
                    v_ref=float(self.cmd[0]), w_ref=float(self.cmd[1]),
                    w_motor=float(np.abs(self.motor_speed()).max()), com_lead=self.com_lead(pw, psi))

    def com_lead(self, axle=None, psi=None) -> float:
        """Jarak mendatar pusat massa seluruh robot di depan poros roda, searah hadap (m)."""
        if axle is None:
            axle = np.mean([self.plant.EvalBodyPoseInWorld(self.pctx, w).translation() for w in self.rob.wheels], axis=0)
            psi = self.heading()
        com = self.plant.CalcCenterOfMassPositionInWorld(self.pctx)
        return float((com[0] - axle[0]) * np.cos(psi) + (com[1] - axle[1]) * np.sin(psi))

    def tau_rms(self) -> float:
        return float(np.sqrt(self.tau_sq_sum / max(self.tau_n, 1)))

    # ------------------------------------------------------------------ motor
    def _limit(self, tau_cmd):
        mo = self.motor
        st = mo["stall_torque"]
        tau = np.clip(tau_cmd, -st, st)
        if mo.get("torque_speed_curve", True):
            w0, wc = mo["no_load_speed"], mo.get("corner_speed", 0.0)
            w = self.motor_speed()
            span = max(w0 - wc, 1e-6)
            tau = np.clip(tau, -st * np.clip((w0 + w) / span, 0, 1), st * np.clip((w0 - w) / span, 0, 1))
        return tau

    # ------------------------------------------------------------------ satu langkah kontrol (50 Hz)
    def step(self, policy, cmd=(0.0, 0.0), push=None) -> dict:
        """cmd = (v_ref, w_ref) yang diinginkan; push = gaya dunia [fx, fy, fz] (N) selama langkah ini atau None."""
        self.cmd[:] = cmd
        R, up_b, gyro, arm, arm_v, wheel_v, _ = self.sensors()
        obs = O.build_obs(up_b, gyro, arm, arm_v, wheel_v, self.prev_action, self.cmd,
                          O.wrap(O.heading(R) - self.yaw_ref), self.mode, self.rob.com_coef)
        a = np.clip(np.asarray(policy(obs), float), -1.0, 1.0)
        tau_cmd = a * self.motor["stall_torque"]
        self._set_force(push)
        tau_sum = np.zeros(2)
        port = self.plant.get_actuation_input_port()
        for _ in range(self.n_sub):
            tau = self._limit(tau_cmd)
            port.FixValue(self.pctx, [tau[0], -tau[0], tau[1], -tau[1]])      # +tau rotor, -tau stator
            self.t_sim += self.dt_phys
            self.sim.AdvanceTo(self.t_sim)
            tau_sum += tau
        self.tau_applied = tau_sum / self.n_sub
        self.tau_sq_sum += float(np.mean(self.tau_applied ** 2)); self.tau_n += 1
        self.tau_peak = max(self.tau_peak, float(np.abs(self.tau_applied).max()))
        self.prev_action = a
        self.t += self.dt
        psi = self.heading()
        err = O.wrap(self.yaw_ref + self.cmd[1] * self.dt - psi)
        self.yaw_ref = O.wrap(psi + float(np.clip(err, -O.YAW_ERR_MAX, O.YAW_ERR_MAX)))
        return self.state()

    def transmission_residuals(self) -> dict:
        """Sisa (galat) hubungan pulley pada keadaan saat ini - harus ~0."""
        out = {}
        for s in SIDES:
            qa, qs = self.J["arm"][s].get_angle(self.pctx), self.J["stator"][s].get_angle(self.pctx)
            qr, qw = self.J["rotor"][s].get_angle(self.pctx), self.J["wheel"][s].get_angle(self.pctx)
            out[f"stator_{s}"] = qs + K_STATOR * qa
            out[f"roda_{s}"] = 3.0 * qw - qr
            out[f"encoder_{s}"] = self.J["encoder"][s].get_angle(self.pctx) - R_ENC * qa
        return out


def world_from_cfg(cfg: dict, terrain: list | None = None, meshcat=None, mu: float | None = None,
                   payload_height: float | None = None) -> DrakeWorld:
    """DrakeWorld dengan model massa, motor dan gesekan ban yang sama dengan konfigurasi training."""
    from shared.scene import scene_config_from
    kw = {} if payload_height is None else {"payload_height": float(payload_height)}
    mu = float(np.mean(cfg["domain_randomization"]["tyre_friction"])) if mu is None else float(mu)
    sc = scene_config_from(cfg, **kw)
    w = DrakeWorld(cfg["motor"], terrain, meshcat=meshcat, control_hz=cfg["sim"]["control_hz"],
                   time_step=cfg["sim"]["timestep"], tyre_mu=mu, push_height=cfg["push"]["point_height"], scene=sc)
    w.payload_height = sc.payload_height
    return w


def balanced(s: dict, tilt_deg: float = 5.0, rate: float = 0.5, speed: float = 0.25) -> bool:
    return (s["tilt"] < np.radians(tilt_deg) and abs(s["pitch_rate"]) < rate and abs(s["v"] - s["v_ref"]) < speed)
