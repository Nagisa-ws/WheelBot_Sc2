"""Simulasi MuJoCo untuk tangga (uji dan training koreksi): robot mulai berdiri di lantai, n anak tangga di depannya.

`step(aksi)` menerima aksi [-1, 1] kedua motor (dari KendaliHibrida). Fisika, model massa, motor dan sensor sama
dengan training PPO (shared/scene.py, shared/obs.py, shared/env_defaults.yaml).

BERHASIL = semua anak tangga dinaiki (kedua roda), diperintah berhenti, lalu diam seimbang 1 s, dan tidak jatuh sampai
episode habis. Operator memerintahkan maju 0,3-0,5 m/s; setelah roda melewati tepi anak tangga terakhir sejauh
`batas_berhenti`, perintah menjadi 0."""
from __future__ import annotations

import mujoco
import numpy as np

from shared import obs as O
from shared.com_model import fit_com_model
from shared.robot_spec import K_STATOR, R_ENC, SIDES, WHEEL_RADIUS
from shared.scene import load_scene, scene_config_from

from .pengendali import jarak_tepi

HALF_Z = 0.5


def _ry(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c])


def _angle_y(a, b):
    return float(np.arctan2(a[1] * b[0] - a[0] * b[1], a[0] * b[0] + a[1] * b[1]))


class RobotTangga:
    def __init__(self, cfg: dict, acak: bool = True, seed: int | None = None):
        self.cfg, self.acak = cfg, acak
        self.m = load_scene(scene_config_from(cfg))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.n_sub = int(round(1.0 / (cfg["sim"]["control_hz"] * m.opt.timestep)))
        self.dt = self.n_sub * float(m.opt.timestep)
        self.rng = np.random.default_rng(seed)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
        self.qa = {j: np.array([m.jnt_qposadr[jid(f"{j}_{s}")] for s in SIDES])
                   for j in ("arm", "stator", "motor", "wheel", "encoder", "limiterup", "limiter_slide")}
        self.va = {j: np.array([m.jnt_dofadr[jid(f"{j}_{s}")] for s in SIDES]) for j in ("motor", "encoder")}
        self.base_id = bid("base")
        self.wheel_ids = [bid(f"wheel_{s}") for s in SIDES]
        self.tyres = [gid(f"tyre_{s}") for s in SIDES]
        self.stairs = [gid(f"stair_{i}") for i in range(cfg["scene"]["n_stairs"])]
        sad = lambda n: int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)])
        self.s_quat, self.s_gyro = sad("body_quat"), sad("body_gyro")
        self.act = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{s}") for s in SIDES]
        self.com_model = fit_com_model(m)
        self.geo = []
        for s in SIDES:
            self.geo.append(dict(A=m.body_pos[bid(f"arm_{s}")][[0, 2]].copy(),
                                 w0=m.body_pos[bid(f"wheel_{s}")][[0, 2]].copy(),
                                 p1=m.site_pos[sid(f"limiter_pin_arm_{s}")][[0, 2]].copy(),
                                 P2=m.body_pos[bid(f"limiterup_{s}")][[0, 2]].copy(),
                                 rod=m.site_pos[sid(f"limiter_pin_rod_{s}")][[0, 2]].copy()))
        self.w0 = np.mean([g["w0"] for g in self.geo], axis=0)
        self.arm_neutral = float(-np.arctan2(self.w0[0], self.w0[1]))
        self.arm_stop = float(max(m.jnt_range[jid(f"arm_{s}")][0] for s in SIDES))
        col = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("col_")}
        for g in range(m.ngeom):          # gesekan kontak = maksimum kedua geom -> lantai dan tangga dibuat rendah
            if g not in self.tyres and g not in col:
                m.geom_friction[g, 0] = 0.3
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)      # balok tangga dipindah saat runtime
        m.geom_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain")][2] = -60.0    # heightfield tidak dipakai
        self.nom = dict(body_mass=m.body_mass.copy(), body_inertia=m.body_inertia.copy(),
                        dof_damping=m.dof_damping.copy())
        mo = cfg["motor"]
        self.stall, self.w_noload = float(mo["stall_torque"]), float(mo["no_load_speed"])

    # ------------------------------------------------------------------ keadaan
    @property
    def R(self):
        return O.rot_from_quat(self.d.qpos[3:7])

    def wheel_x(self):
        return float(np.mean([self.d.xpos[b][0] for b in self.wheel_ids]))

    def wheel_bottom_each(self):
        return np.array([self.d.xpos[b][2] for b in self.wheel_ids]) - WHEEL_RADIUS

    def forward_speed(self):
        psi = O.heading(self.R)
        v = self.d.qvel[0:3]
        return float(v[0] * np.cos(psi) + v[1] * np.sin(psi))

    # ------------------------------------------------------------------ episode
    def reset(self, mu: float, seed: int | None = None, n: int | None = None, tinggi: float | None = None,
              injakan: float | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, rng, cfg = self.m, self.rng, self.cfg
        t = cfg["tangga"]
        m.body_mass[:] = self.nom["body_mass"]; m.body_inertia[:] = self.nom["body_inertia"]
        m.dof_damping[:] = self.nom["dof_damping"]
        self.motor_gain, self.latency = 1.0, 0
        if self.acak:                                       # pengacakan seperti training
            dr = cfg["domain_randomization"]
            s = rng.uniform(*dr["body_mass_scale"])
            m.body_mass[self.base_id] *= s; m.body_inertia[self.base_id] *= s
            m.dof_damping[6:] = self.nom["dof_damping"][6:] * rng.uniform(*dr["joint_damping_scale"])
            self.motor_gain = float(rng.uniform(*dr["motor_gain"]))
            lo, hi = cfg["motor"]["latency_substeps"]
            self.latency = int(rng.integers(lo, hi + 1))
        self.mu = float(mu)
        for g in self.tyres:
            m.geom_friction[g, 0] = self.mu
        mujoco.mj_setConst(m, self.d)
        # tangga
        self.n = int(n if n is not None else t["jumlah"])
        self.rise = float(tinggi if tinggi is not None else t["tinggi"])
        self.tread = float(injakan if injakan is not None else rng.uniform(*t["lebar_injakan"]))
        self.x_first = jarak_tepi(self.rise) + float(rng.uniform(*t["jarak_awal"]))
        x_end = self.x_first + self.n * self.tread + 4.0
        for i, g in enumerate(self.stairs):
            if i < self.n:
                xa = self.x_first + i * self.tread
                m.geom_pos[g] = [0.5 * (xa + x_end), 0.0, (i + 1) * self.rise - HALF_Z]
                m.geom_size[g] = [0.5 * (x_end - xa), m.geom_size[g][1], HALF_Z]
            else:
                m.geom_pos[g] = [0.0, 0.0, -20.0]
                m.geom_size[g] = [0.1, m.geom_size[g][1], 0.1]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            m.geom_aabb[g] = [0, 0, 0, *m.geom_size[g]]
        self.x_last = self.x_first + (self.n - 1) * self.tread
        self.max_steps = int(round((cfg["sim"]["max_episode_s"] + cfg["sim"]["tambah_per_anak_tangga_s"] * (self.n - 1)) / self.dt))
        # robot berdiri diam di x = 0
        self.set_pose(0.0, 0.0, np.radians(rng.uniform(-4.0, 4.0)), self.arm_neutral + np.radians(rng.uniform(-8, 8)))
        self.v_target = float(rng.uniform(*t["kecepatan_perintah"]))
        self.last_tau = np.zeros(2); self.tau_applied = np.zeros(2); self.prev_action = np.zeros(2)
        self.cmd = np.zeros(2)
        self.t, self.step_count, self.fell = 0.0, 0, False
        self.steps_done, self.t_top, self.hold, self.succeeded, self.stop_cmd = 0, None, 0, False, False
        mujoco.mj_forward(m, self.d)
        self.d.time = 0.0
        self.yaw_ref = O.heading(self.R)
        self._update_command()

    def set_pose(self, x_wheel, ground_z, pitch, arm, clearance=0.002):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        w = _ry(self.w0, pitch + arm)
        d.qpos[0:3] = [x_wheel - w[0], 0.0, ground_z + WHEEL_RADIUS + clearance - w[1]]
        d.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
        for i in range(2):
            g = self.geo[i]
            d.qpos[self.qa["arm"][i]] = arm
            d.qpos[self.qa["stator"][i]] = -K_STATOR * arm
            d.qpos[self.qa["encoder"][i]] = R_ENC * arm
            d.qpos[self.qa["wheel"][i]] = 0.0
            d.qpos[self.qa["motor"][i]] = K_STATOR * arm
            v = g["A"] + _ry(g["p1"], arm) - g["P2"]
            d0 = float(np.linalg.norm(g["rod"]))
            d.qpos[self.qa["limiterup"][i]] = _angle_y(g["rod"] / d0, v)
            d.qpos[self.qa["limiter_slide"][i]] = float(np.linalg.norm(v)) - d0
        mujoco.mj_forward(m, d)
        for _ in range(4):
            pen = min([d.contact[i].dist for i in range(d.ncon)], default=0.0)
            if pen >= -1e-4:
                break
            d.qpos[2] += -pen + 1e-3
            mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------ sensor (19 masukan, saklar mode = 1)
    def observasi(self) -> np.ndarray:
        d = self.d
        R = O.rot_from_quat(d.sensordata[self.s_quat: self.s_quat + 4])
        up_b = O.up_in_body(R)
        gyro = d.sensordata[self.s_gyro: self.s_gyro + 3].copy()
        arm = O.arm_from_encoder(d.qpos[self.qa["encoder"]])
        arm_v = d.qvel[self.va["encoder"]] / R_ENC
        wheel_v = O.wheel_rate_from_encoders(d.qvel[self.va["motor"]], arm_v)
        yaw = O.heading(R)
        if self.acak:
            n, rng = self.cfg["sensor_noise"], self.rng
            up_b = up_b + rng.normal(0, n["up_vector"], 3)
            gyro = gyro + rng.normal(0, n["gyro"], 3)
            arm = arm + rng.normal(0, n["arm_pos"], 2)
            arm_v = arm_v + rng.normal(0, n["arm_vel"], 2)
            wheel_v = wheel_v + rng.normal(0, n["wheel_vel"], 2)
            yaw = yaw + rng.normal(0, n["yaw"])
        return O.build_obs(up_b, gyro, arm, arm_v, wheel_v, self.prev_action, self.cmd, O.wrap(yaw - self.yaw_ref),
                           1.0, self.com_model["coef"])

    # ------------------------------------------------------------------ langkah 0,02 s
    def _motor(self, tau_cmd):
        out = []
        for i in (0, 1):
            tau = min(max(float(tau_cmd[i]) * self.motor_gain, -self.stall), self.stall)
            w = self.d.qvel[self.va["motor"][i]]
            hi = self.stall * min(max((self.w_noload - w) / self.w_noload, 0.0), 1.0)
            lo = -self.stall * min(max((self.w_noload + w) / self.w_noload, 0.0), 1.0)
            out.append(min(max(tau, lo), hi))
        return out

    def step(self, aksi) -> tuple[bool, bool]:
        """aksi [-1, 1] kedua motor. Mengembalikan (selesai, jatuh)."""
        a = np.clip(np.asarray(aksi, float), -1.0, 1.0)
        tau_new = a * self.stall
        tsum = np.zeros(2)
        for k in range(self.n_sub):
            tq = self._motor(self.last_tau if k < self.latency else tau_new)
            self.d.ctrl[self.act[0]], self.d.ctrl[self.act[1]] = tq
            mujoco.mj_step(self.m, self.d)
            self.t += float(self.m.opt.timestep)
            tsum += tq
        self.last_tau, self.tau_applied = tau_new, tsum / self.n_sub
        self.step_count += 1
        psi = O.heading(self.R)
        err = O.wrap(self.yaw_ref + self.cmd[1] * self.dt - psi)
        self.yaw_ref = O.wrap(psi + float(np.clip(err, -O.YAW_ERR_MAX, O.YAW_ERR_MAX)))
        self._judge()
        self.prev_action = a.copy()
        self._update_command()
        tilt = O.tilt_from_up(O.up_in_body(self.R))
        if (not np.all(np.isfinite(self.d.qpos)) or tilt > np.radians(self.cfg["berhasil"]["jatuh_deg"])
                or abs(self.d.qpos[1]) > 1.0):
            self.fell = True
        return self.fell or self.step_count >= self.max_steps, self.fell

    def _update_command(self):
        t = self.cfg["tangga"]
        at_top = self.t_top is not None and self.wheel_x() > self.x_last + t["batas_berhenti"]
        dv = t["percepatan_perintah"] * self.dt
        self.cmd[0] += float(np.clip((0.0 if at_top else self.v_target) - self.cmd[0], -dv, dv))
        self.cmd[1] = 0.0
        self.stop_cmd = at_top

    def _judge(self):
        b = self.cfg["berhasil"]
        z, x = float(self.wheel_bottom_each().min()), self.wheel_x()       # KEDUA roda: yang lebih rendah
        while (self.steps_done < self.n and z + 0.012 >= (self.steps_done + 1) * self.rise
               and x > self.x_first + self.steps_done * self.tread):
            self.steps_done += 1
        if self.t_top is None and self.steps_done >= self.n:
            self.t_top = self.t
        if self.t_top is None:
            return
        still = (O.tilt_from_up(O.up_in_body(self.R)) < np.radians(b["miring_deg"])
                 and abs(self.d.sensordata[self.s_gyro + 1]) < b["laju_condong"]
                 and abs(self.forward_speed() - self.cmd[0]) < b["kecepatan"])
        self.hold = self.hold + 1 if (self.stop_cmd and still) else 0
        if self.hold * self.dt >= b["diam_s"]:
            self.succeeded = True

    @property
    def berhasil(self) -> bool:
        return self.succeeded and not self.fell
