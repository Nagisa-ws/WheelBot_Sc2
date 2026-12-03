"""Env dasar (Gymnasium) robot roda-dua planetary-wheel di MuJoCo. PPO murni: aksi = torsi kedua motor.

  aksi   a in [-1, 1]^2  ->  tau_motor = a * stall_torque   (motor_R, motor_L; torsi antara rotor dan stator)
  obs    17-dim dari IMU + encoder (shared/obs.py)
  fisika 500 Hz, policy 50 Hz. Belt/pulley = equality constraint di robot.xml (tidak diubah).

Kelas turunan (Mission1, Mission2) mengisi: _episode_setup, _update_command, _task_reward, _task_terminated,
_episode_success, _episode_info.
"""
from __future__ import annotations

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from . import obs as O
from .robot_spec import K_STATOR, R_ENC, R_WHEEL, SIDES, WHEEL_RADIUS, Names
from .scene import load_scene, scene_config_from
from .terrain import Terrain


def _ry(v, a):
    """Putar vektor (x, z) sebesar a terhadap sumbu +Y."""
    c, s = np.cos(a), np.sin(a)
    return np.array([v[0] * c + v[1] * s, -v[0] * s + v[1] * c])


def _angle_y(a, b):
    """Sudut terhadap +Y yang memutar (x, z) a menjadi searah b."""
    return float(np.arctan2(a[1] * b[0] - a[0] * b[1], a[0] * b[0] + a[1] * b[1]))


class WheelbotEnv(gym.Env):
    metadata = {"render_modes": []}
    mission = "base"

    # ------------------------------------------------------------------ init
    def __init__(self, cfg: dict, level: int | None = None, eval_mode: bool = False, seed: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.eval_mode = eval_mode
        sc = cfg["sim"]
        self.m = load_scene(scene_config_from(cfg))
        self.d = mujoco.MjData(self.m)
        self.dt_phys = float(self.m.opt.timestep)
        self.n_sub = int(round(1.0 / (sc["control_hz"] * self.dt_phys)))
        self.dt = self.n_sub * self.dt_phys
        self.max_steps = int(round(sc["max_episode_s"] / self.dt))
        self.np_random = np.random.default_rng(seed)

        m = self.m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)

        def adr(name):
            j = jid(name)
            return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

        self.j = {k: [adr(f"{k}_{s}") for s in SIDES] for k in ("arm", "stator", "motor", "wheel", "encoder",
                                                               "limiterup", "limiter_slide")}
        self.qa = {k: np.array([a[0] for a in v]) for k, v in self.j.items()}
        self.va = {k: np.array([a[1] for a in v]) for k, v in self.j.items()}
        self.base_id = bid(Names.base)
        self.payload_id = bid("payload")              # -1 bila tidak ada massa tambahan
        from .com_model import fit_com_model
        self.com_model = fit_com_model(self.m)        # persamaan titik berat robot ini (nominal)
        self.wheel_ids = [bid(Names.wheel(s)) for s in SIDES]
        self.tyre_geoms = [gid(Names.tyre(s)) for s in SIDES]
        self.col_geoms = {g for g in range(m.ngeom)
                          if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("col_")}
        s_adr = lambda n: int(m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)])
        self.s_quat, self.s_gyro = s_adr("body_quat"), s_adr("body_gyro")
        self.act_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{s}") for s in SIDES]

        # geometri untuk menyusun pose awal yang konsisten dengan semua constraint
        self.geo = []
        for s in SIDES:
            arm_b = m.body_pos[bid(Names.arm(s))]
            w = m.body_pos[bid(Names.wheel(s))]
            p1 = m.site_pos[sid(f"limiter_pin_arm_{s}")]
            p2 = m.body_pos[bid(f"limiterup_{s}")]
            rod = m.site_pos[sid(f"limiter_pin_rod_{s}")]
            self.geo.append(dict(A=arm_b[[0, 2]].copy(), w0=w[[0, 2]].copy(), p1=p1[[0, 2]].copy(),
                                 P2=p2[[0, 2]].copy(), rod=rod[[0, 2]].copy()))
        self.w0 = np.mean([g["w0"] for g in self.geo], axis=0)             # poros roda relatif sumbu A (kerangka arm)
        self.arm_range = np.array([m.jnt_range[jid(f"arm_{s}")] for s in SIDES])
        self.arm_neutral = float(np.arctan2(self.w0[0], self.w0[1]) * -1.0)   # A tepat di bawah poros roda

        # nilai nominal untuk domain randomization
        self.nom = dict(body_mass=m.body_mass.copy(), body_inertia=m.body_inertia.copy(), body_pos=m.body_pos.copy(),
                        dof_damping=m.dof_damping.copy(), geom_friction=m.geom_friction.copy())
        for g in range(m.ngeom):                    # gesekan kontak = maksimum kedua geom -> lantai dibuat rendah
            if g not in self.tyre_geoms and g not in self.col_geoms:
                m.geom_friction[g, 0] = 0.3
        self.nom["geom_friction"] = m.geom_friction.copy()

        self.terrain = Terrain(m, cfg["scene"]["n_stairs"])
        self.stall = float(cfg["motor"]["stall_torque"])
        self.rated = float(cfg["motor"].get("rated_torque", 2.0))
        self.w0_motor = float(cfg["motor"]["no_load_speed"])
        self.wc_motor = float(cfg["motor"].get("corner_speed", 0.0))
        self._curve = bool(cfg["motor"]["torque_speed_curve"])
        self._va_motor = [int(v) for v in self.va["motor"]]
        # kurikulum per JALUR (mis. tangga, tanjakan, datar): tiap jalur punya daftar level dan naik sendiri-sendiri
        self.tracks = cfg.get("curriculum", {}).get("tracks", {"utama": {"levels": [{}]}})
        self.track_names = list(self.tracks)
        self.track_level = {k: int(v.get("start_level", 0)) for k, v in self.tracks.items()}
        if isinstance(level, dict):
            self.track_level.update({k: int(v) for k, v in level.items()})
        self.track = self.track_names[0]

        self.action_space = gym.spaces.Box(-1.0, 1.0, (O.ACT_DIM,), np.float32)
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (O.OBS_DIM,), np.float32)

        self.record = False
        self.trace: list[dict] = []
        self.ep_level = 0
        self.options = {}
        self.mode = 0.0
        self._reset_buffers()

    # ------------------------------------------------------------------ kurikulum
    def track_cfg(self, track: str) -> dict:
        lv = self.tracks[track]["levels"]
        return lv[min(self.track_level[track], len(lv) - 1)]

    @property
    def lv(self) -> dict:
        """Konfigurasi level jalur yang dipakai episode ini."""
        return self.track_cfg(self.track)

    def set_track_level(self, track: str, level: int):
        self.track_level[track] = int(np.clip(level, 0, len(self.tracks[track]["levels"]) - 1))

    def default_mode(self) -> float:
        """Saklar mode memanjat untuk episode ini (0 = jalan biasa). Tahap 2 menyalakannya di tangga dan tanjakan."""
        return 0.0

    def pick_track(self) -> str:
        """Memilih jalur episode menurut `share` (atau options['track'])."""
        if self.options.get("track"):
            return self.options["track"]
        w = np.array([float(self.tracks[k].get("share", 1.0)) for k in self.track_names])
        return self.track_names[int(self.np_random.choice(len(w), p=w / w.sum()))]

    # ------------------------------------------------------------------ util keadaan
    def _reset_buffers(self):
        self.prev_action = np.zeros(2)
        self.last_tau = np.zeros(2)          # torsi yang benar-benar diberikan (setelah batas motor)
        self.tau_applied = np.zeros(2)
        self.cmd = np.zeros(2)
        self.yaw_ref = 0.0
        self.step_count = 0
        self.t = 0.0
        self.pushes: list[dict] = []
        self.motor_gain = 1.0
        self.latency = 0
        self.fell = False
        self.was_upright = False
        self._push_on = False
        win = max(1, int(round(self.cfg["success"]["window_s"] / self.dt))) if hasattr(self, "dt") else 1
        self.tilt_hist = deque(maxlen=win)
        self.speed_hist = deque(maxlen=win)
        self.ep = {}

    @property
    def R(self) -> np.ndarray:
        return O.rot_from_quat(self.d.qpos[3:7])

    def total_mass(self) -> float:
        return float(self.m.body_mass.sum())

    def wheel_x(self) -> float:
        return float(np.mean([self.d.xpos[b][0] for b in self.wheel_ids]))

    def wheel_bottom_z(self) -> float:
        return float(np.mean([self.d.xpos[b][2] for b in self.wheel_ids]) - WHEEL_RADIUS)

    def wheel_bottom_each(self) -> np.ndarray:
        """Tinggi titik terbawah tiap ban (kanan, kiri)."""
        return np.array([self.d.xpos[b][2] for b in self.wheel_ids]) - WHEEL_RADIUS

    def forward_speed(self) -> float:
        """Kecepatan maju sepanjang lintasan (m/s): proyeksi kecepatan base pada arah hadap (+ kemiringan medan)."""
        psi = O.heading(self.R)
        v = self.d.qvel[0:3]
        vh = v[0] * np.cos(psi) + v[1] * np.sin(psi)
        if self.terrain.mode == "hfield":
            sl = np.arctan(np.tan(self.terrain.slope_at(self.wheel_x())) * np.cos(psi))   # kemiringan searah hadap
            return float(vh * np.cos(sl) + v[2] * np.sin(sl))
        return float(vh)

    def com_lead(self) -> float:
        """Jarak mendatar pusat massa SELURUH robot di depan poros roda, searah hadap (m)."""
        psi = O.heading(self.R)
        com = self.d.subtree_com[self.base_id]
        ax = np.mean([self.d.xpos[b] for b in self.wheel_ids], axis=0)
        return float((com[0] - ax[0]) * np.cos(psi) + (com[1] - ax[1]) * np.sin(psi))

    def schedule_pushes(self, fmin: float, fmax: float, psi: float):
        """Jadwal dorongan acak untuk satu episode: besar, arah (depan/belakang/samping), saat dan lamanya."""
        pc, rng = self.cfg["push"], self.np_random
        T = self.max_steps * self.dt
        n = int(rng.integers(1, pc["max_events"] + 1))
        out = []
        for t0 in np.sort(rng.uniform(pc["t_first"], max(T - pc["t_margin_end"], pc["t_first"] + 0.1), n)):
            f = rng.uniform(fmin, fmax)
            if rng.random() < pc["p_lateral"]:                         # dorongan dari samping
                ang = rng.choice([-1.0, 1.0]) * np.pi / 2 + rng.uniform(-0.3, 0.3)
                f *= pc["lateral_scale"]
            else:                                                      # dorongan depan / belakang
                ang = rng.choice([0.0, np.pi]) + rng.uniform(-0.25, 0.25)
            out.append(dict(t0=float(t0), dur=float(rng.uniform(*pc["duration"])),
                            force=f * np.array([np.cos(psi + ang), np.sin(psi + ang), 0.0])))
        return out

    def arm_angles(self) -> np.ndarray:
        return self.d.qpos[self.qa["arm"]].copy()

    def body_contact(self) -> int:
        n = 0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self.col_geoms or c.geom2 in self.col_geoms:
                n += 1
        return n

    # ------------------------------------------------------------------ pose awal
    def set_pose(self, x_wheel: float, ground_z: float, pitch: float, arm: float, yaw: float = 0.0,
                 clearance: float = 0.002):
        """Menaruh robot: poros roda di x_wheel, ban menyentuh ground_z, badan condong `pitch`, arm bersudut `arm`.
        Semua sendi diisi konsisten dengan belt dan batang limiter."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        w = _ry(self.w0, pitch + arm)                       # poros roda relatif A (dunia, yaw = 0)
        ax = x_wheel - w[0] * np.cos(yaw)
        ay = -w[0] * np.sin(yaw)
        az = ground_z + WHEEL_RADIUS + clearance - w[1]
        d.qpos[0:3] = [ax, ay, az]
        qy = np.array([np.cos(pitch / 2), 0, np.sin(pitch / 2), 0])
        qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        q = np.zeros(4); mujoco.mju_mulQuat(q, qz, qy)
        d.qpos[3:7] = q
        for i in range(2):
            g = self.geo[i]
            d.qpos[self.qa["arm"][i]] = arm
            d.qpos[self.qa["stator"][i]] = -K_STATOR * arm
            d.qpos[self.qa["encoder"][i]] = R_ENC * arm
            d.qpos[self.qa["wheel"][i]] = 0.0
            d.qpos[self.qa["motor"][i]] = K_STATOR * arm          # 3 q_wheel - q_stator - q_motor = 0
            v = g["A"] + _ry(g["p1"], arm) - g["P2"]              # pin arm relatif pin badan (kerangka base)
            d0 = float(np.linalg.norm(g["rod"]))
            d.qpos[self.qa["limiterup"][i]] = _angle_y(g["rod"] / d0, v)
            d.qpos[self.qa["limiter_slide"][i]] = float(np.linalg.norm(v)) - d0
        mujoco.mj_forward(m, d)
        for _ in range(4):                                   # angkat bila ada yang menembus medan
            pen = min([d.contact[i].dist for i in range(d.ncon)], default=0.0)
            if pen >= -1e-4:
                break
            d.qpos[2] += -pen + 1e-3
            mujoco.mj_forward(m, d)

    def settle(self, seconds: float):
        """Simulasi tanpa torsi (robot dibiarkan rebah/diam) -- tidak dihitung sebagai langkah episode."""
        self.d.ctrl[:] = 0.0
        for _ in range(int(round(seconds / self.dt_phys))):
            mujoco.mj_step(self.m, self.d)

    # ------------------------------------------------------------------ domain randomization
    def _randomize(self):
        m = self.m
        dr = self.cfg["domain_randomization"]
        m.body_mass[:] = self.nom["body_mass"]; m.body_inertia[:] = self.nom["body_inertia"]
        m.dof_damping[:] = self.nom["dof_damping"]; m.geom_friction[:] = self.nom["geom_friction"]
        m.body_pos[:] = self.nom["body_pos"]
        self.motor_gain = 1.0
        self.latency = 0
        if dr["enabled"] and not self.eval_mode:
            rng = self.np_random
            mu = rng.uniform(*dr["tyre_friction"])
            s = rng.uniform(*dr["body_mass_scale"])
            m.body_mass[self.base_id] *= s; m.body_inertia[self.base_id] *= s
            m.dof_damping[6:] = self.nom["dof_damping"][6:] * rng.uniform(*dr["joint_damping_scale"])
            self.motor_gain = rng.uniform(*dr["motor_gain"])
            lo, hi = self.cfg["motor"]["latency_substeps"]
            self.latency = int(rng.integers(lo, hi + 1))
            if self.payload_id >= 0 and dr.get("payload_height"):       # tinggi massa tambahan diacak
                m.body_pos[self.payload_id][2] = rng.uniform(*dr["payload_height"])
        else:
            mu = float(np.mean(dr["tyre_friction"]))
        self.tyre_mu = float(mu)
        for g in self.tyre_geoms:
            m.geom_friction[g, 0] = mu
        mujoco.mj_setConst(m, self.d)

    def set_tyre_friction(self, mu: float):
        self.tyre_mu = float(mu)
        for g in self.tyre_geoms:
            self.m.geom_friction[g, 0] = mu

    # ------------------------------------------------------------------ hook misi
    def _episode_setup(self):
        self.terrain.set_flat()
        self.set_pose(0.0, 0.0, 0.0, self.arm_neutral)

    def _update_command(self):
        pass

    def _task_reward(self) -> tuple[float, dict]:
        return 0.0, {}

    def _task_terminated(self) -> bool:
        return False

    def _episode_success(self) -> bool:
        return self._tail_balanced()

    def _episode_info(self) -> dict:
        return {}

    # ------------------------------------------------------------------ observasi
    def _sensors(self, noise: bool):
        d = self.d
        R = O.rot_from_quat(d.sensordata[self.s_quat: self.s_quat + 4])
        up_b = O.up_in_body(R)
        gyro = d.sensordata[self.s_gyro: self.s_gyro + 3].copy()
        arm = O.arm_from_encoder(d.qpos[self.qa["encoder"]])
        arm_v = d.qvel[self.va["encoder"]] / R_ENC
        wheel_v = O.wheel_rate_from_encoders(d.qvel[self.va["motor"]], arm_v)
        yaw = O.heading(R)
        if noise:
            sn, rng = self.cfg["sensor_noise"], self.np_random
            up_b = up_b + rng.normal(0, sn["up_vector"], 3)
            gyro = gyro + rng.normal(0, sn["gyro"], 3)
            arm = arm + rng.normal(0, sn["arm_pos"], 2)
            arm_v = arm_v + rng.normal(0, sn["arm_vel"], 2)
            wheel_v = wheel_v + rng.normal(0, sn["wheel_vel"], 2)
            yaw = yaw + rng.normal(0, sn["yaw"])
        return up_b, gyro, arm, arm_v, wheel_v, yaw

    def _obs(self) -> np.ndarray:
        up_b, gyro, arm, arm_v, wheel_v, yaw = self._sensors(noise=not self.eval_mode)
        return O.build_obs(up_b, gyro, arm, arm_v, wheel_v, self.prev_action, self.cmd, O.wrap(yaw - self.yaw_ref),
                           self.mode, self.com_model["coef"])

    # ------------------------------------------------------------------ reset / step
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.options = options or {}
        self._reset_buffers()
        self._randomize()
        self.track = self.pick_track()
        self.ep_level = self.track_level[self.track]
        self.counts = True                 # episode ikut dihitung untuk kenaikan level jalurnya?
        self.mode = float(self.options.get("mode", self.default_mode()))   # saklar mode memanjat (masukan policy)
        self._episode_setup()
        mujoco.mj_forward(self.m, self.d)
        self.d.time = 0.0
        self.yaw_ref = O.heading(self.R)
        self.trace = []
        self._update_command()
        return self._obs(), {}

    def _motor_torque(self, tau_cmd) -> list:
        """Batas torsi-kecepatan motor (skalar murni, dipanggil 500 Hz).

        Daerah torsi-konstan sampai kecepatan sudut `corner_speed` (kecepatan nominal), lalu turun linear ke nol pada
        kecepatan tanpa beban:   tau_maks(w) = stall * clip((w0 - w) / (w0 - wc), 0, 1)   pada arah gerak.
        Mengerem (torsi melawan arah putar) selalu boleh sampai stall."""
        out = []
        qvel, st, w0, wc, curve = self.d.qvel, self.stall, self.w0_motor, self.wc_motor, self._curve
        span = max(w0 - wc, 1e-6)
        for i in (0, 1):
            tau = min(max(float(tau_cmd[i]) * self.motor_gain, -st), st)
            if curve:
                w = qvel[self._va_motor[i]]
                hi = st * min(max((w0 - w) / span, 0.0), 1.0)
                lo = -st * min(max((w0 + w) / span, 0.0), 1.0)
                tau = min(max(tau, lo), hi)
            out.append(tau)
        return out

    def _apply_pushes(self):
        d = self.d
        active = False
        for p in self.pushes:
            if p["t0"] <= self.t < p["t0"] + p["dur"]:
                if not active:
                    d.qfrc_applied[:] = 0.0
                active = True
                point = d.xpos[self.base_id] + self.R @ np.array([0.0, 0.0, self.cfg["push"]["point_height"]])
                mujoco.mj_applyFT(self.m, d, p["force"], np.zeros(3), point, self.base_id, d.qfrc_applied)
        if not active and self._push_on:
            d.qfrc_applied[:] = 0.0
        self._push_on = active

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tau_new = a * self.stall
        t0, t1 = 0.0, 0.0
        ctrl, a0, a1 = self.d.ctrl, self.act_ids[0], self.act_ids[1]
        has_push = bool(self.pushes) or self._push_on
        for k in range(self.n_sub):
            tau = self._motor_torque(self.last_tau if k < self.latency else tau_new)
            ctrl[a0] = tau[0]; ctrl[a1] = tau[1]
            if has_push:
                self._apply_pushes()
            mujoco.mj_step(self.m, self.d)
            self.t += self.dt_phys
            t0 += tau[0]; t1 += tau[1]
        tau_sum = np.array([t0, t1])
        self.last_tau = tau_new
        self.tau_applied = tau_sum / self.n_sub
        self.step_count += 1
        # arah hadap acuan = integral perintah laju belok; dibatasi agar tidak "lari" jauh dari arah sebenarnya
        psi = O.heading(self.R)
        err = O.wrap(self.yaw_ref + self.cmd[1] * self.dt - psi)
        self.yaw_ref = O.wrap(psi + float(np.clip(err, -O.YAW_ERR_MAX, O.YAW_ERR_MAX)))

        reward, terms = self._reward(a)
        self.prev_action = a.copy()
        self._update_command()

        up_b = O.up_in_body(self.R)
        tilt = O.tilt_from_up(up_b)
        v = self.forward_speed()
        self.tilt_hist.append(tilt); self.speed_hist.append(abs(v - self.cmd[0]))
        if tilt < np.radians(12.0):
            self.was_upright = True
        ft = self.cfg["termination"]["fall_tilt_deg"]
        terminated = False
        if not np.all(np.isfinite(self.d.qpos)) or abs(self.d.qpos[1]) > self.cfg["termination"]["y_limit"] + 5.0:
            terminated = True; self.fell = True
        if ft is not None and tilt > np.radians(ft):
            terminated = True; self.fell = True
        if abs(self.d.qpos[1]) > self.cfg["termination"]["y_limit"] and self.terrain.mode != "flat":
            terminated = True; self.fell = True
        if self._task_terminated():
            terminated = True
        if terminated and self.fell:
            reward -= self.cfg["reward"]["fall_penalty"]
        truncated = self.step_count >= self.max_steps and not terminated

        if self.record:
            self.trace.append(dict(t=self.t, x=self.wheel_x(), z=self.wheel_bottom_z(), pitch=O.pitch_from_up(up_b),
                                   tilt=tilt, v=v, arm=self.arm_angles().mean(), arm_R=self.arm_angles()[0],
                                   arm_L=self.arm_angles()[1], tau_R=self.tau_applied[0], tau_L=self.tau_applied[1],
                                   tau=self.tau_applied.mean(), a_R=a[0], a_L=a[1], v_ref=self.cmd[0],
                                   w_ref=self.cmd[1], yaw=O.heading(self.R), y=float(self.d.qpos[1]),
                                   pitch_rate=self.d.sensordata[self.s_gyro + 1], **terms))
        info = {}
        if terminated or truncated:
            info["ep"] = dict(success=bool(self._episode_success()), fell=bool(self.fell), track=self.track,
                              level=self.ep_level, counts=bool(self.counts), mode=self.mode, mu=self.tyre_mu,
                              length_s=self.t, tail_tilt_deg=float(np.degrees(np.mean(self.tilt_hist))),
                              **self._episode_info())
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ reward umum
    def _reward(self, a: np.ndarray) -> tuple[float, dict]:
        rw = self.cfg["reward"]
        up_b = O.up_in_body(self.R)
        tilt = O.tilt_from_up(up_b)
        gate = float(np.exp(-(tilt / np.radians(rw["gate_tilt_deg"])) ** 2))
        v = self.forward_speed()
        r_up = rw["w_upright"] * 0.5 * (1.0 + np.cos(tilt))
        r_v = rw["w_still"] * gate * float(np.exp(-((v - self.cmd[0]) / rw["sigma_v"]) ** 2))
        r_v -= rw["pen_speed_err"] * gate * min(abs(v - self.cmd[0]), 1.0)      # linear: tetap terasa saat galat besar
        yaw_err = O.wrap(O.heading(self.R) - self.yaw_ref)
        r_head = -rw["w_heading"] * gate * min(abs(yaw_err), 1.0)
        pr = self.d.sensordata[self.s_gyro + 1]
        p_rate = -rw["pen_pitch_rate"] * gate * float(min(pr * pr, 25.0))
        arm_err = self.arm_angles() - self.arm_neutral
        p_arm = -rw["pen_arm"] * gate * float(np.mean(arm_err ** 2))
        p_act = -rw["pen_action"] * float(np.mean(a ** 2))
        p_rate_a = -rw["pen_action_rate"] * float(np.mean((a - self.prev_action) ** 2))
        p_con = -rw["pen_body_contact"] * gate * float(min(self.body_contact(), 2))
        over = np.maximum(np.abs(self.tau_applied) - self.rated, 0.0) / max(self.stall - self.rated, 1e-6)
        p_heat = -rw.get("pen_over_rated", 0.0) * float(np.mean(over ** 2))
        r_task, task_terms = self._task_reward()
        total = r_up + r_v + r_head + p_rate + p_arm + p_act + p_rate_a + p_con + p_heat + rw["w_alive"] + r_task
        return total, dict(r_up=r_up, r_v=r_v, r_task=r_task, **task_terms)

    # ------------------------------------------------------------------ kriteria seimbang
    def _tail_balanced(self) -> bool:
        sc = self.cfg["success"]
        if len(self.tilt_hist) < self.tilt_hist.maxlen:
            return False
        return (np.mean(self.tilt_hist) < np.radians(sc["tilt_deg"])
                and np.mean(self.speed_hist) < sc["speed"] and not self.fell)

    def balanced_now(self, tilt_deg: float = 5.0, rate: float = 0.5, speed: float = 0.25) -> bool:
        """Keadaan seimbang sesaat (dipakai untuk mengukur waktu pemulihan)."""
        up_b = O.up_in_body(self.R)
        return (O.tilt_from_up(up_b) < np.radians(tilt_deg)
                and abs(self.d.sensordata[self.s_gyro + 1]) < rate
                and abs(self.forward_speed() - self.cmd[0]) < speed)
