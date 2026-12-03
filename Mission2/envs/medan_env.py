"""Mission 2 (bagian PPO): MEDAN -- tanjakan 5-25 derajat dan anak tangga 3-15 cm.

Catatan: tangga di tugas akhir dinaiki oleh ATURAN dari persamaan (Mission2/memanjat). Jalur tangga di sini tetap
ada karena model PPO Mission 2 yang dipakai (tanjakan + seimbang setelah naik) dilatih dengan susunan ini.

Tiga jalur episode, masing-masing dengan level kurikulum sendiri (naik sendiri-sendiri):
  tangga    menaiki 1-3 anak tangga lalu diam seimbang di atas
  tanjakan  menaiki / menuruni tanjakan dengan kecepatan yang diperintahkan
  datar     jalan + dorongan seperti Tahap 1 (supaya kemampuan itu tidak hilang)

Saklar MODE MEMANJAT (masukan policy ke-18, diatur operator): 1 di jalur tangga dan tanjakan, 0 di jalur datar.
Dengan saklar itu policy bisa membedakan "roda tertahan anak tangga" dari "baru mulai jalan dari diam", sehingga
perilaku memanjat tidak merusak kemampuan jalan.

Hadiah jalur tangga (data simulator hanya dipakai untuk HADIAH; masukan policy tetap IMU + encoder):
  * kemajuan, kenaikan roda (roda yang lebih RENDAH, supaya kedua roda naik bersama), diam seimbang di atas;
  * penalti selisih tinggi kedua roda dan simpangan arah hadap (naik satu roda membuat robot berputar keluar jalur);
  * pusat massa: selama ban berada di tepi anak tangga, pusat massa seluruh robot dihadiahi bila berada tepat di atas
    tepi itu. Jarak tepi ke poros roda adalah d = sqrt(2 r h - h^2) saat ban mulai menempel dan mengecil ke nol
    seiring roda naik, sehingga robot tiba di atas dalam keadaan seimbang (aturan dari analisis supervisor).
Torsi minimal untuk naik, tau = M g d / (2 N2), tidak ditanam di hadiah: batas torsi sudah ditegakkan oleh model motor.
Nilainya dicatat per episode (tau_min) bersama torsi puncak yang benar-benar dipakai (tau_peak) untuk grafik."""
from __future__ import annotations

import numpy as np

from Mission1.envs.seimbang_jalan_env import Mission1Env
from shared import obs as O
from shared.robot_spec import GRAVITY, R_WHEEL, WHEEL_RADIUS
from shared.terrain import make_heightfield


def nosing_lead(h: float, r: float = WHEEL_RADIUS) -> float:
    """Jarak mendatar tepi anak tangga setinggi h dari poros roda saat ban menempel di tepi itu (m)."""
    h = float(np.clip(h, 0.0, r))
    return float(np.sqrt(max(2.0 * r * h - h * h, 0.0)))


def min_motor_torque(mass: float, h: float) -> float:
    """Torsi minimal per motor untuk mengangkat robot bermassa `mass` melewati tepi setinggi h (N m)."""
    return mass * GRAVITY * nosing_lead(h) / (2.0 * R_WHEEL)


class Mission2Env(Mission1Env):
    mission = "mission2"

    def default_mode(self) -> float:
        return 1.0 if self.track in ("tangga", "tanjakan") else 0.0      # operator menyalakan saklar di medan

    def _episode_setup(self):
        self._begin()
        self.stairs_ep = self.track == "tangga"
        if self.stairs_ep:
            self._setup_stairs()
        elif self.track == "tanjakan":
            self._setup_slope()
        else:
            self._setup_flat()

    # ================================================================== TANJAKAN
    def _setup_slope(self):
        """Tanjakan: jalan lurus naik (dari bawah) atau turun (dari dataran atas) dengan kecepatan v_ref."""
        lv, rng, opt, tk = self.lv, self.np_random, self.options, self.cfg["task"]
        angles = lv.get("slopes_deg", [5])
        if "slope_deg" in opt:
            slope = label = float(opt["slope_deg"])
        elif rng.random() < tk["p_newest"]:
            # sudut TERBARU: diambil dari rentang (sudut - newest_span, sudut] supaya peralihannya bertahap
            label = float(angles[-1])
            slope = label if rng.random() < 0.5 else float(rng.uniform(label - tk["newest_span"], label))
        else:
            slope = label = float(rng.choice(angles))
            self.counts = label == float(angles[-1])            # sudut lama = latihan ulang, tidak ikut dihitung
        self.direction = opt.get("direction") or ("turun" if rng.random() < tk["p_down"] else "naik")
        self.kind, self.slope_deg = f"tanjakan{label:.0f}", slope
        self.x_ramp, self.ramp_len = tk["x_ramp"], tk["ramp_len"]
        H = make_heightfield(self.terrain, rng, "slope", slope_deg=slope, x_start=self.x_ramp,
                             ramp_len=self.ramp_len, transition=float(rng.uniform(*tk["transition"])))
        self.terrain.set_heightfield(H)
        x_top = self.x_ramp + self.ramp_len
        if self.direction == "naik":
            self._start_pose(0.0, yaw=0.0)
            self.x_goal = x_top + tk["goal_margin"]
        else:
            self._start_pose(x_top + 1.2, yaw=np.pi)
            self.x_goal = self.x_ramp - tk["goal_margin"]
        self.cmd_fixed = (float(opt.get("v_ref", rng.uniform(*lv.get("v_slope", tk["v_slope"])))), 0.0)

    # ================================================================== TANGGA
    def _setup_stairs(self):
        lv, rng, opt, tk = self.lv, self.np_random, self.options, self.cfg["task"]
        self.kind, self.direction = "tangga", "naik"
        lo, hi = lv["rise"]
        if "rise" in opt:
            self.rise = float(opt["rise"])
        elif rng.random() < tk["p_rehearse"] and lo > tk["rise_min"] + 1e-6:
            self.rise = float(rng.uniform(tk["rise_min"], lo))   # tinggi level sebelumnya: latihan ulang
            self.counts = False                                  # ... tidak ikut menentukan kenaikan level
        else:
            self.rise = float(lo + (hi - lo) * np.sqrt(rng.random()))     # lebih sering dekat batas atas level
        n_lo, n_hi = lv["n_steps"]
        self.n_steps = int(opt.get("n_steps", n_lo if rng.random() < tk["p_single"]
                                   else rng.integers(n_lo, n_hi + 1)))
        self.tread = float(opt.get("tread", rng.uniform(*lv["tread"])))
        if "x0" in opt:
            self.x_first = float(opt["x0"])
        elif "x0_gap" in lv:                                     # jarak dari posisi ban menyentuh tepi anak tangga
            self.x_first = nosing_lead(self.rise) + float(rng.uniform(*lv["x0_gap"]))
        else:
            self.x_first = float(rng.uniform(*tk["x0_range"]))
        self.terrain.set_stairs(self.x_first, self.n_steps, self.rise, self.tread, landing=tk["landing"])
        if "mu" in opt or "mu" in lv:                            # gesekan ban level ini (kurikulum gesekan)
            self.set_tyre_friction(float(opt.get("mu", lv.get("mu"))))
        pose_level = lv.get("start") == "pose"                   # level yang tugasnya memang mulai dari pose memanjat
        self.rsi_lead = lv.get("rsi_lead", tk["rsi_lead"])
        self.rsi = bool(opt.get("rsi", (not self.eval_mode) and (pose_level or rng.random() < tk["p_rsi"])))
        if self.rsi:
            self._start_leaned()
            self.counts = bool(pose_level)                       # latihan ulang tidak ikut menentukan kenaikan level
        else:
            self._start_pose(0.0, yaw=0.0)
        self.v_target = float(opt.get("v_ref", rng.uniform(*lv["v_range"])))
        self.top_z = self.n_steps * self.rise
        self.x_last = self.x_first + (self.n_steps - 1) * self.tread         # dinding anak tangga terakhir
        self.x_stop = self.x_last + tk["stop_margin"]                        # setelah ini v_ref = 0
        self.t_contact = None          # pertama kali ban menyentuh dinding anak tangga
        self.t_top = None              # roda sampai di atas anak tangga terakhir
        self.t_balanced = None         # awal jendela diam-seimbang setelah di atas
        self.step_times = []           # waktu tiap anak tangga selesai didaki
        self.hold = 0
        self._hold_start = 0.0
        self.done_success = False
        self.succeeded = False
        self.stop_cmd = False
        self.prev_x = self.wheel_x()
        self.max_z = float(self.wheel_bottom_each().min())
        self.yaw0 = O.heading(self.R)
        # catatan untuk grafik: torsi, condong dan pusat massa selama memanjat
        self.tau_peak, self.tau_sq, self.tau_n = 0.0, 0.0, 0
        self.lead_max, self.tilt_max, self.arm_min = 0.0, 0.0, 0.0
        self.tau_min = min_motor_torque(self.total_mass(), self.rise)

    def _start_leaned(self):
        """Mulai SUDAH di depan anak tangga dalam pose memanjat: ban hampir menyentuh tepi, arm dekat stopper, badan
        condong sampai pusat massa berada 60-100 % jarak ke tepi anak tangga, diam. Hanya saat training.

        Tanpa ini PPO hampir tidak pernah mengalami pose itu (ia selalu menabrak anak tangga dengan torsi besar),
        sehingga tidak pernah belajar bahwa dari pose condong roda bisa naik dengan torsi sedang."""
        tk, rng = self.cfg["task"], self.np_random
        d0 = nosing_lead(self.rise)
        arm = float(self.arm_range[:, 0].max()) + np.radians(rng.uniform(*tk["rsi_arm_margin_deg"]))
        want = d0 * rng.uniform(*self.rsi_lead)
        x = self.x_first - d0 - 0.004
        lo, hi = 0.0, np.radians(65.0)
        for _ in range(12):                                      # condong badan yang memberi pusat massa `want`
            mid = 0.5 * (lo + hi)
            self.set_pose(x, 0.0, mid, arm)
            lo, hi = (mid, hi) if self.com_lead() < want else (lo, mid)
        self.set_pose(x, 0.0, 0.5 * (lo + hi), arm)

    def _riser_contact(self) -> bool:
        """Ban menyentuh dinding/tepi anak tangga (normal kontak punya komponen mendatar)."""
        d, tyres, stairs = self.d, self.tyre_geoms, self.terrain.stair_set
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 in stairs and c.geom2 in tyres) or (c.geom2 in stairs and c.geom1 in tyres):
                if abs(c.frame[0]) > 0.25:
                    return True
        return False

    def _update_command(self):
        if not self.stairs_ep:
            super()._update_command()
            if self.terrain.mode == "hfield":
                x = self.wheel_x()
                self.reached_end = x > self.x_goal if self.direction == "naik" else x < self.x_goal
            return
        tk = self.cfg["task"]
        at_top = self.t_top is not None and self.wheel_x() > self.x_stop
        goal = 0.0 if at_top else self.v_target
        dv = tk["cmd_accel"] * self.dt
        self.cmd[0] += float(np.clip(goal - self.cmd[0], -dv, dv))
        self.cmd[1] = 0.0
        self.stop_cmd = at_top

    def nosing_target(self) -> tuple[bool, float]:
        """(ban di zona tepi anak tangga berikutnya?, jarak tepi itu di depan poros roda)."""
        i = len(self.step_times)
        if i >= self.n_steps:
            return False, 0.0
        gap = self.x_first + i * self.tread - self.wheel_x()            # tepi anak tangga berikutnya - poros roda
        d0 = nosing_lead(self.rise)
        tk = self.cfg["task"]
        return (bool(-0.02 <= gap <= d0 + tk["com_zone"]),
                float(tk.get("com_target_frac", 1.0) * np.clip(gap, 0.0, d0)))

    def _task_reward(self):
        if not self.stairs_ep:
            return super()._task_reward()
        tk = self.cfg["task"]
        x = self.wheel_x()
        zs = self.wheel_bottom_each()
        z = float(zs.min())              # KEDUA roda harus naik: yang dihitung roda yang lebih rendah
        if self.t_contact is None and z < self.top_z - 0.005 and self._riser_contact():
            self.t_contact = self.t
        in_zone, target = self.nosing_target()
        lead = self.com_lead()
        # anak tangga yang sudah selesai didaki
        n_done = int(np.clip(np.floor((z + 0.012) / max(self.rise, 1e-6)), 0, self.n_steps))
        while len(self.step_times) < n_done and x > self.x_first + len(self.step_times) * self.tread:
            self.step_times.append(self.t)
        arrived = self.t_top is None and len(self.step_times) >= self.n_steps
        if arrived:
            self.t_top = self.t
        r = tk["w_alive"]
        if arrived:          # hadiah sekali saat tiba di atas, penuh bila pusat massa dekat poros dan tidak melaju kencang
            slow = 1.0 - min(max(self.forward_speed() - tk["arrive_v_ok"], 0.0) / 1.0, 1.0)
            r += tk.get("w_arrive", 0.0) * (1.0 - min(abs(lead) / tk["arrive_lead_ref"], 1.0)) * slow
        # naik dengan satu roda saja membuat robot berputar dan keluar jalur -> selisih tinggi roda dan simpangan arah
        # hadap dihukum (tanpa gerbang "tegak": justru berlaku saat badan condong)
        r -= tk["pen_uneven"] * min(abs(float(zs[0] - zs[1])) / tk["uneven_ref"], 1.0)
        r -= tk["pen_yaw"] * min(abs(O.wrap(O.heading(self.R) - self.yaw0)) / tk["yaw_ref"], 1.0)
        if self.t_top is None:                                   # maju ke arah tangga
            r += tk["w_progress"] * float(np.clip(x - self.prev_x, -0.02, 0.02)) / self.dt
            r -= tk["pen_not_top"]                               # tiap langkah yang belum di atas terasa rugi
            if in_zone:                                          # pusat massa di atas tepi anak tangga
                r += tk["w_com"] * (1.0 - min(abs(lead - target) / tk["com_span"], 1.0))
                # mengangkat roda TERLALU DINI: roda sudah lepas dari lantai padahal pusat massa masih jauh di belakang
                # tepi -> badan terdorong ke belakang, roda kehabisan dorongan di tengah jalan dan menggelinding turun
                frac = tk.get("com_target_frac", 1.0)
                if tk.get("pen_premature", 0.0) and 0.008 < z < 0.5 * self.rise \
                        and lead < tk["lift_min_frac"] * target / max(frac, 1e-6):
                    r -= tk["pen_premature"]
            if self.t_contact is not None:                       # catatan selama memanjat
                tau = float(np.abs(self.tau_applied).max())
                self.tau_peak = max(self.tau_peak, tau)
                self.tau_sq += float(np.mean(self.tau_applied ** 2)); self.tau_n += 1
                self.lead_max = max(self.lead_max, lead)
                self.tilt_max = max(self.tilt_max, float(np.arccos(np.clip(self.R[2, 2], -1.0, 1.0))))
                self.arm_min = min(self.arm_min, float(self.arm_angles().mean()))
        else:                                                    # berdiri di depan tangga bukan pilihan aman
            r += tk["w_top"]
            # tiba di atas harus SEIMBANG: pusat massa yang masih jauh di depan poros memaksa robot mengejar badannya
            # dan ia tidak bisa mengejar lebih cepat dari kecepatan maksimum motor
            r -= tk["pen_arrive_lead"] * min(abs(lead) / tk["com_span"], 1.0)
        # melaju jauh di atas kecepatan yang diperintahkan (tanpa gerbang "tegak": berlaku juga saat condong)
        r -= tk["pen_fast"] * max(self.forward_speed() - self.cmd[0] - tk["fast_margin"], 0.0)
        gain = max(z - self.max_z, 0.0)                          # kenaikan roda (hanya rekor baru yang dihitung)
        r += tk["w_climb"] * gain / tk["climb_ref"]
        self.max_z = max(self.max_z, z)
        if self.t_top is not None:
            if z < self.top_z - 0.5 * self.rise:                 # menggelinding turun lagi dari anak tangga terakhir
                r -= tk["w_fallback"]
            if self.stop_cmd:                                    # diperintah berhenti: hadiah untuk benar-benar diam
                r += tk["w_stop"] * float(np.exp(-(self.forward_speed() / tk["stop_sigma"]) ** 2))
            if self.stop_cmd and self.balanced_now(tk["hold_tilt_deg"], tk["hold_rate"], tk["hold_speed"]):
                if self.hold == 0:
                    self._hold_start = self.t
                self.hold += 1
                r += tk["w_hold"]
            else:
                self.hold = 0
            if self.hold * self.dt >= tk["hold_s"] and self.t_balanced is None:
                self.t_balanced = self._hold_start
                self.succeeded = True
                self.done_success = bool(tk.get("terminate_on_success", True))
                r += tk["success_bonus"]
        self.prev_x = x
        return r, dict(com_lead=lead, com_target=target if in_zone else float("nan"))

    # ================================================================== sukses / info
    def _task_terminated(self) -> bool:
        return self.done_success if self.stairs_ep else self.reached_end

    def _episode_success(self) -> bool:
        if self.stairs_ep:
            return bool(self.succeeded and not self.fell)
        if self.track == "tanjakan":
            return bool(not self.fell and (self.reached_end
                                           or self.dist >= self.cfg["task"]["min_progress"] * self.want))
        return self._flat_success()

    def _episode_info(self) -> dict:
        nan = float("nan")
        info = super()._episode_info()
        info.update(slope_deg=self.slope_deg, direction=self.direction, dist=self.dist, want=float(self.want),
                    rsi=False, n_steps=0, rise=nan, tread=nan, steps_climbed=0, t_contact=nan, t_top=nan, t_balanced=nan,
                    climb_s=nan, settle_s=nan, total_s=nan, tau_min=nan, tau_peak=nan, tau_rms=nan, lead_max=nan,
                    tilt_max_deg=nan, arm_min_deg=nan)
        if not self.stairs_ep:
            return info
        tc, tt, tb = self.t_contact, self.t_top, self.t_balanced
        info.update(rsi=bool(self.rsi), n_steps=self.n_steps, rise=self.rise, tread=self.tread, steps_climbed=len(self.step_times),
                    t_contact=tc if tc is not None else nan, t_top=tt if tt is not None else nan,
                    t_balanced=tb if tb is not None else nan,
                    climb_s=(tt - tc) if (tc is not None and tt is not None) else nan,
                    settle_s=(tb - tt) if (tb is not None and tt is not None) else nan,
                    total_s=(tb - tc) if (tb is not None and tc is not None) else nan,
                    tau_min=self.tau_min, tau_peak=self.tau_peak,
                    tau_rms=float(np.sqrt(self.tau_sq / self.tau_n)) if self.tau_n else nan,
                    lead_max=self.lead_max, tilt_max_deg=float(np.degrees(self.tilt_max)),
                    arm_min_deg=float(np.degrees(self.arm_min)))
        return info
