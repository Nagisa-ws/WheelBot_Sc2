"""Mission 1: SEIMBANG DAN JALAN di lantai datar.

Satu policy belajar berdiri seimbang, mengikuti perintah gerak (maju, mundur, belok) dan bertahan dari gaya dorong
luar. Berdiri diam = perintah kecepatan nol; dorongan datang sebagai gangguan acak di tengah episode.

Perintah gerak = (v_ref, w_ref): kecepatan maju (m/s) dan laju belok (rad/s). Di evaluasi perintah ini datang dari
keyboard; saat training perintahnya diacak dan diganti tiap beberapa detik."""
from __future__ import annotations

import numpy as np

from shared import obs as O
from shared.base_env import WheelbotEnv


class Mission1Env(WheelbotEnv):
    mission = "mission1"

    # ------------------------------------------------------------------ penyiapan episode
    def _episode_setup(self):
        self._begin()
        self._setup_flat()

    def _begin(self):
        self.pushes = []
        self.err_v, self.err_yaw, self.n_err = 0.0, 0.0, 0
        self.dist, self.want = 0.0, 0.0
        self.reached_end = False
        self.cmd_fixed = None
        self.cmd_goal = np.zeros(2)
        self.t_next_cmd = 0.0
        self.kind, self.slope_deg, self.direction = "datar", 0.0, "-"

    def _start_pose(self, x, yaw=0.0):
        ini, rng = self.cfg["init"], self.np_random
        arm = self.arm_neutral + np.radians(rng.uniform(-ini["arm_jitter_deg"], ini["arm_jitter_deg"]))
        tilt = np.radians(self.options["tilt0_deg"]) if "tilt0_deg" in self.options else np.radians(rng.uniform(-4, 4))
        self.set_pose(x, self.terrain.height_at(x), tilt, arm, yaw=yaw)

    def _setup_flat(self):
        """Lantai datar: perintah (v_ref, w_ref) acak diganti tiap cmd_period detik, ditambah dorongan acak."""
        lv, rng, opt = self.lv, self.np_random, self.options
        self.terrain.set_flat()
        yaw = 0.0 if self.eval_mode else float(rng.uniform(-np.pi, np.pi))
        tk = self.cfg["task"]
        if not self.eval_mode and not opt and rng.random() < tk.get("p_arm_up", 0.0):
            self._start_arm_up(yaw)
        else:
            self._start_pose(0.0, yaw=yaw)
        if "v_ref" in opt or "w_ref" in opt:
            self.cmd_fixed = (float(opt.get("v_ref", 0.0)), float(opt.get("w_ref", 0.0)))
        elif rng.random() < lv.get("p_stand", 0.0):              # episode berdiri diam
            self.cmd_fixed = (0.0, 0.0)
        pc = self.cfg["push"]
        fmax = float(opt.get("push_force", lv.get("push_max", 0.0)))
        if pc["enabled"] and fmax > 0 and "no_push" not in opt and rng.random() < lv.get("p_push", 0.7):
            self.pushes = self.schedule_pushes(lv.get("push_min", 0.0), fmax, O.heading(self.R))
        if "push_event" in opt:                                   # evaluasi: satu dorongan yang ditentukan
            self.pushes = [dict(opt["push_event"], force=np.asarray(opt["push_event"]["force"], float))]

    def _start_arm_up(self, yaw: float):
        """Mulai dengan arm dekat stopper depan (pose sesudah memanjat), badan seimbang untuk sudut arm itu.
        Latihan kembali dari pose itu ke berdiri biasa -- tahap inilah yang sering menjatuhkan robot di atas anak
        tangga. Episode ini tidak ikut dihitung; saklar mode diacak karena di atas tangga saklar masih menyala."""
        tk, rng = self.cfg["task"], self.np_random
        arm = float(self.arm_range[:, 0].max()) + np.radians(rng.uniform(*tk.get("arm_up_margin_deg", [2, 30])))
        lo, hi = np.radians(-45.0), np.radians(45.0)
        for _ in range(12):                                      # condong badan dengan pusat massa tepat di atas poros
            mid = 0.5 * (lo + hi)
            self.set_pose(0.0, 0.0, mid, arm, yaw=yaw)
            lo, hi = (mid, hi) if self.com_lead() < 0.0 else (lo, mid)
        self.set_pose(0.0, 0.0, 0.5 * (lo + hi) + np.radians(rng.uniform(-3, 3)), arm, yaw=yaw)
        self.counts = False
        self.mode = float(rng.integers(0, 2))
        if rng.random() < 0.5:
            self.cmd_fixed = (0.0, 0.0)

    # ------------------------------------------------------------------ perintah gerak
    def _sample_command(self):
        lv, rng = self.lv, self.np_random
        u = rng.random()
        if u < lv.get("p_stop", 0.2):
            v = 0.0
        elif u < lv.get("p_stop", 0.2) + lv.get("p_back", 0.0):
            v = -rng.uniform(0.15, lv.get("v_back", 0.4))
        else:
            v = rng.uniform(0.15, lv.get("v_fwd", 0.6))
        w = rng.uniform(-lv.get("w_max", 0.0), lv.get("w_max", 0.0)) if rng.random() < lv.get("p_turn", 0.0) else 0.0
        return np.array([v, w])

    def _update_command(self):
        tk = self.cfg["task"]
        if self.cmd_fixed is not None:
            self.cmd_goal[:] = self.cmd_fixed
        elif self.t >= self.t_next_cmd:
            self.cmd_goal = self._sample_command()
            self.t_next_cmd = self.t + float(self.np_random.uniform(*tk["cmd_period"]))
        # perintah berubah halus (batas percepatan), sama seperti di evaluasi keyboard
        dv, dw = tk["cmd_accel"] * self.dt, tk["cmd_yaw_accel"] * self.dt
        self.cmd[0] += float(np.clip(self.cmd_goal[0] - self.cmd[0], -dv, dv))
        self.cmd[1] += float(np.clip(self.cmd_goal[1] - self.cmd[1], -dw, dw))

    # ------------------------------------------------------------------ reward / sukses
    def _track_errors(self):
        v = self.forward_speed()
        self.dist += v * self.dt
        self.want += self.cmd[0] * self.dt
        self.err_v += abs(v - self.cmd[0])
        self.err_yaw += abs(O.wrap(O.heading(self.R) - self.yaw_ref))
        self.n_err += 1

    def _task_reward(self):
        self._track_errors()
        return self.cfg["task"]["w_alive"], {}

    def _flat_success(self) -> bool:
        """Tanpa dorongan: perintah diikuti sepanjang episode. Dengan dorongan: tidak jatuh dan di akhir episode
        sudah kembali tenang mengikuti perintah."""
        if self.fell:
            return False
        sc, n = self.cfg["task"], max(self.n_err, 1)
        if self.pushes:
            return bool(self._tail_balanced())
        return bool(self.err_v / n < sc["ok_speed_err"] and self.err_yaw / n < sc["ok_yaw_err"])

    def _episode_success(self) -> bool:
        return self._flat_success()

    def _episode_info(self) -> dict:
        n = max(self.n_err, 1)
        return dict(terrain=self.kind, speed_err=self.err_v / n, yaw_err=self.err_yaw / n, n_push=len(self.pushes),
                    push_max=float(max([np.linalg.norm(p["force"]) for p in self.pushes], default=0.0)))
