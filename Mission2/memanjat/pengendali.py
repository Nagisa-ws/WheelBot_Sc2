"""ATURAN MEMANJAT dari persamaan titik berat robot ini (hasil putaran F10, CATATAN_PERCOBAAN.md).

    x_G(theta, phi) = a1 sin(theta) + a2 cos(theta) + b1 sin(theta + phi) + b2 cos(theta + phi)     (shared/com_model.py)
    tau_tahan       = M g x_G / (2 N2)          torsi yang menahan badan saat roda tertahan anak tangga
    d               = sqrt(2 r h - h^2)         jarak tepi anak tangga dari poros roda; h = tinggi dari OPERATOR

Fase:
  jalan     (PPO)  roda dikenali TERTAHAN bila arm < stopper + 90 deg (= -36 deg). Saat roda membentur dinding anak
                   tangga arm berayun mengelilingi poros roda menuju stopper; saat jalan biasa arm tidak pernah < 0 deg.
                   Aturan mengambil alih SELAGI arm masih berayun (setelah membentur stopper badan sudah terpental ke
                   belakang dan robot jatuh, F1-F3).
  condong          tau = tau_tahan + k_laju (laju condong - 16 deg/s), minimal 1 N m (di bawahnya arm lepas dari stopper)
  dorong           tau = 10 N m, mulai saat arm bersandar di stopper >= 0,2 s DAN
                   x_G/d + 0,006 (laju condong - 16 deg/s) >= 0,87
                   (condong lebih cepat = robot lebih berat / motor lebih lemah -> dipicu lebih awal, F10)
                   Bila arm berhenti di tengah ayunan (> 0,3 s di fase condong, belum bersandar), torsi minimal 5 N m
                   sampai arm bersandar (putaran H1: anak tangga berikutnya didatangi pelan).
  seimbang  (PPO)  setelah dorong >= 0,3 s, x_G turun >= 0,1 d dari puncaknya (roda sedang naik) dan x_G <= 0,5 d.
                   Untuk anak tangga berikutnya: bila arm sudah kembali > 0 deg selama 0,3 s, fase kembali ke `jalan`.

Masukan: kemiringan badan + laju condong (IMU), sudut arm (encoder), tinggi anak tangga (operator)."""
from __future__ import annotations

import numpy as np

from shared.com_model import com_lead, holding_torque
from shared.robot_spec import WHEEL_RADIUS

FASE = ("jalan", "condong", "dorong", "seimbang")


def jarak_tepi(h: float, r: float = WHEEL_RADIUS) -> float:
    h = float(np.clip(h, 0.0, r))
    return float(np.sqrt(max(2.0 * r * h - h * h, 0.0)))


class PengendaliMemanjat:
    def __init__(self, com_model: dict, arm_stop: float, p: dict):
        self.cm, self.arm_stop, self.p = com_model, float(arm_stop), p
        self.reset()

    def reset(self):
        self.fase, self.t_fase, self.t_stop, self.t_ulang, self.xg_puncak = "jalan", 0.0, 0.0, 0.0, 0.0
        self.n_naik = 0                                       # jumlah dorongan yang sudah diserahkan ke PPO

    def xg(self, theta, phi):
        return com_lead(self.cm["coef"], theta, phi)

    def update(self, theta: float, laju: float, phi: float, tinggi: float, dt: float, laju_arm: float = -1.0):
        """Torsi per motor (N m), atau None = PPO yang mengendalikan."""
        p = self.p
        d = max(jarak_tepi(tinggi), 1e-3)
        xg = self.xg(theta, phi)
        self.t_fase += dt
        if self.fase == "seimbang":                           # siap untuk anak tangga berikutnya?
            self.t_ulang = self.t_ulang + dt if phi > np.radians(p["ulang_arm_deg"]) else 0.0
            if self.t_ulang >= p["ulang_s"]:
                self._ke("jalan")
            else:
                return None
        if self.fase == "jalan":
            if tinggi > 0.0 and phi < self.arm_stop + np.radians(p["arm_tertahan_deg"]):
                self._ke("condong")
            else:
                return None
        if self.fase == "condong":
            tau_h = holding_torque(self.cm, theta, phi)
            tau = tau_h + p["k_laju"] * (laju - np.radians(p["laju_condong_dps"]))
            tau = float(np.clip(max(tau, p["torsi_condong_min"]), -p["torsi_dorong"], p["torsi_dorong"]))
            bersandar = phi < self.arm_stop + np.radians(p["picu_arm_deg"])
            if (not bersandar and self.t_fase > p["ayun_tunggu_s"] and laju_arm > -p["ayun_laju_min"]
                    and p.get("torsi_ayun", 0.0) > 0):
                # arm berhenti di tengah ayunan (datang terlalu pelan, mis. anak tangga kedua): dorong sampai stopper
                tau = max(tau, p["torsi_ayun"])
            self.t_stop = self.t_stop + dt if bersandar else 0.0
            skor = xg / d + p["picu_gain_laju"] * (np.degrees(laju) - p["laju_condong_dps"])
            if not (bersandar and self.t_stop >= p["picu_tunggu_s"] and skor >= p["picu_frac"]):
                return tau
            self.xg_puncak = xg
            self._ke("dorong")
        if self.fase == "dorong":
            self.xg_puncak = max(self.xg_puncak, xg)
            turun = xg <= self.xg_puncak - p["serah_turun_frac"] * d
            if ((self.t_fase >= p["dorong_min_s"] and turun and xg <= p["serah_frac"] * d)
                    or self.t_fase >= p["dorong_maks_s"]):
                self.n_naik += 1
                self._ke("seimbang")
                return None
            return p["torsi_dorong"]
        return None

    def _ke(self, fase):
        self.fase, self.t_fase, self.t_stop, self.t_ulang = fase, 0.0, 0.0, 0.0
