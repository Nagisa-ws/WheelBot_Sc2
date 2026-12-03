"""Observasi 19-dim. HANYA dari sensor yang ada di robot: IMU (kemiringan + giroskop) dan encoder (arm, motor/roda).

Fungsi yang sama dipakai oleh env MuJoCo (training) dan validasi Drake, supaya policy menerima masukan yang identik.

 idx  isi                                             sumber
 0:3  vektor "atas" dunia dalam kerangka badan        IMU (orientasi)      tegak = (0, 0, 1); condong ke depan -> x negatif
 3:6  kecepatan sudut badan (x, y, z)                 IMU (giroskop)
 6:8  sudut arm kanan, kiri                           encoder arm (GT2 100T:30T)
 8:10 kecepatan sudut arm kanan, kiri                 encoder arm
10:12 kecepatan putar roda kanan, kiri (thd. arm)     encoder motor + encoder arm: (w_motor - 0.25 w_arm) / 3
12:14 aksi sebelumnya
14:16 perintah: v_ref (m/s), w_ref (rad/s)
16    galat arah hadap (rad)                          IMU (yaw) - arah acuan
17    mode memanjat (0 / 1)                           saklar dari OPERATOR (seperti perintah gerak), bukan sensor
18    titik berat di depan poros roda (x 5, m)        DIHITUNG dari kemiringan badan (IMU) + sudut arm (encoder)
"""
from __future__ import annotations

import numpy as np

from .robot_spec import K_STATOR, R_ENC, R_WHEEL

OBS_DIM = 19
MODE_IDX = 17
COM_IDX = 18
COM_SCALE = 5.0            # x_G 0,2 m -> 1,0
ACT_DIM = 2
CMD_SLICE = slice(14, 16)
YAW_ERR_MAX = 0.6        # rad: batas selisih arah hadap acuan terhadap arah sebenarnya (anti-windup)

S_GYRO = 0.25
S_ARM_VEL = 0.15
S_WHEEL_VEL = 0.15


def rot_from_quat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def up_in_body(R: np.ndarray) -> np.ndarray:
    return R[2, :].copy()


def heading(R: np.ndarray) -> float:
    """Arah hadap dari sumbu poros roda (sumbu y badan) -> tetap terdefinisi walau badan rebah ke depan/belakang."""
    return float(np.arctan2(-R[0, 1], R[1, 1]))


def pitch_from_up(up_b: np.ndarray) -> float:
    """Sudut condong depan(+)/belakang(-) badan terhadap vertikal (rad)."""
    return float(np.arctan2(-up_b[0], up_b[2]))


def tilt_from_up(up_b: np.ndarray) -> float:
    return float(np.arccos(np.clip(up_b[2], -1.0, 1.0)))


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def arm_from_encoder(q_enc):
    return np.asarray(q_enc) / R_ENC


def wheel_rate_from_encoders(w_motor, w_arm):
    """Kecepatan roda relatif arm dari encoder motor (rotor thd. stator) dan encoder arm."""
    return (np.asarray(w_motor) - K_STATOR * np.asarray(w_arm)) / R_WHEEL


def build_obs(up_b, gyro, arm_pos, arm_vel, wheel_vel, prev_action, cmd, yaw_err, mode=0.0, com_coef=None) -> np.ndarray:
    o = np.empty(OBS_DIM, dtype=np.float32)
    o[0:3] = up_b
    o[3:6] = np.asarray(gyro) * S_GYRO
    o[6:8] = arm_pos
    o[8:10] = np.asarray(arm_vel) * S_ARM_VEL
    o[10:12] = np.asarray(wheel_vel) * S_WHEEL_VEL
    o[12:14] = prev_action
    o[14:16] = cmd
    o[16] = yaw_err
    o[MODE_IDX] = mode
    if com_coef is not None:        # titik berat di depan poros roda, DIHITUNG dari kemiringan badan + sudut arm
        from .com_model import com_lead
        o[COM_IDX] = COM_SCALE * com_lead(com_coef, pitch_from_up(up_b), float(np.mean(arm_pos)))
    return np.clip(o, -5.0, 5.0)
