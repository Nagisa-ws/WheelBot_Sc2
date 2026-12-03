"""Persamaan titik berat KHUSUS robot ini, dari dua pembacaan sensor: kemiringan badan (IMU) dan sudut ayun arm (encoder).

    x_G(theta, phi) = a1 sin(theta) + a2 cos(theta) + b1 sin(theta + phi) + b2 cos(theta + phi)        [m]

x_G   = jarak mendatar titik berat seluruh robot di depan poros roda
theta = kemiringan badan ke depan (rad), phi = sudut arm (rad, rata-rata kiri-kanan)

Bentuknya mengikuti kinematika dua batang: badan berputar terhadap pivot arm (suku theta), dan pivot arm berputar
terhadap poros roda (suku theta + phi). Roda tidak ikut menggeser titik berat karena massanya di poros. Koefisien
a1, a2, b1, b2 dicocokkan dari model massa yang dipakai simulasi (shared/env_defaults.yaml -> model), jadi otomatis
berubah bila massa atau letak massa tambahan diubah.

Torsi motor yang menahan badan pada condong itu saat roda tertahan anak tangga (persamaan torsi robot ini):

    tau_tahan = M g x_G(theta, phi) / (2 N2)          M = massa total, N2 = rasio pulley roda (3)

Roda terangkat bila torsi motor melebihi tau_tahan DAN titik berat sudah dekat tepi anak tangga."""
from __future__ import annotations

import mujoco
import numpy as np

from .robot_spec import GRAVITY, Names, R_WHEEL, SIDES


def _basis(theta, phi):
    return np.stack([np.sin(theta), np.cos(theta), np.sin(theta + phi), np.cos(theta + phi)], axis=-1)


def fit_com_model(m: mujoco.MjModel) -> dict:
    """Mencocokkan koefisien persamaan x_G dari model MuJoCo (sapuan kemiringan badan x sudut arm)."""
    d = mujoco.MjData(m)
    jq = lambda n: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, Names.base)
    wheels = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"wheel_{s}") for s in SIDES]
    arm_lo = max(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_{s}")][0] for s in SIDES)
    arm_hi = min(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_{s}")][1] for s in SIDES)
    T, P, X = [], [], []
    for th in np.radians(np.linspace(-40, 70, 23)):
        for ph in np.linspace(arm_lo, arm_hi, 25):
            d.qpos[:] = m.qpos0
            d.qpos[3:7] = [np.cos(th / 2), 0.0, np.sin(th / 2), 0.0]
            for s in SIDES:
                d.qpos[jq(f"arm_{s}")] = ph
                d.qpos[jq(f"stator_{s}")] = -0.25 * ph
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            ax = np.mean([d.xpos[w] for w in wheels], axis=0)
            T.append(th); P.append(ph); X.append(d.subtree_com[base][0] - ax[0])
    T, P, X = np.array(T), np.array(P), np.array(X)
    coef, *_ = np.linalg.lstsq(_basis(T, P), X, rcond=None)
    err = _basis(T, P) @ coef - X
    return dict(coef=[float(c) for c in coef], mass=float(m.body_mass.sum()),
                max_err_mm=float(1000 * np.abs(err).max()), rms_err_mm=float(1000 * np.sqrt(np.mean(err ** 2))))


def com_lead(coef, theta: float, phi: float) -> float:
    """x_G (m) dari kemiringan badan theta dan sudut arm phi (rad)."""
    return float(_basis(np.asarray(theta, float), np.asarray(phi, float)) @ np.asarray(coef))


def holding_torque(model: dict, theta: float, phi: float) -> float:
    """tau_tahan (N m per motor): torsi yang menahan badan pada condong itu saat roda tertahan."""
    return model["mass"] * GRAVITY * com_lead(model["coef"], theta, phi) / (2.0 * R_WHEEL)
