"""Membangun scene MuJoCo untuk training dari robot.xml ASLI (tidak diubah).

Yang ditambahkan di atas robot.xml:
  * geom tabrakan primitif untuk body / base / arm / motor (di robot.xml hanya ban yang bertabrakan),
  * heightfield `terrain` (Misi 2) dan balok `stair_i` (Misi 3) yang diubah saat runtime,
  * timestep training, penghapusan anak tangga demo.
Bit tabrakan: lantai conaffinity=1, balok tangga=3, heightfield=2; ban contype=3; geom badan contype=1
(badan tidak dicek terhadap heightfield -> jatuh di Misi 2 dideteksi dari kemiringan).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco
import numpy as np

from .robot_spec import ROBOT_DIR, ROBOT_XML, SIDES, Names


@dataclass
class SceneConfig:
    timestep: float = 0.002
    n_stairs: int = 12                 # jumlah balok tangga yang tersedia (boleh > yang dipakai)
    stair_half_width: float = 0.9
    hfield_nx: int = 400               # sel sepanjang x
    hfield_ny: int = 24                # sel sepanjang y
    hfield_len: float = 16.0           # m (x)
    hfield_width: float = 2.4          # m (y)
    hfield_zmax: float = 8.0           # m, tinggi maksimum yang dapat direpresentasikan
    hfield_x0: float = -2.0            # x awal heightfield
    tyre_friction: float = 1.0
    body_collision: bool = True
    base_box_bottom: float = 0.03      # m, relatif sumbu A: blok base (x +-90 mm) mulai ~30 mm di atas sumbu A
    base_box_half_y: float = 0.113     # m, setengah lebar blok base (tanpa poros arm)
    # --- massa (env_defaults.yaml -> model). None = massa CAD di robot.xml apa adanya ---
    mass_body: float | None = None     # kg: badan (body_upper + base_lower), dibagi sebanding massa CAD
    mass_arm: float | None = None      # kg: satu arm TERMASUK motor (stator + rotor); massa motor tidak diubah
    mass_wheel: float | None = None    # kg: satu roda
    payload_mass: float = 0.0          # kg: massa tambahan (baterai + elektronik) pada badan
    payload_height: float = 0.85       # m di atas pivot arm (sumbu A = titik asal body `base`)
    payload_x: float = 0.0             # m ke depan dari sumbu A


def scene_config_from(cfg: dict, **kw) -> SceneConfig:
    """SceneConfig dari konfigurasi env (blok sim, scene, model) -- dipakai training (MuJoCo) dan evaluasi (Drake)."""
    md = cfg.get("model", {}) or {}
    ms, pl = md.get("mass", {}) or {}, md.get("payload", {}) or {}
    args = dict(timestep=cfg["sim"]["timestep"], n_stairs=cfg["scene"]["n_stairs"],
                tyre_friction=float(np.mean(cfg["domain_randomization"]["tyre_friction"])),
                mass_body=ms.get("body"), mass_arm=ms.get("arm_with_motor"), mass_wheel=ms.get("wheel"),
                payload_mass=float(pl.get("mass", 0.0) or 0.0), payload_height=float(pl.get("height", 0.85)),
                payload_x=float(pl.get("x", 0.0)))
    args.update(kw)
    return SceneConfig(**args)


def _apply_mass_model(root, cfg: SceneConfig):
    """Menimpa massa geom di robot.xml (bentuk dan letak pusat massa tiap part tetap dari CAD) dan memasang massa
    tambahan sebagai body `payload` yang menempel kaku pada `base`."""
    geoms = {g.get("name"): g for g in root.iter("geom") if g.get("name")}
    mass = lambda n: float(geoms[n].get("mass"))
    if cfg.mass_body is not None:
        k = cfg.mass_body / (mass("body_upper") + mass("base_lower"))
        for n in ("body_upper", "base_lower"):
            geoms[n].set("mass", f"{mass(n) * k:.5f}")
    for s in SIDES:
        if cfg.mass_arm is not None:
            motor = mass(f"stator_{s}") + mass(f"rotor_{s}")
            geoms[f"arm_{s}"].set("mass", f"{max(cfg.mass_arm - motor, 0.05):.5f}")
        if cfg.mass_wheel is not None:
            geoms[f"wheel_{s}"].set("mass", f"{cfg.mass_wheel:.5f}")
    if cfg.payload_mass > 0:
        base = next(b for b in root.iter("body") if b.get("name") == Names.base)
        pl = ET.SubElement(base, "body", name="payload", pos=f"{cfg.payload_x} 0 {cfg.payload_height}")
        ET.SubElement(pl, "geom", name="payload", type="box", size="0.06 0.08 0.035", mass=f"{cfg.payload_mass}",
                      contype="0", conaffinity="0", rgba="0.15 0.35 0.75 1")


def _mesh_aabb_in_body(m: mujoco.MjModel, geom_name: str):
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
    vb = v @ R.T + m.geom_pos[g]
    return vb.min(0), vb.max(0)


def build_scene_xml(cfg: SceneConfig | None = None) -> str:
    cfg = cfg or SceneConfig()
    base_model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    tree = ET.parse(ROBOT_XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(ROBOT_DIR))
    root.find("option").set("timestep", str(cfg.timestep))
    _apply_mass_model(root, cfg)
    world = root.find("worldbody")
    for g in list(world.findall("geom")):
        if g.get("name") == "step":
            world.remove(g)
        elif g.get("name") == Names.floor:
            g.set("contype", "0"); g.set("conaffinity", "1"); g.set("friction", "1 0.005 0.0001")
    # ban: bertabrakan dengan lantai (bit 1) dan heightfield (bit 2)
    for d in root.iter("default"):
        if d.get("class") == "tyre":
            geom = d.find("geom")
            geom.set("contype", "3"); geom.set("conaffinity", "0")
            geom.set("friction", f"{cfg.tyre_friction} 0.005 0.0001")
    # aset heightfield + material
    asset = root.find("asset")
    ET.SubElement(asset, "hfield", name=Names.hfield, nrow=str(cfg.hfield_ny), ncol=str(cfg.hfield_nx),
                  size=f"{cfg.hfield_len / 2} {cfg.hfield_width / 2} {cfg.hfield_zmax} 0.1")
    ET.SubElement(asset, "material", name="terrain_mat", rgba="0.55 0.62 0.50 1")
    ET.SubElement(asset, "material", name="stair_mat", rgba="0.60 0.50 0.42 1")
    ET.SubElement(world, "geom", name=Names.hfield, type="hfield", hfield=Names.hfield, material="terrain_mat",
                  pos=f"{cfg.hfield_x0 + cfg.hfield_len / 2} 0 -60", contype="0", conaffinity="2",
                  friction="1 0.005 0.0001")
    for i in range(cfg.n_stairs):
        ET.SubElement(world, "geom", name=Names.stair.format(i=i), type="box", material="stair_mat",
                      pos=f"0 0 {-5 - i}", size=f"0.5 {cfg.stair_half_width} 0.05", contype="0", conaffinity="3",
                      friction="1 0.005 0.0001")
    # geom tabrakan badan
    if cfg.body_collision:
        bodies = {b.get("name"): b for b in root.iter("body")}
        col = dict(contype="1", conaffinity="0", group="4", rgba="0.9 0.2 0.2 0.25", mass="0",
                   friction="0.6 0.005 0.0001")
        col3 = dict(col, contype="3")           # arm & motor: juga terhadap heightfield
        for gname in ("body_upper", "base_lower"):
            lo, hi = _mesh_aabb_in_body(base_model, gname)
            if gname == "base_lower":
                # base_lower = blok base (kotak, mulai ~30 mm di atas sumbu A) + boss poros arm (silinder di sekitar
                # sumbu A, sepanjang y). Keduanya diberi geom tabrakan sendiri supaya bentuknya tidak dilebih-lebihkan.
                g = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_GEOM, gname)
                mid = base_model.geom_dataid[g]
                v = base_model.mesh_vert[base_model.mesh_vertadr[mid]:
                                         base_model.mesh_vertadr[mid] + base_model.mesh_vertnum[mid]]
                Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, base_model.geom_quat[g])
                vb = v @ Rg.reshape(3, 3).T + base_model.geom_pos[g]
                low = vb[vb[:, 2] < cfg.base_box_bottom - 1e-4]
                if len(low):
                    r_boss = float(np.hypot(low[:, 0], low[:, 2]).max())
                    y0, y1 = float(low[:, 1].min()), float(low[:, 1].max())
                    ET.SubElement(bodies[Names.base], "geom", name="col_base_boss", type="cylinder",
                                  pos=f"0 {(y0 + y1) / 2:.5f} 0", quat="0.707107 0.707107 0 0",
                                  size=f"{r_boss:.5f} {(y1 - y0) / 2:.5f}", **col3)
                lo, hi = lo.copy(), hi.copy()
                lo[2] = max(lo[2], cfg.base_box_bottom)
                lo[1], hi[1] = -cfg.base_box_half_y, cfg.base_box_half_y
            extra = dict(col)
            if gname == "base_lower":
                extra["contype"] = "3"          # base juga dicek terhadap heightfield
            ET.SubElement(bodies[Names.base], "geom", name=f"col_{gname}", type="box",
                          pos=" ".join(f"{x:.5f}" for x in (lo + hi) / 2),
                          size=" ".join(f"{x:.5f}" for x in (hi - lo) / 2), **extra)
        for s in SIDES:
            arm_id = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, Names.arm(s))
            y_arm = float(np.mean(_mesh_aabb_in_body(base_model, f"arm_{s}"), axis=0)[1])
            for child in (Names.stator(s), Names.wheel(s)):
                cid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, child)
                p = base_model.body_pos[cid]
                ET.SubElement(bodies[Names.arm(s)], "geom", name=f"col_arm_{child}", type="capsule", size="0.03",
                              fromto=f"0 {y_arm:.5f} 0 {p[0]:.5f} {y_arm:.5f} {p[2]:.5f}", **col3)
            lo, hi = _mesh_aabb_in_body(base_model, f"stator_{s}")
            sid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, Names.stator(s))
            p = base_model.body_pos[sid]
            r = float(max(hi[0] - lo[0], hi[2] - lo[2]) / 2)
            ET.SubElement(bodies[Names.arm(s)], "geom", name=f"col_motor_{s}", type="cylinder",
                          pos=f"{p[0]:.5f} {p[1] + (lo[1] + hi[1]) / 2:.5f} {p[2]:.5f}", quat="0.707107 0.707107 0 0",
                          size=f"{r:.5f} {(hi[1] - lo[1]) / 2:.5f}", **col3)
            del arm_id
    return ET.tostring(root, encoding="unicode")


def load_scene(cfg: SceneConfig | None = None) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_scene_xml(cfg))
