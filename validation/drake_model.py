"""Model Drake (MultibodyPlant) dari robot yang sama, dibangun langsung dari robot.xml (massa, inersia, sumbu sendi
dibaca dari model MuJoCo yang sudah dikompilasi) -- dipakai sebagai simulator KEDUA untuk memvalidasi policy PPO.

Transmisi pulley dimodelkan eksplisit dengan coupler constraint Drake (solver SAP):

    belt 25T (badan) -> 100T (stator) :  q_stator = -0.25 q_arm            (stator relatif arm)
    belt 30T (rotor) ->  90T (roda)   :  q_roda   = q_rotor / 3            (rotor & roda relatif arm)
    belt GT2 100T -> 30T (encoder)    :  q_enc    = (10/3) q_arm

Di MuJoCo rotor adalah anak stator (q_motor = sudut rotor thd. stator) dan belt roda memakai tendon tiga sendi
(3 q_roda - q_stator - q_motor = 0). Di sini rotor dijadikan anak arm (q_rotor = q_stator + q_motor) sehingga
hubungan yang sama menjadi coupler dua sendi. Torsi motor tau bekerja ANTARA stator dan rotor:
+tau pada sendi rotor dan -tau pada sendi stator.

Penyederhanaan (lihat README): batang limiter tidak dimodelkan sebagai loop tertutup - batas ayun arm yang sama
dipasang sebagai batas sendi arm; ban = bola berjari-jari sama (kontak titik); medan = bidang + balok.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from pydrake.geometry import (AddContactMaterial, Box, Capsule, CollisionFilterDeclaration, Cylinder, GeometrySet,
                              HalfSpace, Mesh, ProximityProperties, Sphere)
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.plant import (AddMultibodyPlantSceneGraph, CoulombFriction, DiscreteContactApproximation,
                                     MultibodyPlant)
from pydrake.multibody.tree import (FixedOffsetFrame, RevoluteJoint, RotationalInertia, SpatialInertia)
from pydrake.common.eigen_geometry import Quaternion

from shared.robot_spec import K_STATOR, R_ENC, R_WHEEL, SIDES, WHEEL_RADIUS, Names
from shared.scene import SceneConfig, load_scene

MESH_CACHE = Path(__file__).resolve().parent / "_mesh_cache"
SKIP_BODIES = ("limiterup", "limiterdown")          # loop limiter diganti batas sendi arm
TERRAIN_RGBA = [0.60, 0.50, 0.42, 1.0]


def _rot(quat) -> RotationMatrix:
    q = np.asarray(quat, float); q = q / np.linalg.norm(q)
    return RotationMatrix(Quaternion(q[0], q[1], q[2], q[3]))


def _cluster_decimate(v: np.ndarray, f: np.ndarray, max_faces: int):
    """Penyederhanaan mesh dengan pengelompokan titik pada kisi (kisi diperbesar sampai jumlah segitiga <= max_faces)."""
    cell = 0.002
    while True:
        key = np.round(v / cell).astype(np.int64)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        nv = np.zeros((len(cnt), 3)); np.add.at(nv, inv, v); nv /= cnt[:, None]
        nf = inv[f]
        nf = nf[(nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])]
        nf = nf[np.unique(np.sort(nf, axis=1), axis=0, return_index=True)[1]]
        if len(nf) <= max_faces or cell > 0.02:
            return nv, nf
        cell *= 1.25


def _export_mesh(m: mujoco.MjModel, mesh_id: int, name: str, max_faces: int = 3000) -> Path:
    """Menulis mesh hasil kompilasi MuJoCo (sudah di kerangka geom) sebagai OBJ ringan untuk Meshcat."""
    MESH_CACHE.mkdir(exist_ok=True)
    path = MESH_CACHE / f"{name}.obj"
    if path.exists():
        return path
    v = m.mesh_vert[m.mesh_vertadr[mesh_id]: m.mesh_vertadr[mesh_id] + m.mesh_vertnum[mesh_id]].astype(np.float64)
    f = m.mesh_face[m.mesh_faceadr[mesh_id]: m.mesh_faceadr[mesh_id] + m.mesh_facenum[mesh_id]].astype(np.int64)
    if len(f) > max_faces:
        v, f = _cluster_decimate(v, f, max_faces)
    with open(path, "w") as fh:
        for p in v:
            fh.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
        for t in f:
            fh.write(f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}\n")
    return path


@dataclass
class DrakeRobot:
    plant: MultibodyPlant
    scene_graph: object
    base: object
    joints: dict = field(default_factory=dict)        # joints[nama][sisi]
    wheels: list = field(default_factory=list)
    w0: np.ndarray = None                             # poros roda relatif sumbu A (rata-rata kedua sisi), (x, z)
    arm_neutral: float = 0.0
    arm_range: np.ndarray = None
    mass: float = 0.0
    mass_full: float = 0.0                            # termasuk batang limiter (tidak dimodelkan di Drake)
    com_coef: list = None                             # koefisien persamaan titik berat (shared/com_model.py)


def add_robot(builder, time_step: float = 0.002, tyre_mu: float = 1.1, visual: bool = True,
              scene: SceneConfig | None = None) -> DrakeRobot:
    """`scene` membawa model massa (massa part + massa tambahan) yang sama dengan training."""
    m = load_scene(scene or SceneConfig(timestep=time_step))
    plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=time_step)
    plant.set_discrete_contact_approximation(DiscreteContactApproximation.kLagged)
    name_of = lambda kind, i: mujoco.mj_id2name(m, kind, i)
    bodies, joints = {}, {k: {} for k in ("arm", "stator", "rotor", "wheel", "encoder")}

    def inertia(b):
        R = _rot(m.body_iquat[b]).matrix()
        I = R @ np.diag(m.body_inertia[b]) @ R.T
        return SpatialInertia.MakeFromCentralInertia(
            float(m.body_mass[b]), m.body_ipos[b].copy(),
            RotationalInertia(I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))

    for b in range(1, m.nbody):
        name = name_of(mujoco.mjtObj.mjOBJ_BODY, b)
        if name.startswith(SKIP_BODIES):
            continue
        body = plant.AddRigidBody(name, inertia(b))
        bodies[b] = body
        if name == Names.base:
            continue                                   # badan bebas (floating base)
        parent = int(m.body_parentid[b])
        X_PC = RigidTransform(_rot(m.body_quat[b]), m.body_pos[b].copy())
        if name.startswith("rotor"):                   # rotor: anak ARM (bukan stator), poros yang sama
            stator = parent
            X_PC = RigidTransform(_rot(m.body_quat[stator]), m.body_pos[stator].copy()) @ X_PC
            parent = int(m.body_parentid[stator])
        j = int(m.body_jntadr[b])
        if j < 0:                                      # body tanpa sendi (massa tambahan): menempel kaku
            plant.WeldFrames(bodies[parent].body_frame(), body.body_frame(), X_PC)
            continue
        jname = name_of(mujoco.mjtObj.mjOBJ_JOINT, j)
        frame_p = plant.AddFrame(FixedOffsetFrame(f"{name}_joint_P", bodies[parent].body_frame(), X_PC))
        damping = float(m.dof_damping[m.jnt_dofadr[j]])
        kind, side = name.rsplit("_", 1)
        if kind == "arm":
            lo, hi = m.jnt_range[j]
            joint = plant.AddJoint(RevoluteJoint(jname, frame_p, body.body_frame(), m.jnt_axis[j].copy(),
                                                 float(lo), float(hi), damping))
        else:
            joint = plant.AddJoint(RevoluteJoint(name, frame_p, body.body_frame(), m.jnt_axis[j].copy(), damping))
        joints[kind][side] = joint

    # ---------------- transmisi pulley (coupler: q0 = rasio * q1) ----------------
    for s in SIDES:
        plant.AddCouplerConstraint(joints["stator"][s], joints["arm"][s], -K_STATOR)
        plant.AddCouplerConstraint(joints["wheel"][s], joints["rotor"][s], 1.0 / R_WHEEL)
        plant.AddCouplerConstraint(joints["encoder"][s], joints["arm"][s], R_ENC)
    for s in SIDES:                                    # urutan aktuator: rotor_R, stator_R, rotor_L, stator_L
        act = plant.AddJointActuator(f"act_rotor_{s}", joints["rotor"][s])
        jm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"motor_{s}")
        act.set_default_rotor_inertia(float(m.dof_armature[m.jnt_dofadr[jm]]))     # armature rotor (inersia pantul)
        act.set_default_gear_ratio(1.0)
        plant.AddJointActuator(f"act_stator_{s}", joints["stator"][s])

    # ---------------- geometri ----------------
    def contact_props(mu):
        p = ProximityProperties()
        AddContactMaterial(dissipation=20.0, point_stiffness=2.0e5, friction=CoulombFriction(mu, mu), properties=p)
        return p

    robot_geoms = []
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in bodies:
            continue
        gname = name_of(mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        X_BG = RigidTransform(_rot(m.geom_quat[g]), m.geom_pos[g].copy())
        gtype, size = int(m.geom_type[g]), m.geom_size[g]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            if visual:
                rgba = (m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]).astype(float)
                path = _export_mesh(m, int(m.geom_dataid[g]), gname)
                plant.RegisterVisualGeometry(bodies[b], X_BG, Mesh(str(path)), gname, rgba)
        elif gname == "payload":
            if visual:
                plant.RegisterVisualGeometry(bodies[b], X_BG, Box(*(2 * size)), gname, m.geom_rgba[g].astype(float))
        elif gname.startswith("tyre"):
            robot_geoms.append(plant.RegisterCollisionGeometry(
                bodies[b], RigidTransform(X_BG.translation()), Sphere(float(size[0])), gname, contact_props(tyre_mu)))
        elif gname.startswith("col_"):
            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                shape = Box(*(2 * size))
            elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                shape = Capsule(float(size[0]), float(2 * size[1]))
            else:
                shape = Cylinder(float(size[0]), float(2 * size[1]))
            robot_geoms.append(plant.RegisterCollisionGeometry(bodies[b], X_BG, shape, gname, contact_props(0.6)))
    # Robot tidak bertabrakan dengan dirinya sendiri (sama seperti di MuJoCo: conaffinity geom robot = 0).
    # Penting karena ban dimodelkan sebagai BOLA: tanpa ini bola ban menembus dan mendorong badan robot.
    scene_graph.collision_filter_manager().Apply(
        CollisionFilterDeclaration().ExcludeWithin(GeometrySet(robot_geoms)))

    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    w0 = np.mean([m.body_pos[bid(Names.wheel(s))][[0, 2]] for s in SIDES], axis=0)
    rob = DrakeRobot(plant=plant, scene_graph=scene_graph, base=bodies[bid(Names.base)], joints=joints,
                     wheels=[bodies[bid(Names.wheel(s))] for s in SIDES], w0=w0,
                     arm_neutral=float(-np.arctan2(w0[0], w0[1])),
                     arm_range=np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm_{s}")]
                                         for s in SIDES]),
                     mass=float(sum(m.body_mass[b] for b in bodies)), mass_full=float(m.body_mass.sum()),
                     com_coef=__import__("shared.com_model", fromlist=["fit_com_model"]).fit_com_model(m)["coef"])
    return rob


def _props(mu: float) -> ProximityProperties:
    p = ProximityProperties()
    AddContactMaterial(dissipation=20.0, point_stiffness=2.0e5, friction=CoulombFriction(mu, mu), properties=p)
    return p


def add_ground(rob: DrakeRobot, mu: float = 1.1, size: float = 60.0):
    plant = rob.plant
    plant.RegisterCollisionGeometry(plant.world_body(), RigidTransform(), HalfSpace(), "ground", _props(mu))
    plant.RegisterVisualGeometry(plant.world_body(), RigidTransform([0.0, 0, -0.01]), Box(size, size, 0.02),
                                 "ground_vis", [0.80, 0.82, 0.84, 1.0])
    for i in range(-10, 11):                         # garis kisi tiap 1 m supaya gerak robot terlihat
        for k, (sx, sy, pos) in enumerate((((20.0, 0.01, [0, i, 0.001])), ((0.01, 20.0, [i, 0, 0.001])))):
            plant.RegisterVisualGeometry(plant.world_body(), RigidTransform(pos), Box(sx, sy, 0.001),
                                         f"grid_{i}_{k}", [0.62, 0.64, 0.67, 1.0])


def add_box(rob: DrakeRobot, name: str, size, X_WB: RigidTransform, mu: float = 1.1, rgba=None):
    plant = rob.plant
    plant.RegisterCollisionGeometry(plant.world_body(), X_WB, Box(*size), name, _props(mu))
    plant.RegisterVisualGeometry(plant.world_body(), X_WB, Box(*size), name + "_vis", rgba or TERRAIN_RGBA)


def add_stairs(rob: DrakeRobot, x0: float, n: int, rise: float, tread: float, landing: float = 4.0,
               half_width: float = 0.9, y: float = 0.0):
    """Tangga sama seperti shared/terrain.py: balok ke-i mulai di x0 + i*tread, sisi atas (i+1)*rise."""
    x_end = x0 + n * tread + landing
    for i in range(n):
        xa = x0 + i * tread
        top = (i + 1) * rise
        c = 0.50 + 0.06 * (i % 2)
        add_box(rob, f"stair_{i}", [x_end - xa, 2 * half_width, top],
                RigidTransform([(xa + x_end) / 2, y, top / 2]), rgba=[c + 0.10, c, c - 0.08, 1.0])


def add_ramp(rob: DrakeRobot, name: str, x0: float, slope_deg: float, length: float, top_len: float = 2.0,
             half_width: float = 0.9, y: float = 0.0, descend: bool = True, mu: float = 1.1, rgba=None,
             bevel: float = 0.20) -> float:
    """Tanjakan mulai di x0 (panjang mendatar `length`), dataran atas `top_len`, lalu (opsional) turunan yang sama.
    Sudut cekung di kaki tanjakan dibulatkan sepanjang `bevel` meter (di MuJoCo heightfield juga dibulatkan
    0.04-0.25 m). Mengembalikan tinggi dataran atas."""
    a = np.radians(slope_deg)
    h = length * np.tan(a)
    L, th = length / np.cos(a), 0.3
    rgba = rgba or TERRAIN_RGBA

    def slab(tag, xs, sign):
        R = RotationMatrix.MakeYRotation(-sign * a)
        c = np.array([xs + length / 2, y, h / 2]) + R.matrix() @ np.array([0, 0, -th / 2])
        add_box(rob, f"{name}_{tag}", [L, 2 * half_width, th], RigidTransform(R, c), mu=mu, rgba=rgba)

    def chord(tag, xa, za, xb, zb):
        """Pelat tipis yang sisi atasnya melalui (xa, za) dan (xb, zb): membulatkan sudut cekung di kaki tanjakan."""
        Lc, phi, t = float(np.hypot(xb - xa, zb - za)), float(np.arctan2(zb - za, xb - xa)), 0.05
        R = RotationMatrix.MakeYRotation(-phi)
        c = np.array([(xa + xb) / 2, y, (za + zb) / 2]) + R.matrix() @ np.array([0, 0, -t / 2])
        add_box(rob, f"{name}_{tag}", [Lc, 2 * half_width, t], RigidTransform(R, c), mu=mu, rgba=rgba)

    slab("naik", x0, +1.0)
    if bevel > 0:
        chord("kaki_naik", x0 - bevel / 2, 0.0, x0 + bevel / 2, bevel / 2 * np.tan(a))
        if descend:
            xe = x0 + 2 * length + top_len
            chord("kaki_turun", xe - bevel / 2, bevel / 2 * np.tan(a), xe + bevel / 2, 0.0)
    add_box(rob, f"{name}_atas", [top_len, 2 * half_width, h], RigidTransform([x0 + length + top_len / 2, y, h / 2]),
            mu=mu, rgba=[min(rgba[0] + 0.08, 1), min(rgba[1] + 0.08, 1), min(rgba[2] + 0.08, 1), 1.0])
    if descend:
        slab("turun", x0 + length + top_len, -1.0)
    return h
