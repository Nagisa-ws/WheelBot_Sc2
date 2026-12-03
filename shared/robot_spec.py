"""Konstanta robot (satu tempat untuk semua nama elemen MJCF dan rasio transmisi).

Transmisi per sisi (lihat robot_model/Skripsi_P2_Robot_MJCF/README.md):
  belt 25T (base, sumbu A)  - 100T (stator, sumbu M)  : q_stator  = -K_STATOR * q_arm
  belt 30T (rotor)          - 90T  (roda,  sumbu W)   : R_WHEEL * q_wheel = q_stator + q_motor
  belt GT2 100T (arm)       - 30T  (encoder)          : q_encoder = R_ENC * q_arm
Akibatnya torsi motor tau_m terbagi: roda = R_WHEEL*tau_m, arm = -(R_WHEEL-K_STATOR)*tau_m, body = -K_STATOR*tau_m.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = ROOT / "robot_model" / "Skripsi_P2_Robot_MJCF"
ROBOT_XML = ROBOT_DIR / "robot.xml"

SIDES = ("R", "L")
R_WHEEL = 3.0          # 90T / 30T
K_STATOR = 0.25        # 25T / 100T
R_ENC = 10.0 / 3.0     # 100T / 30T (GT2)


def _tyre_radius() -> float:
    """Jari-jari LUAR ban, dibaca langsung dari robot.xml (geom tabrakan `tyre_R`) supaya skrip dan model fisik
    tidak mungkin berbeda. Ban 20 x 1,5 inci -> 0,254 m."""
    import xml.etree.ElementTree as ET
    for g in ET.parse(ROBOT_XML).getroot().iter("geom"):
        if g.get("name") == "tyre_R":
            return float(g.get("size").split()[0])
    raise RuntimeError("geom tyre_R tidak ditemukan di robot.xml")


WHEEL_RADIUS = _tyre_radius()   # m
GRAVITY = 9.81

# Motor DDT M1502E_111 (hub motor direct-drive). Nilai kurva torsi-kecepatan adalah ASUMSI -> ubah di env_defaults.yaml.
MOTOR_STALL_TORQUE = 10.0     # N m  (batas ctrlrange di robot.xml)


class Names:
    base = "base"
    imu_site = "imu"
    floor = "floor"
    hfield = "terrain"
    stair = "stair_{i}"

    @staticmethod
    def arm(s): return f"arm_{s}"
    @staticmethod
    def stator(s): return f"stator_{s}"
    @staticmethod
    def motor(s): return f"motor_{s}"
    @staticmethod
    def wheel(s): return f"wheel_{s}"
    @staticmethod
    def encoder(s): return f"encoder_{s}"
    @staticmethod
    def tyre(s): return f"tyre_{s}"
