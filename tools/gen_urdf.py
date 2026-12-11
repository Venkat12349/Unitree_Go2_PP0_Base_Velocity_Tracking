"""Generate a simplified Unitree Go2 URDF (primitive geometry, approximate inertials).

Dimensions/limits follow publicly documented Go2 values. This is NOT the official
Unitree model: link shapes are boxes/cylinders/spheres, and masses/inertias are
approximations. Swap in unitree's go2_description for high-fidelity work.

Usage: python tools/gen_urdf.py [output_path]
"""
import sys
from pathlib import Path

LEGS = {  # name: (x_sign, y_sign)
    "FL": (1, 1),
    "FR": (1, -1),
    "RL": (-1, 1),
    "RR": (-1, -1),
}

HIP_X, HIP_Y = 0.1934, 0.0465
THIGH_Y = 0.0955
L_THIGH = L_CALF = 0.213
FOOT_R = 0.022

BASE_SIZE = (0.3762, 0.0935, 0.114)
M_BASE, M_HIP, M_THIGH, M_CALF, M_FOOT = 6.921, 0.678, 1.152, 0.241, 0.06

# joint limits (rad), effort (Nm), velocity (rad/s)
HIP_LIM = (-1.0472, 1.0472)
THIGH_LIM_F = (-1.5708, 3.4907)
THIGH_LIM_R = (-0.5236, 4.5379)
CALF_LIM = (-2.7227, -0.83776)
EFF_HIP_THIGH, EFF_CALF = 23.7, 45.43
VEL_HIP_THIGH, VEL_CALF = 30.1, 20.0


def box_inertia(m, x, y, z):
    return (m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y))


def inertial(m, size, com=(0, 0, 0)):
    ixx, iyy, izz = box_inertia(m, *size)
    return (
        f'    <inertial>\n      <origin xyz="{com[0]} {com[1]} {com[2]}" rpy="0 0 0"/>\n'
        f'      <mass value="{m}"/>\n'
        f'      <inertia ixx="{ixx:.6f}" ixy="0" ixz="0" iyy="{iyy:.6f}" iyz="0" izz="{izz:.6f}"/>\n'
        f"    </inertial>\n"
    )


def box_geom(size, xyz="0 0 0", rpy="0 0 0"):
    s = " ".join(str(v) for v in size)
    return f'<origin xyz="{xyz}" rpy="{rpy}"/><geometry><box size="{s}"/></geometry>'


def link(name, m, size, com=(0, 0, 0), geom=None, collide=True):
    g = geom or box_geom(size, xyz=f"{com[0]} {com[1]} {com[2]}")
    out = f'  <link name="{name}">\n' + inertial(m, size, com)
    out += f"    <visual>{g}<material name=\"grey\"/></visual>\n"
    if collide:
        out += f"    <collision>{g}</collision>\n"
    out += "  </link>\n"
    return out


def joint(name, parent, child, xyz, axis, lim, eff, vel, jtype="revolute"):
    out = f'  <joint name="{name}" type="{jtype}">\n'
    out += f'    <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/>\n'
    out += f'    <parent link="{parent}"/>\n    <child link="{child}"/>\n'
    if jtype == "revolute":
        out += f'    <axis xyz="{axis}"/>\n'
        out += f'    <limit lower="{lim[0]}" upper="{lim[1]}" effort="{eff}" velocity="{vel}"/>\n'
        out += '    <dynamics damping="0.01" friction="0.1"/>\n'
    out += "  </joint>\n"
    return out


def build():
    s = '<?xml version="1.0"?>\n<robot name="go2">\n'
    s += '  <material name="grey"><color rgba="0.3 0.3 0.35 1"/></material>\n'
    s += link("base", M_BASE, BASE_SIZE)
    s += link("imu_link", 0.001, (0.01, 0.01, 0.01), collide=False)
    s += joint("imu_joint", "base", "imu_link", (-0.02557, 0, 0.04232), "0 0 1", None, None, None, "fixed")

    for leg, (sx, sy) in LEGS.items():
        thigh_lim = THIGH_LIM_F if sx > 0 else THIGH_LIM_R
        side = sy  # +1 left, -1 right
        # hip: small box offset towards the body side
        s += link(f"{leg}_hip", M_HIP, (0.08, 0.04, 0.04), com=(0, side * 0.02, 0))
        s += joint(f"{leg}_hip_joint", "base", f"{leg}_hip", (sx * HIP_X, side * HIP_Y, 0), "1 0 0",
                   HIP_LIM, EFF_HIP_THIGH, VEL_HIP_THIGH)
        # thigh: box hanging down along -z
        s += link(f"{leg}_thigh", M_THIGH, (0.0245, 0.0245, L_THIGH), com=(0, 0, -L_THIGH / 2))
        s += joint(f"{leg}_thigh_joint", f"{leg}_hip", f"{leg}_thigh", (0, side * THIGH_Y, 0), "0 1 0",
                   thigh_lim, EFF_HIP_THIGH, VEL_HIP_THIGH)
        s += link(f"{leg}_calf", M_CALF, (0.016, 0.016, L_CALF), com=(0, 0, -L_CALF / 2))
        s += joint(f"{leg}_calf_joint", f"{leg}_thigh", f"{leg}_calf", (0, 0, -L_THIGH), "0 1 0",
                   CALF_LIM, EFF_CALF, VEL_CALF)
        # foot: sphere at the end of the calf
        foot_geom = f'<origin xyz="0 0 0"/><geometry><sphere radius="{FOOT_R}"/></geometry>'
        s += link(f"{leg}_foot", M_FOOT, (0.02, 0.02, 0.02), geom=foot_geom)
        s += joint(f"{leg}_foot_joint", f"{leg}_calf", f"{leg}_foot", (0, 0, -L_CALF), "0 0 1",
                   None, None, None, "fixed")

    s += "</robot>\n"
    return s


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "urdf" / "go2.urdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build())
    print(f"wrote {out}")
