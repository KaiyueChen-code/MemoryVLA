#!/usr/bin/env python3
"""
从 AM2-260315_SLDASM_vscode.urdf（相对路径 ../meshes/）生成单臂、无底座 URDF。

用法:
  python generate_single_arm_urdf.py left   # 输出 AM2_single_left_arm_no_base_vscode.urdf
  python generate_single_arm_urdf.py right  # 输出 AM2_single_right_arm_no_base_vscode.urdf
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "AM2-260315_SLDASM_vscode.urdf"


def build_left(src: str) -> str:
    m_base = re.search(r"<link\s+name=\"base_link\">.*?</link>\s*", src, re.DOTALL)
    if not m_base:
        raise ValueError("base_link not found")
    s = src[: m_base.start()] + src[m_base.end() :]

    m_j = re.search(r'<joint\s+name="JOINT_L00"\s+type="fixed">.*?</joint>\s*', s, re.DOTALL)
    if not m_j:
        raise ValueError("JOINT_L00 not found")
    s = s[: m_j.start()] + s[m_j.end() :]

    m_r = re.search(r'<link\s+name="LINK_R00">', s)
    if not m_r:
        raise ValueError("LINK_R00 not found")
    s = s[: m_r.start()]

    s = re.sub(r'name="AM2-260315_SLDASM"', 'name="AM2_single_left_arm"', s, count=1)

    world = """    <link name="world">
      <inertial>
        <origin xyz="0 0 0" rpy="0 0 0" />
        <mass value="1e-06" />
        <inertia ixx="1e-09" ixy="0" ixz="0" iyy="1e-09" iyz="0" izz="1e-09" />
      </inertial>
    </link>
    <joint name="world_to_LINK_L00" type="fixed">
      <origin xyz="0 0.108 1.125" rpy="-1.5708 0 0" />
      <parent link="world" />
      <child link="LINK_L00" />
    </joint>

"""
    m_robot = re.search(r"(<robot[^>]*>\s*)", s)
    if not m_robot:
        raise ValueError("<robot> not found")
    s = s[: m_robot.end()] + world + s[m_robot.end() :]

    hdr = "<!-- 仅左臂 + 无底座；VS Code URDF Visualizer 用 ../meshes/ -->\n"
    s = s.replace('<?xml version="1.0" encoding="utf-8"?>', f'<?xml version="1.0" encoding="utf-8"?>\n{hdr}', 1)
    if not s.rstrip().endswith("</robot>"):
        s = s.rstrip() + "\n\n</robot>\n"
    return s


def build_right(src: str) -> str:
    m_base = re.search(r"<link\s+name=\"base_link\">.*?</link>\s*", src, re.DOTALL)
    if not m_base:
        raise ValueError("base_link not found")
    s = src[: m_base.start()] + src[m_base.end() :]

    m_j = re.search(r'<joint\s+name="JOINT_L00"\s+type="fixed">.*?</joint>\s*', s, re.DOTALL)
    if not m_j:
        raise ValueError("JOINT_L00 not found")
    s = s[: m_j.start()] + s[m_j.end() :]

    m_end = re.search(
        r'<joint\s+name="left-joint_tcp"\s+type="fixed">.*?</joint>\s*',
        s,
        re.DOTALL,
    )
    if not m_end:
        raise ValueError("left-joint_tcp not found")
    m_start = re.search(r'<link\s+name="LINK_L00">', s)
    if not m_start:
        raise ValueError("LINK_L00 not found")
    s = s[: m_start.start()] + s[m_end.end() :]

    s = re.sub(r'name="AM2-260315_SLDASM"', 'name="AM2_single_right_arm"', s, count=1)

    world = """    <link name="world">
      <inertial>
        <origin xyz="0 0 0" rpy="0 0 0" />
        <mass value="1e-06" />
        <inertia ixx="1e-09" ixy="0" ixz="0" iyy="1e-09" iyz="0" izz="1e-09" />
      </inertial>
    </link>
    <joint name="world_to_LINK_R00" type="fixed">
      <origin xyz="0 -0.108 1.125" rpy="1.5708 0 0" />
      <parent link="world" />
      <child link="LINK_R00" />
    </joint>

"""
    m_robot = re.search(r"(<robot[^>]*>\s*)", s)
    if not m_robot:
        raise ValueError("<robot> not found")
    s = s[: m_robot.end()] + world + s[m_robot.end() :]

    m_rj = re.search(r'<joint\s+name="JOINT_R00"\s+type="fixed">.*?</joint>\s*', s, re.DOTALL)
    if not m_rj:
        raise ValueError("JOINT_R00 not found")
    s = s[: m_rj.start()] + s[m_rj.end() :]

    hdr = "<!-- 仅右臂 + 无底座；VS Code URDF Visualizer 用 ../meshes/ -->\n"
    s = s.replace('<?xml version="1.0" encoding="utf-8"?>', f'<?xml version="1.0" encoding="utf-8"?>\n{hdr}', 1)
    if not s.rstrip().endswith("</robot>"):
        s = s.rstrip() + "\n\n</robot>\n"
    return s


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("left", "right"):
        print("Usage: python generate_single_arm_urdf.py left|right", file=sys.stderr)
        sys.exit(1)
    src = SRC.read_text(encoding="utf-8")
    if sys.argv[1] == "left":
        out = build_left(src)
        out_path = HERE / "AM2_single_left_arm_no_base_vscode.urdf"
    else:
        out = build_right(src)
        out_path = HERE / "AM2_single_right_arm_no_base_vscode.urdf"
    out_path.write_text(out, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
