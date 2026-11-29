"""맥북에서 로봇 모델(m0609 + RG2) URDF 만들기 — Docker · colcon 없이 xacro 를 직접 풂

  python3 packing_planner/experiments/rviz/make_robot_urdf.py --src <cobot_rg2 소스 폴더>
    (기본: $COBOT_RG2_SRC 또는 ~/Desktop/ROKEY/Project1/rokey-b3-project1/ws_cobot_pjt/ws_cobot_pjt/src/cobot_rg2)
  → .cache/robot.urdf (메시 경로 package:// → file:// 맥북 경로), .cache/robot_joints.json (움직이는 관절 · mimic),
    .cache/rsp.yaml (robot_state_publisher 매개변수)

필요: pip install xacro (순수 파이썬). xacro 의 $(find 패키지) 는 ament_index_python 을 쓰는데 pip 로 못 깔아서,
소스 폴더의 package.xml 로 '패키지 이름 → 폴더' 를 찾는 작은 대체 모듈을 끼워 넣는다.
"""
import argparse
import json
import os
import re
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
DEFAULT_SRC = Path(os.environ.get("COBOT_RG2_SRC") or
                   Path.home() / "Desktop/ROKEY/Project1/rokey-b3-project1/ws_cobot_pjt/ws_cobot_pjt/src/cobot_rg2")
XACRO = "m0609_rg2_bringup/xacro/my_m0609_rg2.urdf.xacro"     # 패키지 기준 경로


def find_packages(src):
    """소스 폴더 아래 package.xml → {패키지 이름: 폴더}"""
    pkgs = {}
    for xml in Path(src).rglob("package.xml"):
        try:
            name = ET.parse(xml).getroot().findtext("name")
        except ET.ParseError:
            continue
        if name and name not in pkgs:
            pkgs[name.strip()] = xml.parent
    return pkgs


def install_ament_shim(pkgs):
    """ament_index_python.packages.get_package_share_directory 대신 (소스 폴더를 share 로 봄)"""
    class PackageNotFoundError(KeyError):
        pass

    def get_package_share_directory(name):
        if name not in pkgs:
            raise PackageNotFoundError(f"패키지 {name} 를 소스 폴더에서 못 찾음")
        return str(pkgs[name])

    root = types.ModuleType("ament_index_python")
    packages = types.ModuleType("ament_index_python.packages")
    packages.get_package_share_directory = get_package_share_directory
    packages.PackageNotFoundError = PackageNotFoundError
    root.packages = packages
    sys.modules["ament_index_python"] = root
    sys.modules["ament_index_python.packages"] = packages


def build(src, out_dir=CACHE, mode="virtual"):
    pkgs = find_packages(src)
    for need in ("m0609_rg2_bringup", "dsr_description2", "onrobot_rg_description"):
        if need not in pkgs:
            sys.exit(f"{src} 에 {need} 패키지가 없습니다 (rokey-b3-project1 의 ws_cobot_pjt/src/cobot_rg2 를 --src 로)")
    install_ament_shim(pkgs)
    try:
        import xacro
    except ImportError:
        sys.exit("xacro 가 필요합니다: pip install xacro")
    doc = xacro.process_file(str(pkgs["m0609_rg2_bringup"] / XACRO.split("/", 1)[1]),
                             mappings={"mode": mode, "model": "m0609", "update_rate": "100"})
    text = doc.toprettyxml(indent="  ")
    missing = set()

    def to_file(m):
        pkg, rest = m.group(1), m.group(2)
        if pkg not in pkgs:
            missing.add(pkg)
            return m.group(0)
        return "file://" + str(pkgs[pkg] / rest)
    text = re.sub(r"package://([A-Za-z0-9_]+)/([^\"'<>\s]+)", to_file, text)
    robot = ET.fromstring(text)
    for tag in ("ros2_control", "gazebo"):                       # RViz 에 필요 없는 제어 · 시뮬레이터 설정은 뺌
        for el in robot.findall(tag):
            robot.remove(el)
    links = {l.get("name") for l in robot.findall("link")}
    children = {j.find("child").get("link") for j in robot.findall("joint")}
    roots = sorted(links - children)
    joints = []
    for j in robot.findall("joint"):
        if j.get("type") in ("fixed", None):
            continue
        mimic = j.find("mimic")
        joints.append({"name": j.get("name"), "type": j.get("type"),
                       "mimic": None if mimic is None else {"joint": mimic.get("joint"),
                                                            "multiplier": float(mimic.get("multiplier", 1)),
                                                            "offset": float(mimic.get("offset", 0))}})
    meshes = re.findall(r'filename="file://([^"]+)"', ET.tostring(robot, encoding="unicode"))
    absent = sorted({m for m in meshes if not Path(m).exists()})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robot.urdf").write_text(ET.tostring(robot, encoding="unicode"), encoding="utf-8")
    (out_dir / "robot_joints.json").write_text(json.dumps({"root": roots, "joints": joints}, indent=1), encoding="utf-8")
    # robot_state_publisher 매개변수 파일 (JSON 은 YAML 로도 읽힘)
    (out_dir / "rsp.yaml").write_text(json.dumps({"/**": {"ros__parameters": {
        "robot_description": ET.tostring(robot, encoding="unicode")}}}), encoding="utf-8")
    return {"urdf": out_dir / "robot.urdf", "roots": roots, "joints": joints, "meshes": len(meshes),
            "missing_meshes": absent, "missing_packages": sorted(missing)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="cobot_rg2 소스 폴더 (m0609_rg2_bringup · doosan-robot2 · onrobot-ros2)")
    ap.add_argument("--out", default=str(CACHE))
    args = ap.parse_args()
    r = build(args.src, Path(args.out))
    print(f"→ {r['urdf']}  (뿌리 링크 {r['roots']}, 움직이는 관절 {len(r['joints'])}개, 메시 {r['meshes']}개)")
    if r["missing_meshes"] or r["missing_packages"]:
        print(f"⚠️ 없는 메시 {len(r['missing_meshes'])}개, 못 찾은 패키지 {r['missing_packages']}")
        for m in r["missing_meshes"][:5]:
            print("   ", m)


if __name__ == "__main__":
    main()
