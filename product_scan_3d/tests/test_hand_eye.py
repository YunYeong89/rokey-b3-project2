import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan import calibration, hand_eye
from product_scan.correction import load_correction
from product_scan.session import read_views
from test_correction import ERROR, SCAN, make_session

URDF = """<robot name="r">
  <link name="link_5"/><link name="link_6"/><link name="tool0"/><link name="camera_link"/>
  <link name="camera_depth_frame"/><link name="camera_depth_optical_frame"/>
  <link name="camera_color_frame"/><link name="camera_color_optical_frame"/>
  <joint name="joint_6" type="revolute"><parent link="link_5"/><child link="link_6"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="tool" type="fixed"><parent link="link_6"/><child link="tool0"/>
    <origin xyz="0 0 0" rpy="3.1415926535 -1.570796327 0"/></joint>
  <joint name="mount" type="fixed"><parent link="tool0"/><child link="camera_link"/>
    <origin xyz="0.05 -0.02 0.06" rpy="0 0.3 1.5708"/></joint>
  <joint name="depth" type="fixed"><parent link="camera_link"/>
    <child link="camera_depth_frame"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>
  <joint name="depth_optical" type="fixed"><parent link="camera_depth_frame"/>
    <child link="camera_depth_optical_frame"/>
    <origin xyz="0 0 0" rpy="-1.5707963267948966 0 -1.5707963267948966"/></joint>
  <joint name="color" type="fixed"><parent link="camera_link"/>
    <child link="camera_color_frame"/><origin xyz="0 0.015 0" rpy="0 0 0"/></joint>
  <joint name="color_optical" type="fixed"><parent link="camera_color_frame"/>
    <child link="camera_color_optical_frame"/>
    <origin xyz="0 0 0" rpy="-1.5707963267948966 0 -1.5707963267948966"/></joint>
</robot>
"""
TCP = [0.0, 0.0, 255.0, 0.0, 0.0, 0.0]  # finger tip, as set on the controller


@pytest.fixture
def urdf(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text(URDF)
    return path


def hand_eye_for(urdf, error=ERROR, tcp=TCP):
    """tcp_from_color (mm) that makes the hand-eye correction equal to `error`."""
    l6_depth = hand_eye.urdf_transform(urdf, "link_6", hand_eye.DEPTH_FRAME)
    l6_color = hand_eye.urdf_transform(urdf, "link_6", hand_eye.COLOR_FRAME)
    color_from_depth = np.linalg.inv(l6_color) @ l6_depth
    l6_tcp = hand_eye.posx_matrix(tcp)
    tcp_from_color = (
        np.linalg.inv(l6_tcp) @ l6_depth @ error @ np.linalg.inv(color_from_depth)
    )
    tcp_from_color[:3, 3] *= 1000
    return tcp_from_color


def save(tmp_path, matrix, name="T_gripper2camera.npy"):
    path = tmp_path / name
    np.save(path, matrix)
    return path


# --- conventions -----------------------------------------------------------------


def test_tcp_uses_doosan_zyz_in_millimetres():
    m = hand_eye.posx_matrix([10, -20, 255, 30, 40, 50])
    rz = lambda a: Rotation.from_euler("z", a, degrees=True).as_matrix()  # noqa: E731
    ry = lambda a: Rotation.from_euler("y", a, degrees=True).as_matrix()  # noqa: E731
    assert np.allclose(m[:3, :3], rz(30) @ ry(40) @ rz(50))
    assert np.allclose(m[:3, 3], [0.010, -0.020, 0.255])


def test_urdf_chain_multiplies_fixed_joints(urdf):
    l6_cam = hand_eye.urdf_transform(urdf, "link_6", "camera_link")
    tool = np.eye(4)
    tool[:3, :3] = Rotation.from_euler(
        "xyz", [3.1415926535, -1.570796327, 0]
    ).as_matrix()
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler("xyz", [0, 0.3, 1.5708]).as_matrix()
    mount[:3, 3] = [0.05, -0.02, 0.06]
    assert np.allclose(l6_cam, tool @ mount)


def test_moving_joints_and_unknown_frames_are_refused(urdf):
    with pytest.raises(ValueError, match="moving joint"):
        hand_eye.urdf_transform(urdf, "link_5", hand_eye.DEPTH_FRAME)
    with pytest.raises(ValueError, match="not below"):
        hand_eye.urdf_transform(urdf, "link_6", "nowhere")


@pytest.mark.parametrize(
    "scale, unit, message",
    [(0.001, "mm", "looks like metres"), (1.0, "m", "looks like millimetres")],
)
def test_wrong_unit_is_refused(tmp_path, urdf, scale, unit, message):
    matrix = hand_eye_for(urdf)
    matrix[:3, 3] *= scale
    with pytest.raises(ValueError, match=message):
        hand_eye.read_matrix(save(tmp_path, matrix), unit)


def test_a_matrix_that_is_not_rigid_is_refused(tmp_path):
    matrix = np.eye(4)
    matrix[0, 0] = 1.1
    matrix[:3, 3] = [30, 70, -230]
    with pytest.raises(ValueError, match="not a rotation"):
        hand_eye.read_matrix(save(tmp_path, matrix))


# --- the correction -------------------------------------------------------------


def test_correction_is_the_mount_error_of_the_saved_poses(tmp_path, urdf):
    path = save(tmp_path, hand_eye_for(urdf))
    result = hand_eye.build(path, TCP, urdf)
    assert np.allclose(result["matrix"], ERROR, atol=1e-9)
    assert (
        result["method"] == "hand_eye"
        and result["camera_frame"] == "camera_depth_optical_frame"
    )
    assert result["hand_eye"]["tcp_mm_deg"] == TCP


def test_tcp_implied_by_the_mount_matches_when_urdf_is_right(tmp_path, urdf):
    path = save(tmp_path, hand_eye_for(urdf, error=np.eye(4)))
    result = hand_eye.build(path, TCP, urdf)
    assert np.allclose(result["matrix"], np.eye(4), atol=1e-9)
    assert np.allclose(result["tcp_implied_by_urdf_mount_mm"], TCP[:3], atol=1e-6)


def test_a_wrong_tcp_is_refused(tmp_path, urdf):
    path = save(tmp_path, hand_eye_for(urdf))
    with pytest.raises(ValueError, match="Check the TCP"):
        hand_eye.build(path, [0, 0, 155, 0, 0, 0], urdf)


def test_saved_scans_line_up_with_the_hand_eye_correction(tmp_path, urdf):
    session = make_session(tmp_path / "scan")
    result = hand_eye.build(save(tmp_path, hand_eye_for(urdf)), TCP, urdf)
    (tmp_path / "hand_eye.json").write_text(json.dumps(result))
    correction = load_correction(tmp_path / "hand_eye.json")
    assert correction.files is None
    planes, _, _ = calibration.read_planes(session)
    before = np.ptp(calibration.heights(planes, np.eye(4)))
    after = np.ptp(calibration.heights(planes, correction.matrix))
    assert before > 0.01 and after < 0.001
    frames, _ = read_views(session, SCAN, correction)  # any capture name
    assert len(frames) == 12


def test_hand_eye_correction_keeps_its_camera_frame(tmp_path, urdf):
    result = hand_eye.build(save(tmp_path, hand_eye_for(urdf)), TCP, urdf)
    (tmp_path / "hand_eye.json").write_text(json.dumps(result))
    other = make_session(tmp_path / "other", frame="camera_color_optical_frame")
    with pytest.raises(ValueError, match="another camera frame"):
        read_views(other, SCAN, load_correction(tmp_path / "hand_eye.json"))


# --- command line ---------------------------------------------------------------


def test_command_makes_once_and_checks(tmp_path, urdf, capsys):
    matrix = save(tmp_path, hand_eye_for(urdf))
    out = tmp_path / "hand_eye.json"
    make = ["make", "--matrix", str(matrix), "--urdf", str(urdf), "--output", str(out)]
    make += ["--tcp-mm-deg", *map(str, TCP)]
    assert hand_eye.main(make) == 0
    before = out.read_text()
    assert hand_eye.main(make) == 1 and out.read_text() == before
    session = make_session(tmp_path / "scan")
    capsys.readouterr()
    assert (
        hand_eye.main(["check", "--correction", str(out), "--session", str(session)])
        == 0
    )
    line = capsys.readouterr().out
    assert "table range" in line and "->" in line


def test_check_refuses_a_temporary_correction(tmp_path, capsys):
    session = make_session(tmp_path / "scan")
    temporary = tmp_path / "temporary.json"
    temporary.write_text(json.dumps(calibration.build(session, [])))
    args = ["check", "--correction", str(temporary), "--session", str(session)]
    assert hand_eye.main(args) == 1
    assert "hand-eye" in capsys.readouterr().err
