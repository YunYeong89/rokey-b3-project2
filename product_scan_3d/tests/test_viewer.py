import numpy as np

from product_scan.planar import apply_planar
from product_scan.viewer import main
from test_correction import make_session


def test_relative_paths_follow_the_given_root(tmp_path, capsys):
    make_session(tmp_path / "session", error=np.eye(4))
    arguments = ["--session", "session", "--all", "--remove-table", "--info"]
    assert main(arguments + ["--output", "out.ply"], root=tmp_path) == 0
    assert (tmp_path / "out.ply").read_text().startswith("ply\n")
    assert "좌표계" in capsys.readouterr().out


def test_output_is_never_overwritten(tmp_path):
    make_session(tmp_path / "session", error=np.eye(4))
    (tmp_path / "out.ply").write_text("keep")
    arguments = ["--session", "session", "--info", "--output", "out.ply"]
    assert main(arguments, root=tmp_path) == 1
    assert (tmp_path / "out.ply").read_text() == "keep"


def test_planar_keeps_height():
    points = np.random.default_rng(0).random((20, 3))
    moved = apply_planar(points, [0.01, 0.02, 0.1], np.zeros(2))
    assert np.array_equal(moved[:, 2], points[:, 2])
