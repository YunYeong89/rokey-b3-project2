"""Picture of a plan for inspection before any robot is moved."""

import numpy as np


def draw(plan, model, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError(
            "The preview needs matplotlib (pip install matplotlib)"
        ) from exc
    s = plan.settings
    blue, grey, ink = "#2a78d6", "#8a8984", "#0b0b0b"
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.6), facecolor="#fcfcfb")
    top, side, joints = axes
    target = s.target * 1e3
    poses = [
        (m["view"], model.camera_pose(np.radians(m["joints_deg"])))
        for m in plan.moves
        if m["view"] is not None
    ]
    from .orbit import camera_pose

    missing = [
        camera_pose(s.target, s.distances_m[0], v["elevation"], v["azimuth"])
        for v in plan.views
        if v["state"] != "planned"
    ]
    ok = np.array([p[:3, 3] for _, p in poses]) * 1e3
    top.plot(ok[:, 0], ok[:, 1], color=blue, lw=0.8, alpha=0.4)
    radius = s.product_diameter_m * 500
    for axis, k, name in ((top, 1, "Y"), (side, 2, "Z")):
        axis.scatter(
            ok[:, 0], ok[:, k], s=34, color=blue, label="planned view", zorder=3
        )
        for (_, pose), p in zip(poses, ok):
            d = pose[:3, 2] * 60
            axis.plot([p[0], p[0] + d[0]], [p[k], p[k] + d[k]], color=blue, lw=1)
        if missing:
            m = np.array([p[:3, 3] for p in missing]) * 1e3
            axis.scatter(
                m[:, 0], m[:, k], s=40, marker="x", color=grey, label="not possible"
            )
        axis.scatter([0], [0], marker="s", s=60, color=ink, label="robot base")
        axis.set_aspect("equal")
        axis.set_xlabel("BASE X (mm)")
        axis.set_ylabel(f"BASE {name} (mm)")
    top.add_patch(plt.Circle(target[:2], radius, color="#d8d7d2"))
    side.add_patch(
        plt.Rectangle(
            (target[0] - radius, s.table_z_m * 1e3),
            2 * radius,
            s.product_height_m * 1e3,
            color="#d8d7d2",
        )
    )
    side.axhline(s.table_z_m * 1e3, color=grey, lw=1)
    top.set_title("Seen from above", loc="left")
    side.set_title("Seen from the side", loc="left")
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    values = np.array([m["joints_deg"] for m in plan.moves])
    for i in range(6):
        joints.plot(values[:, i], lw=1.6, label=f"J{i + 1}", color=f"C{i}")
    joints.set_title("Joint angle per move", loc="left")
    joints.set_xlabel("move")
    joints.set_ylabel("deg")
    joints.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=6, frameon=False
    )
    for axis in axes:
        axis.set_facecolor("#fcfcfb")
        axis.grid(color="#e1e0d9", lw=0.6)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.suptitle(f"Plan {plan.id}: {len(plan.reached)}/{len(plan.views)} views")
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)
