"""After the upright and the flipped scan: correction, merge, centre of mass, grip points.

Needs no robot. Every step writes into <run>/processed/ and its outcome into
<run>/processed/summary.json; a failed step stops the steps that need its output.
The results are for review: they are not used for robot motion here.

A run planned around a measured object has its own capture settings per side
(<run>/scan_up.toml, scan_down.toml: ROI recentred on the object). A product whose
catalog dimensions came from the camera (`estimated`) is not fitted to its catalog
model: a box or bag is merged from the observed surface instead.
"""

import contextlib
import io
import json
from pathlib import Path
import traceback

import numpy as np

ROUND = ("can", "cup")  # rotationally symmetric: profile merge
MODEL = ("box", "bag")  # catalog reference model


def run_main(main, argv, log):
    """Run a command line entry point, keep its output, return its exit code."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = main([str(a) for a in argv])
        except SystemExit as exc:  # argparse errors
            code = exc.code if isinstance(exc.code, int) else 1
        except Exception:
            traceback.print_exc()
            code = 1
    text = out.getvalue()
    log(text.rstrip())
    return int(code or 0), text


def axes(summary):
    """Up and front of a catalog model mesh, from base_from_model (z and y)."""
    rotation = np.asarray(summary["base_from_model"], float)[:3, :3]
    return rotation[:, 2].tolist(), rotation[:, 1].tolist()


def run_configs(run, settings):
    """Capture settings of the up and down sessions of a run."""
    up, down = Path(run) / "scan_up.toml", Path(run) / "scan_down.toml"
    config_up = up if up.is_file() else Path(settings.scan_config)
    return config_up, down if down.is_file() else config_up


def process_run(run, product_id, settings, log=print):
    from .catalog import read_catalog

    run = Path(run)
    out = run / "processed"
    out.mkdir()
    steps, problems = {}, []
    summary = dict(
        product_id=product_id,
        run=str(run),
        status="failed",
        steps=steps,
        problems=problems,
        note="For review; not for robot motion.",
    )
    lines = []

    def note(text):
        lines.append(text)
        log(text)

    try:
        product = read_catalog(settings.catalog)[product_id]
        up, down = run / "up", run / "down"
        config_up, config_down = run_configs(run, settings)

        # 1. one camera mounting correction from both sessions
        correction = out / "camera_correction.json"
        try:
            from .view_registration import build

            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                result = build([up, down])
            note(buffer.getvalue().rstrip())
            correction.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            steps["correction"] = dict(
                ok=True,
                file=correction.name,
                shift_mm=result["shift_mm"],
                rotation_deg=result["rotation_deg"],
            )
        except ValueError as exc:
            correction = None
            steps["correction"] = dict(ok=False, error=str(exc))
            problems.append(f"no camera correction: {exc}")

        # 2. merge the two scans
        from .cli import main as scan_main

        merged = out / "merge"
        argv = [
            "merge",
            "--config",
            config_up,
            *(["--config-down", config_down] if config_down != config_up else []),
            "--catalog",
            settings.catalog,
            "--up",
            up,
            "--down",
            down,
            "--output",
            merged,
        ]
        if product.family in ROUND:
            argv += ["--method", "round", "--allow-mismatch"]
            if settings.assume_flipped:
                argv.append("--assume-flipped")
        elif product.family in MODEL and product.estimated:
            argv += ["--method", "surface"]
        elif product.family in MODEL:
            argv += ["--product", product_id]
        else:
            raise ValueError(f"No merge for family {product.family}")
        if correction is not None:
            argv += [
                "--camera-correction-up",
                correction,
                "--camera-correction-down",
                correction,
            ]
        if settings.robot_filter:
            argv.append("--remove-robot")
        code, _ = run_main(scan_main, argv, note)
        mesh = merged / "mesh.ply"
        steps["merge"] = dict(
            ok=code == 0 and mesh.is_file(),
            method=argv[argv.index("--method") + 1] if "--method" in argv else "model",
        )
        if not steps["merge"]["ok"]:
            raise ValueError("Merge failed; see processed/log.txt")
        merge_summary = json.loads((merged / "summary.json").read_text())
        problems += [f"merge: {p}" for p in merge_summary.get("problems", [])]
        if merge_summary.get("status") == "review_required":
            problems.append("merge: the model does not match the observations well")
        upward, front = (
            axes(merge_summary)
            if product.family not in ROUND and "base_from_model" in merge_summary
            else ([0, 0, 1], [1, 0, 0])
        )

        # 3. centre of mass, 4. grip points (front horizontal, top vertical)
        from .grip_point import main as grip_main
        from .mass_center import main as mass_main

        code, _ = run_main(
            mass_main,
            ["--mesh", mesh, "--up", *upward, "--output", out / "mass_center.json"],
            note,
        )
        steps["mass_center"] = dict(ok=code == 0)
        for kind in ("front", "top"):
            code, _ = run_main(
                grip_main,
                [
                    "--mesh",
                    mesh,
                    "--id",
                    product_id,
                    "--config",
                    config_up,
                    "--catalog",
                    settings.catalog,
                    "--front",
                    *front,
                    "--up",
                    *upward,
                    f"--{kind}-only",
                    "--output",
                    out / f"grip_{kind}.json",
                ],
                note,
            )
            found = None
            if code == 0:
                found = (
                    json.loads((out / f"grip_{kind}.json").read_text()).get("grasp")
                    != "none"
                )
            steps[f"grip_{kind}"] = dict(ok=code == 0, found=found)
        failed = [
            name
            for name, step in steps.items()
            if not step["ok"] and name != "correction"
        ]
        summary["status"] = "failed" if failed else ("review" if problems else "ok")
    except Exception as exc:
        summary["error"] = str(exc)
        note(traceback.format_exc())
    finally:
        (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    return summary
