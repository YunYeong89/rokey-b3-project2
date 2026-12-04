"""Automatic scan around a product: plan, preview, run.

`run` moves nothing unless --execute is given.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

from . import orbit
from .orbit_drive import Drive, DriveError, DriveSettings


def numbers(text):
    return tuple(float(v) for v in text.split(","))


def parser():
    result = argparse.ArgumentParser(prog="python -m product_scan.orbit_cli")
    commands = result.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Plan views and free moves (no robot)")
    plan.add_argument(
        "--urdf", required=True, help="Expanded URDF with gripper, camera"
    )
    plan.add_argument("--output", required=True, help="New plan file (.json)")
    size = plan.add_argument_group(
        "product size",
        "Give --product, or --diameter-mm, or --width-mm with --depth-mm; "
        "the last two also need --height-mm",
    )
    size.add_argument("--product", help="Product ID; its catalog measurements are used")
    size.add_argument(
        "--catalog", default="config/products.toml", help="Catalog for --product"
    )
    size.add_argument("--diameter-mm", type=float, help="Round product diameter")
    size.add_argument("--width-mm", type=float, help="Box: wide side")
    size.add_argument("--depth-mm", type=float, help="Box: narrow side")
    size.add_argument("--height-mm", type=float)
    plan.add_argument("--centre-mm", type=numbers, default=(400.0, 0.0))
    plan.add_argument("--table-z-mm", type=float, default=0.0)
    plan.add_argument(
        "--elevations",
        type=numbers,
        default=(60.0, 50.0, 40.0),
        help="Rings in degrees, e.g. 60,50,40",
    )
    plan.add_argument("--views", type=int, default=12, help="Views per ring")
    plan.add_argument(
        "--distances-mm",
        type=numbers,
        default=(300.0, 320.0, 340.0, 380.0),
        help="Camera distances, the first possible one is used",
    )
    plan.add_argument(
        "--look-at-height-mm",
        type=float,
        help="Height above the table to look at; default half the product",
    )
    plan.add_argument("--home", type=numbers, default=orbit.HOME_DEG)
    preview = commands.add_parser("preview", help="Summary and picture of a plan")
    preview.add_argument("--plan", required=True)
    preview.add_argument("--urdf", required=True)
    preview.add_argument("--output", required=True, help="New picture (.png)")
    run = commands.add_parser(
        "run", help="Check a plan; with --execute move and capture"
    )
    run.add_argument("--plan", required=True)
    run.add_argument("--urdf", required=True)
    run.add_argument("--execute", action="store_true", help="Really send move commands")
    run.add_argument("--mode", choices=("virtual", "real"), default="virtual")
    run.add_argument("--velocity", type=float, default=10.0, help="deg/s")
    run.add_argument("--acceleration", type=float, default=10.0, help="deg/s2")
    run.add_argument(
        "--no-step", action="store_true", help="Do not wait for Enter before every move"
    )
    run.add_argument("--namespace", default="dsr01")
    run.add_argument("--config", help="Scan configuration, needed to capture")
    run.add_argument("--session", help="New session folder; without it only moves")
    run.add_argument("--product", help="Product ID stored with the session")
    run.add_argument("--catalog", help="Default: products.toml beside --config")
    run.add_argument(
        "--rgbd-config", help="Save synchronized native Depth and RGB with calibration"
    )
    run.add_argument(
        "--robot-filter",
        action="store_true",
        help="Save robot geometry with every view",
    )
    return result


def catalog_size_mm(product):
    """Diameter of an upright cylinder around the product, and its height."""
    d = dict(product.dimensions_mm)
    for key, value in product.slack_mm.items():  # a bag may be this much larger
        d[key] += value
    if product.family == "can":
        return d["diameter"], d["height"]
    if product.family == "cup":
        return max(d["top_diameter"], d["bottom_diameter"]), d["height"]
    return float(np.hypot(d["width"], d["depth"])), d["height"]


def planning_size_mm(args):
    """Diameter and height for the plan, and how they were obtained."""
    if args.product:
        if any(
            v is not None
            for v in (args.diameter_mm, args.width_mm, args.depth_mm, args.height_mm)
        ):
            raise ValueError("--product already gives the size; omit the mm options")
        from .catalog import read_catalog

        catalog = read_catalog(args.catalog)
        if args.product not in catalog:
            raise ValueError(f"Unknown product {args.product} in {args.catalog}")
        product = catalog[args.product]
        diameter, height = catalog_size_mm(product)
        source = f"{product.family} {args.product} from {args.catalog}"
    else:
        if (args.width_mm is None) != (args.depth_mm is None):
            raise ValueError("--width-mm and --depth-mm go together")
        if (args.diameter_mm is None) == (args.width_mm is None):
            raise ValueError(
                "Give --product, or --diameter-mm, or --width-mm with --depth-mm"
            )
        if args.height_mm is None:
            raise ValueError("--height-mm is needed without --product")
        values = [args.height_mm, args.diameter_mm, args.width_mm, args.depth_mm]
        if any(v is not None and not (np.isfinite(v) and v > 0) for v in values):
            raise ValueError("Product sizes must be positive millimetres")
        height = args.height_mm
        if args.diameter_mm is not None:
            diameter, source = args.diameter_mm, "given diameter"
        else:
            diameter = float(np.hypot(args.width_mm, args.depth_mm))
            source = f"diagonal of {args.width_mm:g} x {args.depth_mm:g} mm"
    return diameter, height, source


def plan_command(args):
    if Path(args.output).exists():
        raise ValueError(f"Output already exists: {args.output}")
    diameter, height, source = planning_size_mm(args)
    print(
        f"Product for planning: diameter {diameter:.1f} mm ({source}), "
        f"height {height:g} mm"
    )
    settings = orbit.OrbitSettings(
        centre_xy=tuple(v / 1e3 for v in args.centre_mm),
        product_diameter_m=diameter / 1e3,
        product_height_m=height / 1e3,
        table_z_m=args.table_z_mm / 1e3,
        distances_m=tuple(v / 1e3 for v in args.distances_mm),
        elevations_deg=args.elevations,
        views=args.views,
        look_at_height_m=(
            None if args.look_at_height_mm is None else args.look_at_height_mm / 1e3
        ),
        home_deg=args.home,
    )
    print("Planning; this takes several minutes")
    plan = orbit.make_plan(
        orbit.ArmModel(args.urdf), settings, lambda text: print(text, flush=True)
    )
    plan.save(args.output)
    print(orbit.summary(plan))


def ask(text):
    answer = input(f"{text} - Enter = move, q = stop here: ").strip().lower()
    return answer == ""


def confirm_real(plan):
    """A person at a terminal has to confirm, a script cannot."""
    if not sys.stdin.isatty():
        raise ValueError("Real motion needs a person at a terminal")
    s = plan.settings
    print(
        "\nREAL ROBOT. Not checked by this program: cables, fixtures, people, and "
        "whether the product really stands where the plan says.\n"
        f"  product centre: X {s.centre_xy[0] * 1e3:g} Y {s.centre_xy[1] * 1e3:g} mm, "
        f"diameter {s.product_diameter_m * 1e3:g}, height {s.product_height_m * 1e3:g}, "
        f"table Z {s.table_z_m * 1e3:g} mm\n"
        "  Hold the emergency stop. Nobody inside the working range."
    )
    if input(f"Type REAL {plan.id} to continue: ").strip() != f"REAL {plan.id}":
        raise ValueError("Not confirmed; nothing was moved")


def run_command(args):
    plan = orbit.load_plan(args.plan)
    settings = DriveSettings(args.mode, args.velocity, args.acceleration)
    if args.session and not args.config:
        raise ValueError("--session needs --config")
    if args.session and args.execute and args.mode == "virtual":
        raise ValueError(
            "A virtual robot does not move the camera: its captures would be wrong"
        )
    if args.session and Path(args.session).exists():
        raise ValueError(f"Session already exists: {args.session}")
    if args.robot_filter and not args.session:
        raise ValueError("--robot-filter needs --session")
    model = orbit.ArmModel(args.urdf)
    print("Checking every move of the plan again")
    orbit.verify(plan, model)
    print(orbit.summary(plan))
    if not args.execute:
        print("Dry run: nothing was moved. Add --execute to move.")
        return 0
    if args.mode == "real":
        if args.no_step:
            raise ValueError("--no-step is for the virtual robot only")
        confirm_real(plan)
    from .orbit_drive import DoosanRobot

    robot = DoosanRobot(args.namespace)
    camera = saver = None
    try:
        drive = Drive(robot, model, plan, settings)
        drive.check_start()
        if args.session:
            saver, camera = open_capture(args)
        missed = drive.run(saver, (lambda text: True) if args.no_step else ask)
    finally:
        if camera is not None:
            camera.close()
        robot.close()
    for index in missed:
        view = plan.views[index]
        print(
            f"NOT CAPTURED: elevation {view['elevation']:g}, azimuth {view['azimuth']:g}"
        )
    print(
        f"Finished: {len(plan.reached) - len(missed)}/{len(plan.reached)} planned views"
    )
    return 1 if missed else 0


def open_capture(args):
    from .orbit_capture import RosCamera, ViewSaver
    from .robot_filter import RobotModel
    from .session import open_session
    from .settings import load_settings

    product = None
    if args.product:
        from .catalog import apply_product, select_product

        catalog = args.catalog or Path(args.config).parent / "products.toml"
        product = select_product(args.product, catalog)
    scan, _ = load_settings(args.config, product)
    if product is not None:
        scan = apply_product(scan, product)
    robot_model = RobotModel(args.urdf, 0.005) if args.robot_filter else None
    rgbd = None
    if getattr(args, "rgbd_config", None):
        from .rgbd import load_rgbd_settings
        from .rgbd_capture import RgbdCamera

        rgbd = load_rgbd_settings(args.rgbd_config)
        camera = RgbdCamera(scan, rgbd)
    else:
        camera = RosCamera(scan)
    try:
        camera.sample_after(camera.now())  # fail before the first move
        folder = open_session(args.session, scan, product, rgbd=rgbd)
    except BaseException:
        camera.close()
        raise
    return ViewSaver(camera, folder, scan, robot_model), camera


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "plan":
            plan_command(args)
        elif args.command == "preview":
            from .orbit_preview import draw

            if Path(args.output).exists():
                raise ValueError(f"Output already exists: {args.output}")
            plan = orbit.load_plan(args.plan)
            model = orbit.ArmModel(args.urdf)
            if plan.urdf_sha256 != model.digest:
                raise ValueError("The plan belongs to another URDF; plan again")
            print(orbit.summary(plan))
            draw(plan, model, args.output)
        else:
            return run_command(args)
    except (ValueError, KeyError, OSError, DriveError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Look at the robot before starting again.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
