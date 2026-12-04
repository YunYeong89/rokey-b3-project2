"""Command line for acquisition, reconstruction and product registration."""

import argparse
import json
import math
from pathlib import Path
import sqlite3

from . import database
from .grasp import generate_grasps
from .reconstruction import build_model, ply_bytes
from .settings import load_settings


def parser():
    root = argparse.ArgumentParser(prog="product-scan")
    commands = root.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Save manual teaching views")
    capture.add_argument("--robot-urdf", help="Expanded URDF; save collision geometry and timestamped link TF")
    capture.add_argument("--robot-padding-mm", type=float, default=5.0,
                         help="Robot removal margin, 0..50 mm (default 5)")
    capture.add_argument("--robot-tf-prefix", default="", help="TF frame prefix before URDF link names")
    capture.add_argument('--rgbd-config', help='RGB-D topic/sync configuration; save native depth, RGB and calibration')
    preview = commands.add_parser("preview", help="Build and export for inspection")
    register = commands.add_parser("register", help="Build and register the product in SQLite")
    export = commands.add_parser("export", help="Export a registered product from SQLite")
    merge = commands.add_parser("merge", help="Align upright/flipped scans; build catalog models or observed surfaces")
    merge.add_argument("--method", choices=("model", "surface", "round"),
                       help="default: model when a product is selected, otherwise surface")
    merge.add_argument("--down-yaw-deg", type=float,
                       help="surface only: yaw hint for the flipped scan from a marker/reference")
    merge.add_argument("--yaw-free", action="store_true",
                       help="surface only: accept undetermined axial rotation when azimuth is irrelevant; keep observed geometry")
    merge.add_argument("--config", required=True)
    merge.add_argument("--config-down", help="Configuration of the flipped session if it differs")
    merge.add_argument("--up", required=True, help="Session of the upright product")
    merge.add_argument("--down", required=True, help="Session of the flipped product")
    merge.add_argument("--output", required=True)
    merge.add_argument("--camera-correction-up")
    merge.add_argument("--camera-correction-down")
    for command in (preview, merge):
        command.add_argument("--remove-robot", action="store_true",
                             help="Remove saved robot collision shapes before table removal (new captures only)")
        command.add_argument("--robot-padding-mm", type=float,
                             help="Override the saved robot removal margin, 0..50 mm")
    merge.add_argument("--allow-mismatch", action="store_true",
                       help="Inspect scans that disagree; the problems stay in summary.json")
    merge.add_argument("--assume-flipped", action="store_true",
                       help="round only: the second session was really turned over; "
                            "skip the flip check (recorded in summary.json)")
    for command in (capture, preview, register):
        command.add_argument("--config", required=True)
        command.add_argument("--session", required=True)
    for command in (capture, preview, register, merge):
        command.add_argument('--product', help='Product ID; default: saved session reference')
        command.add_argument('--catalog', help='Product catalog; default: products.toml beside --config')
    for command in (preview, register, merge):
        command.add_argument('--use-images', action='store_true',
                             help='Catalog model: RGB foreground masks, silhouette constraints and photographic color')
    preview.add_argument('--method', choices=('model', 'convex'),
                         help='default: model with product, otherwise legacy convex preview')
    products = commands.add_parser('products', aliases=['product'], help='Manage product measurements in mm')
    actions = products.add_subparsers(dest='product_action', required=True)
    for action in ('list', 'show', 'add'):
        p = actions.add_parser(action)
        p.add_argument('--catalog', default='config/products.toml')
        if action != 'list':
            p.add_argument('product_id')
        if action == 'add':
            p.add_argument('--name', required=True)
            p.add_argument('--family', choices=('can', 'box', 'cup', 'bag'), required=True)
            p.add_argument('--dimensions-mm', nargs='+', type=float, required=True,
                           help='can: D H; box/bag: W D H; cup: top-D bottom-D H')
            p.add_argument('--slack-mm', nargs=3, type=float, help='bag only: width/depth/height variation')
            p.add_argument('--seal-mm', type=float,
                           help='bag only: length of the flat seal fin at each end (default 10)')
            p.add_argument('--fit-tolerance-mm', type=float, default=6.0)
    # Preview only: a temporary correction must not reach the product database.
    preview.add_argument("--camera-correction")
    preview.add_argument("--remove-table", action="store_true",
                         help="Legacy convex: remove the support plane (automatic in model mode)")
    preview.add_argument("--skip-size-check", action="store_true",
                         help="Legacy convex only: skip the measured-size check; model agreement is always reported")
    for command in (register, export):
        command.add_argument("--db", required=True)
        command.add_argument("--sku", required=True)
        command.add_argument("--version", required=True)
    for command in (preview, export):
        command.add_argument("--output", required=True)
    return root


def run_merge(args, scan, product=None):
    from .correction import load_correction

    output = Path(args.output)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    corrections = [load_correction(path) if path else None
                   for path in (args.camera_correction_up, args.camera_correction_down)]
    down_scan = load_settings(args.config_down, product)[0] if args.config_down else None
    if args.use_images and args.method != 'model':
        raise ValueError('--use-images requires a catalog product and --method model')
    if args.method == 'model':
        if product is None:
            raise ValueError('--method model needs --product or a saved product reference')
        if (args.allow_mismatch or args.assume_flipped or args.down_yaw_deg is not None
                or args.yaw_free):
            raise ValueError('Catalog models align through their reference geometry; omit yaw/mismatch options')
        from .product_model import build_reference, export_reference
        result = build_reference([Path(args.up), Path(args.down)], [scan, down_scan or scan], product,
                                  corrections, args.remove_robot,
                                  args.robot_padding_mm / 1000 if args.robot_padding_mm is not None else None,
                                  use_images=args.use_images)
        export_reference(output, result)
        print(json.dumps(result[4], ensure_ascii=False, indent=2))
        return 0
    options = dict(down_settings=down_scan, remove_robot=args.remove_robot,
                   robot_padding_m=(args.robot_padding_mm / 1000
                                    if args.robot_padding_mm is not None else None))
    if args.method == "round":
        from .merge import merge_sessions
        if args.down_yaw_deg is not None or args.yaw_free:
            raise ValueError("--down-yaw-deg and --yaw-free require --method surface")
        model = merge_sessions(Path(args.up), Path(args.down), scan, *corrections,
                               allow_mismatch=args.allow_mismatch,
                               assume_flipped=args.assume_flipped, **options)
        note = ("Exterior solid of revolution, not the capacity. Errors shared by both "
                "scans (camera pose, depth scale) are not detected. Not for robot motion.")
    else:
        from .surface_merge import merge_surface_sessions
        if args.allow_mismatch or args.assume_flipped:
            raise ValueError("--allow-mismatch and --assume-flipped are only for --method round; "
                             "surface alignment must pass validation")
        model = merge_surface_sessions(Path(args.up), Path(args.down), scan, *corrections,
                                       down_yaw_deg=args.down_yaw_deg, yaw_free=args.yaw_free, **options)
        note = ("Observed surface reconstruction; no rotational-symmetry or convex-hull assumption. "
                "Unobserved details and absolute dimensions are not validated. Not for robot motion.")
    summary = {
        "volume_m3": model.volume_m3, **model.quality,
        "up": args.up, "down": args.down,
        "camera_correction_up": args.camera_correction_up,
        "camera_correction_down": args.camera_correction_down,
        "robot_removed": args.remove_robot,
        "robot_padding_mm": args.robot_padding_mm,
        "method": args.method, "note": note,
    }
    if product is not None:
        summary['product_reference'] = product.snapshot()
    output.mkdir(parents=True)
    (output / "mesh.ply").write_bytes(ply_bytes(model.vertices, model.faces))
    (output / "cloud.ply").write_bytes(ply_bytes(model.points))
    if args.method == "round":
        rows = "".join(f"{z:.6f},{r:.6f}\n" for z, r in zip(model.z, model.radius))
        (output / "profile.csv").write_text("height_m,radius_m\n" + rows, encoding="utf-8")
    else:
        (output / "alignment.json").write_text(json.dumps(model.alignment, indent=2), encoding="utf-8")
        (output / "cleaning.json").write_text(json.dumps(model.cleaning, indent=2), encoding="utf-8")
        (output / "rejected.ply").write_bytes(ply_bytes(model.rejected))
        (output / "cloud_up.ply").write_bytes(ply_bytes(model.up_points))
        (output / "cloud_down_aligned.ply").write_bytes(ply_bytes(model.down_points))
    text = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    if (getattr(args, "robot_padding_mm", None) is not None
            and not 0 <= args.robot_padding_mm <= 50):
        command.error("--robot-padding-mm must be between 0 and 50")
    if (args.command in ("preview", "merge") and args.robot_padding_mm is not None
            and not args.remove_robot):
        command.error("--robot-padding-mm requires --remove-robot")
    try:
        if args.command in ('products', 'product'):
            from .catalog import read_catalog, add_product, Product, FAMILIES
            if args.product_action == 'add':
                keys = FAMILIES[args.family][1]
                if len(args.dimensions_mm) != len(keys):
                    raise ValueError(f'{args.family}: --dimensions-mm order is {keys}')
                value = Product(args.product_id, args.name, args.family,
                                dict(zip(keys, args.dimensions_mm)),
                                dict(zip(keys, args.slack_mm)) if args.slack_mm else {}, args.fit_tolerance_mm,
                                args.seal_mm)
                add_product(args.catalog, value)
                print(f'Added {value.id}: {value.dimensions_mm} mm')
            else:
                catalog = read_catalog(args.catalog)
                if args.product_action == 'show':
                    if args.product_id not in catalog:
                        raise ValueError(f'Unknown product: {args.product_id}')
                    print(json.dumps(catalog[args.product_id].snapshot(), ensure_ascii=False, indent=2))
                else:
                    for value in catalog.values():
                        print(f'{value.id}\t{value.name}\t{value.family}\t{value.dimensions_mm} mm')
            return 0
        if args.command == "export":
            database.export(args.db, args.sku, args.version, args.output)
            print(f"Exported to {args.output}")
            return 0
        from .catalog import select_product, apply_product
        sessions = [args.up, args.down] if args.command == 'merge' else [args.session]
        catalog = Path(args.catalog) if args.catalog else Path(args.config).parent / 'products.toml'
        product = select_product(args.product, catalog, sessions)
        scan, gripper = load_settings(args.config, product)
        scan = apply_product(scan, product)
        if args.command == "merge":
            args.method = args.method or ('model' if product is not None else 'surface')
            return run_merge(args, scan, product)
        if args.command == "capture":
            if args.rgbd_config:
                from .rgbd import load_rgbd_settings
                from .rgbd_capture import record_rgbd
                record_rgbd(args.session, scan, load_rgbd_settings(args.rgbd_config), args.robot_urdf,
                            args.robot_padding_mm / 1000, args.robot_tf_prefix, product)
                return 0
            from .capture import record
            record(args.session, scan, args.robot_urdf,
                   args.robot_padding_mm / 1000, args.robot_tf_prefix, product=product)
            return 0
        correction = None
        if getattr(args, "camera_correction", None):
            from .correction import load_correction
            correction = load_correction(args.camera_correction)
        model_mode = product is not None and (args.command == 'register' or args.method != 'convex')
        if args.use_images and not model_mode:
            raise ValueError('--use-images needs --product or a saved product reference, using the catalog model')
        if getattr(args, 'method', None) == 'model' and product is None:
            raise ValueError('--method model needs --product or a saved product reference')
        if model_mode:
            from .product_model import build_reference, export_reference, registration_model
            result = build_reference([Path(args.session)], [scan], product, [correction],
                                      getattr(args, 'remove_robot', False),
                                      args.robot_padding_mm / 1000 if getattr(args, 'robot_padding_mm', None) is not None else None,
                                      use_images=args.use_images)
            if args.command == 'preview':
                candidates = []
                if (product.family != 'bag' and result[4]['status'] == 'reference_consistent'
                        and result[0].base_from_model[2, 2] >= math.cos(math.radians(5))):
                    candidates = generate_grasps(registration_model(result), gripper)
                result[4]['candidate_count'] = len(candidates)
                result[4]['grasp_candidates_validated'] = False
                export_reference(args.output, result)
                (Path(args.output) / 'grasps.json').write_text(json.dumps(candidates, indent=2), encoding='utf-8')
                print(json.dumps(result[4], ensure_ascii=False, indent=2))
                return 0
            model = registration_model(result)
            candidates = generate_grasps(model, gripper)
            database.register(args.db, args.sku, args.version, model, candidates, scan, gripper,
                              product_reference=product, quality=result[4])
            print(f'Registered {args.sku}/{args.version}: {len(candidates)} unvalidated candidates')
            return 0
        model = build_model(
            args.session, scan, correction=correction,
            remove_table=getattr(args, "remove_table", False),
            check_size=not getattr(args, "skip_size_check", False),
            remove_robot=getattr(args, "remove_robot", False),
            robot_padding_m=(args.robot_padding_mm / 1000
                             if getattr(args, "robot_padding_mm", None) is not None else None))
        candidates = generate_grasps(model, gripper)
        summary = {"center_m": model.center_m.tolist(), "size_m": model.size_m.tolist(),
                   "volume_m3": model.volume_m3, "candidate_count": len(candidates),
                   "best": candidates[0] if candidates else None}
        if args.command == "preview":
            summary["table_removed"] = args.remove_table
            summary["size_checked"] = not args.skip_size_check
            summary["robot_removed"] = args.remove_robot
            summary["robot_padding_mm"] = args.robot_padding_mm
        if correction is not None:
            summary["camera_correction"] = args.camera_correction
        print(json.dumps(summary, indent=2))
        if args.command == "preview":
            output = Path(args.output)
            output.mkdir(parents=True, exist_ok=False)
            (output / "cloud.ply").write_bytes(ply_bytes(model.points))
            (output / "mesh.ply").write_bytes(ply_bytes(model.vertices, model.faces))
            (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (output / "grasps.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
            return 0
        database.register(args.db, args.sku, args.version, model, candidates, scan, gripper)
        print(f"Registered {args.sku}/{args.version}: {len(candidates)} unvalidated candidates")
        return 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, ImportError) as exc:
        command.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
