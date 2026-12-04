"""Grip point of a product: where the pad centre goes, from the mesh and the CM.

The product stands upright. Its frame: origin at the bottom centre, z up, x out of
the front face, y across. A front grasp approaches along -x with the fingers closing
along y. A top grasp comes down along -z and closes along x (front to back).

Search for a front grasp: from the centre of mass plus a margin upwards, then a short
way below. A product that cannot be held from the front is tried from the top.
Either kind can also be asked for alone (`--front-only`, `--top-only`).
Nothing here moves a robot; the result is a plain dictionary in millimetres.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tomllib

import numpy as np

from .mass_center import centre_of_mass, hull, load

STEP_MM = 0.5  # height resolution inside a pad band
SEARCH_STEP_MM = 1.0
CONTACT_MM = 0.5  # points this close to the outermost one count as the contact

# OnRobot RG2 datasheet v1.8: largest workpiece height from the fingertip (mm) by the
# grip width (mm), read from its graph (about +-1 mm). Deeper parts trip the safety
# switch. Beyond 100 mm the last slope continues.
RG2_HEIGHT_LIMIT_MM = (
    (10, 64.0),
    (15, 57.0),
    (20, 51.5),
    (25, 50.3),
    (30, 50.0),
    (40, 49.0),
    (50, 48.0),
    (60, 45.0),
    (70, 43.0),
    (80, 41.0),
    (90, 39.0),
    (100, 36.5),
)


def reach(gripper, width_m):
    """How deep (m) the product may reach between the fingers at this width."""
    limit = gripper.finger_reach_m
    if gripper.model.lower() == "rg2":
        w, h = np.array(RG2_HEIGHT_LIMIT_MM).T
        width = width_m * 1000
        curve = np.interp(width, w, h)
        if width > w[-1]:
            curve = h[-1] + (width - w[-1]) * (h[-1] - h[-2]) / (w[-1] - w[-2])
        limit = min(limit, curve / 1000)
    return limit - gripper.palm_margin_m


@dataclass(frozen=True)
class Gripper:
    """Parallel gripper, in metres. Names as in the [gripper] table of scan.toml."""

    max_open_m: float
    min_open_m: float
    finger_reach_m: float
    pad_length_m: float  # along the finger
    pad_width_m: float  # across the finger
    open_margin_m: float
    palm_margin_m: float
    contact_gap_m: float
    floor_margin_m: float
    model: str = ""

    def __post_init__(self):
        values = [v for k, v in vars(self).items() if k != "model"]
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Gripper values must be finite and not negative")
        if min(self.pad_length_m, self.pad_width_m, self.finger_reach_m) <= 0:
            raise ValueError("Pad size and finger reach must be positive")
        if self.min_open_m >= self.max_open_m - 2 * self.open_margin_m:
            raise ValueError("The gripper has no usable opening")
        if self.finger_reach_m <= self.palm_margin_m:
            raise ValueError("Finger reach must exceed the palm margin")


def read_gripper(path):
    with Path(path).open("rb") as stream:
        table = tomllib.load(stream).get("gripper")
    if not isinstance(table, dict):
        raise ValueError(f"{path} has no [gripper] table")
    fields = Gripper.__dataclass_fields__
    return Gripper(**{k: v for k, v in table.items() if k in fields})


@dataclass(frozen=True)
class Search:
    above_cm_mm: float = 5.0  # first height tried above the CM
    below_cm_mm: float = 15.0  # how far below the CM the fallback looks
    top_edge_mm: float = 3.0  # top grasp: pad starts this far below the top

    def __post_init__(self):
        values = list(vars(self).values())
        if not np.isfinite(values).all() or min(values) < 0:
            raise ValueError("Search distances must be finite and not negative")


# --- product frame ----------------------------------------------------------


def frame(mesh, front=(1, 0, 0), up=(0, 0, 1)):
    """Rotation rows (x, y, z) and origin that put the mesh into the product frame."""
    up = np.asarray(up, float)
    front = np.asarray(front, float)
    if up.shape != (3,) or front.shape != (3,):
        raise ValueError("front and up need three values")
    if (
        not np.isfinite([*up, *front]).all()
        or min(map(np.linalg.norm, (up, front))) == 0
    ):
        raise ValueError("front and up must be non-zero directions")
    z = up / np.linalg.norm(up)
    x = front - (front @ z) * z
    if np.linalg.norm(x) < 1e-6 * np.linalg.norm(front):
        raise ValueError("front must not be parallel to up")
    x /= np.linalg.norm(x)
    rows = np.array([x, np.cross(z, x), z])
    local = mesh.vertices[np.unique(mesh.faces)] @ rows.T
    low, high = local.min(axis=0), local.max(axis=0)
    centre = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
    return rows, rows.T @ centre


def section(triangles, height):
    """Points where the plane z = height cuts the triangles (product frame)."""
    z = triangles[:, :, 2] - height
    points = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za, zb = z[:, a], z[:, b]
        cross = (za < 0) != (zb < 0)
        t = (za[cross] / (za[cross] - zb[cross]))[:, None]
        pa, pb = triangles[cross, a], triangles[cross, b]
        points.append(pa + t * (pb - pa))
    return np.concatenate(points)


# --- one candidate ------------------------------------------------------------


def band(triangles, low, high):
    heights = np.arange(low, high + 1e-9, STEP_MM / 1000)
    return [section(triangles, h) for h in np.unique(np.r_[heights, high])]


def check_front(triangles, height, top, gripper):
    """None and the measurements if the pad centre at `height` holds; else a reason."""
    g = gripper
    half = g.pad_width_m / 2
    if height - half < g.floor_margin_m:
        return "pad too close to the table", None
    cuts = band(triangles, height - half, height + half)
    if any(len(c) < 3 for c in cuts):
        return "pad not fully on the side", None
    widths = np.array([np.ptp(c[:, 1]) for c in cuts])
    middle = section(triangles, height)
    width = float(np.ptp(middle[:, 1]))
    opening = float(widths.max()) + 2 * g.open_margin_m
    if width < g.min_open_m or width <= 0:
        return "too narrow", None
    if opening > g.max_open_m:
        return "too wide", None
    if np.ptp(widths) > 2 * g.contact_gap_m:
        return "side too slanted or uneven under the pad", None
    # The pads touch the outermost points; the fingers must reach them from the front.
    front = max(float(c[:, 0].max()) for c in cuts)
    low, high = -np.inf, np.inf
    for sign in (1, -1):
        y = sign * middle[:, 1]
        x = middle[y >= y.max() - CONTACT_MM / 1000, 0]
        low, high = max(low, x.min()), min(high, x.max())
    if low > high:
        return "the two sides touch at different depths", None
    # A flat side: the whole pad as far forward as possible. A curved side: its crest.
    if high - low >= g.pad_length_m:
        contact = high - g.pad_length_m / 2
    else:
        contact = (low + high) / 2
    insertion = front - contact + g.pad_length_m / 2
    if insertion > reach(g, width):
        return "contact too deep for the fingers", None
    return None, {
        "width": width,
        "opening": opening,
        "insertion": insertion,
        "contact_x": float(contact),
        "unevenness": float(np.ptp(widths)),
    }


def check_top(triangles, top, gripper, search):
    g = gripper
    high = top - search.top_edge_mm / 1000
    low = high - g.pad_length_m
    centre = (low + high) / 2
    insertion = top - low
    if low < g.floor_margin_m:
        return "product too short for a top grasp", None, centre
    cuts = band(triangles, low, high)
    if any(len(c) < 3 for c in cuts):
        return "pad not fully on the side", None, centre
    widths = np.array([np.ptp(c[:, 0]) for c in cuts])
    across = min(float(np.ptp(c[:, 1])) for c in cuts)
    width = float(np.ptp(section(triangles, centre)[:, 0]))
    opening = float(widths.max()) + 2 * g.open_margin_m
    if width < g.min_open_m or width <= 0:
        return "too narrow", None, centre
    if opening > g.max_open_m:
        return "too thick front to back", None, centre
    if np.ptp(widths) > 2 * g.contact_gap_m:
        return "side too slanted or uneven under the pad", None, centre
    if across < g.pad_width_m:
        return "narrower than the pad", None, centre
    if insertion > reach(g, width):
        return "fingers too short for a top grasp", None, centre
    return (
        None,
        {
            "width": width,
            "opening": opening,
            "insertion": insertion,
            "unevenness": float(np.ptp(widths)),
        },
        centre,
    )


# --- search -------------------------------------------------------------------


def grip_point(
    mesh,
    gripper,
    search=Search(),
    front=(1, 0, 0),
    up=(0, 0, 1),
    product_id=None,
    allow_top=True,
    allow_front=True,
):
    """Result dictionary in millimetres in the product frame."""
    if not (allow_front or allow_top):
        raise ValueError("Allow a front or a top grasp")
    rows, origin = frame(mesh, front, up)
    vertices = (mesh.vertices - origin) @ rows.T
    triangles = vertices[mesh.faces]
    top = float(vertices[np.unique(mesh.faces), 2].max())
    centre = (np.asarray(centre_of_mass(mesh)["centre_of_mass_m"]) - origin) @ rows.T
    cm = float(centre[2])
    step = SEARCH_STEP_MM / 1000
    start = cm + search.above_cm_mm / 1000
    above = np.arange(start, top + 1e-9, step)
    below = np.arange(start - step, cm - search.below_cm_mm / 1000 - 1e-9, -step)
    tried = {}
    result = None
    for side, heights in (("above", above), ("below", below)) if allow_front else ():
        for height in heights:
            reason, found = check_front(triangles, height, top, gripper)
            if reason:
                tried[reason] = tried.get(reason, 0) + 1
                continue
            result = ("front_horizontal", side, float(height), found)
            break
        if result:
            break
    top_reason = None
    if result is None and allow_top:
        top_reason, found, height = check_top(triangles, top, gripper, search)
        if found:
            result = ("top_vertical", "above", height, found)
    mm = lambda v: round(float(v) * 1000, 2)  # noqa: E731
    out = {
        "product_id": product_id,
        "unit": "mm",
        "frame": "product: origin bottom centre, x front, y across, z up",
        "cm": [mm(v) for v in centre],
        "height": mm(top),
        "size": [mm(v) for v in np.ptp(vertices[np.unique(mesh.faces)], axis=0)],
    }
    if result is None:
        reasons = sorted(tried.items(), key=lambda item: -item[1])
        parts = ["no stable front grasp near the CM"] if allow_front else []
        if allow_top:
            parts.append(f"top grasp: {top_reason}")
        out.update(grasp="none", reason="; ".join(parts))
        if allow_front:
            out["rejected_heights"] = dict(reasons)
    else:
        kind, side, height, found = result
        point = np.array([0.0, 0.0, height])
        if kind == "front_horizontal":
            point[0] = found["contact_x"]
            closing, approach = [0, 1, 0], [-1, 0, 0]
        else:
            closing, approach = [1, 0, 0], [0, 0, -1]
        offset = height - cm
        out.update(
            grasp=kind,
            grip_point=[mm(v) for v in point],
            grip_height=mm(height),
            offset_from_cm=mm(offset),
            side_of_cm="above" if offset >= 0 else "below",
            grip_width=mm(found["width"]),
            opening=mm(found["opening"]),
            insertion=mm(found["insertion"]),
            unevenness=mm(found["unevenness"]),
            approach=approach,
            closing_axis=closing,
            reason=(
                "front grasp found "
                + ("above the CM" if side == "above" else "only below the CM")
                if kind == "front_horizontal"
                else (
                    "front grasp impossible, top grasp"
                    if allow_front
                    else "top grasp requested"
                )
            ),
        )
    out["product_frame_in_mesh"] = {
        "origin_m": origin.tolist(),
        "x": rows[0].tolist(),
        "y": rows[1].tolist(),
        "z": rows[2].tolist(),
    }
    out["assumption"] = (
        "Uniform density, product upright at rest. Grip point is the pad centre. "
        "Shelf, neighbours and robot reach are not checked."
    )
    return out


# --- catalog reference meshes -----------------------------------------------


def reference_mesh(product, segments=256):
    """Closed mesh in the product frame from catalog dimensions (mm)."""
    d = {k: v / 1000 for k, v in product.dimensions_mm.items()}
    if product.family == "box":
        # Catalog: width across the front, depth front to back.
        x, y = d["depth"] / 2, d["width"] / 2
        points = [
            [sx * x, sy * y, z]
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (0, d["height"])
        ]
    elif product.family in ("can", "cup"):
        if product.family == "can":
            low = high = d["diameter"] / 2
        else:
            low, high = d["bottom_diameter"] / 2, d["top_diameter"] / 2
        a = np.arange(segments) * 2 * np.pi / segments
        ring = np.c_[np.cos(a), np.sin(a)]
        points = np.vstack(
            [
                np.c_[ring * low, np.zeros(segments)],
                np.c_[ring * high, np.full(segments, d["height"])],
            ]
        )
    elif product.family == "bag":
        # Pillow: seals across y, puffed through x (the front), bottom seal on z = 0.
        from .mass_center import Mesh, prepare
        from .pillow import mesh

        dims = [d["width"], d["depth"], d["height"]]
        vertices, faces = mesh(dims, product.seal_m)
        vertices = vertices[:, [1, 0, 2]] + [0, 0, d["height"] / 2]
        result = prepare(vertices, faces)  # the axis swap mirrors: re-orients outward
        note = "catalog pillow bag: idealised puff, folds and lean are not modelled"
        return Mesh(result.vertices, result.faces, (*result.notes, note))
    else:
        raise ValueError(f"No reference grip shape for the family {product.family}")
    return hull(np.asarray(points, float))


def parse(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m product_scan.grip_point",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", help="Closed mesh in metres (.ply)")
    source.add_argument("--product", help="Product ID: catalog dimensions only")
    parser.add_argument("--catalog", default="config/products.toml")
    parser.add_argument("--config", default="config/scan.toml", help="[gripper] table")
    parser.add_argument("--id", help="Product ID written into the result")
    parser.add_argument("--front", type=float, nargs=3, default=(1, 0, 0))
    parser.add_argument("--up", type=float, nargs=3, default=(0, 0, 1))
    parser.add_argument("--above-mm", type=float, default=Search.above_cm_mm)
    parser.add_argument("--below-mm", type=float, default=Search.below_cm_mm)
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--front-only", action="store_true", help="Never a top grasp")
    only.add_argument("--top-only", action="store_true", help="Only a top grasp")
    parser.add_argument("--output", help="New result file (.json)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    try:
        if args.output and Path(args.output).exists():
            raise ValueError(f"Output already exists: {args.output}")
        gripper = read_gripper(args.config)
        if args.product:
            from .catalog import read_catalog

            catalog = read_catalog(args.catalog)
            if args.product not in catalog:
                raise ValueError(f"Unknown product: {args.product}")
            mesh = reference_mesh(catalog[args.product])
            source = f"catalog {args.product}"
        else:
            mesh = load(args.mesh)
            source = args.mesh
        result = grip_point(
            mesh,
            gripper,
            Search(args.above_mm, args.below_mm),
            args.front,
            args.up,
            args.id or args.product,
            allow_top=not args.front_only,
            allow_front=not args.top_only,
        )
        result["source"] = source
        result["gripper"] = {k: v for k, v in vars(gripper).items()}
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            with Path(args.output).open("x", encoding="utf-8") as stream:
                stream.write(text)
        print(text)
    except (ValueError, OSError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
