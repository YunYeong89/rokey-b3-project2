"""Centre of mass of a scanned product from its mesh.

A mesh contains no mass. The result holds only for the assumed distribution:

  solid      the whole volume has one density (exterior centroid)
  shell      all mass is in a thin, even skin (empty container)
  container  an even skin plus contents of one density up to a fill level
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    notes: tuple = ()


def weld(vertices, tolerance_m=1e-7):
    """Join equal vertices; PLY files may repeat them for every triangle."""
    keys = np.round(np.asarray(vertices) / tolerance_m).astype(np.int64)
    _, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return np.asarray(vertices, dtype=float)[first], index.reshape(-1)


def parts_of(faces, count):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = faces[:, [0, 1, 2]].ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(count, count))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def prepare(vertices, faces):
    """Checked, outward oriented mesh. Open meshes raise ValueError."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices must be finite Nx3 coordinates")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
        raise ValueError("Mesh has no closed surface")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Mesh faces refer to missing vertices")
    vertices, index = weld(vertices)
    faces = index[faces]
    degenerate = (faces == np.roll(faces, 1, axis=1)).any(axis=1)
    faces = faces[~degenerate]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    shared, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if len(shared) == 0 or (counts == 1).any():
        raise ValueError(
            f"Mesh is open ({int((counts == 1).sum())} boundary edges): it encloses no "
            "volume. Use a closed mesh, or --allow-hull for a rough estimate"
        )
    if (counts != 2).any():
        raise ValueError("Mesh has edges shared by more than two triangles")
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("Mesh triangles are not oriented consistently")
    part = parts_of(faces, len(vertices))
    notes, volumes = [], {}
    for p in np.unique(part):
        volumes[p] = tetrahedra(vertices, faces[part == p], vertices[0])[0].sum()
    if len(volumes) > 1:
        raise ValueError(
            f"Mesh has {len(volumes)} separate parts; which of them are cavities or "
            "noise is unknown. Keep one closed part"
        )
    volume = next(iter(volumes.values()))
    size = np.ptp(vertices[np.unique(faces)], axis=0)
    if abs(volume) < 1e-6 * size.max() ** 3:
        raise ValueError("Mesh encloses no volume")
    if volume < 0:
        faces = faces[:, ::-1]
        notes.append("triangle orientation was reversed")
    if degenerate.any():
        notes.append(f"{int(degenerate.sum())} degenerate triangles ignored")
    return Mesh(vertices, faces, tuple(notes))


def hull(vertices):
    from scipy.spatial import ConvexHull

    vertices = np.asarray(vertices, dtype=float)
    result = ConvexHull(vertices)
    faces = result.simplices.copy()
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    inward = (np.cross(b - a, c - a) * result.equations[:, :3]).sum(axis=1) < 0
    faces[inward] = faces[inward][:, ::-1]
    mesh = prepare(vertices, faces)
    note = "convex hull of an open mesh: recesses are filled, outliers enlarge it"
    return Mesh(mesh.vertices, mesh.faces, (*mesh.notes, note))


def tetrahedra(vertices, faces, apex):
    """Signed volumes and centroids of the tetrahedra between faces and apex."""
    a, b, c = (vertices[faces[:, k]] - apex for k in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    return volume, apex + (a + b + c) / 4


def solid(mesh):
    """(volume, centroid) of the enclosed space."""
    apex = mesh.vertices.mean(axis=0)  # near the body: keeps rounding errors small
    volume, centre = tetrahedra(mesh.vertices, mesh.faces, apex)
    return volume.sum(), apex + volume @ (centre - apex) / volume.sum()


def shell(mesh):
    """(area, centroid) of the surface."""
    a, b, c = (mesh.vertices[mesh.faces[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    return area.sum(), area @ ((a + b + c) / 3) / area.sum()


def below(mesh, level, axis):
    """(volume, centroid) of the enclosed space below a plane across `axis`."""
    heights = (mesh.vertices @ axis)[mesh.faces] - level
    triangles = mesh.vertices[mesh.faces]
    inside = heights <= 0
    count = inside.sum(axis=1)
    pieces = [triangles[count == 3]]
    for wanted in (1, 2):
        # Turn every triangle so that the vertex on its own side comes first.
        chosen = count == wanted
        alone = inside[chosen] if wanted == 1 else ~inside[chosen]
        order = (alone.argmax(axis=1)[:, None] + np.arange(3)) % 3
        row = np.arange(len(order))[:, None]
        p, h = triangles[chosen][row, order], heights[chosen][row, order]
        t1 = (h[:, 0] / (h[:, 0] - h[:, 1]))[:, None]
        t2 = (h[:, 0] / (h[:, 0] - h[:, 2]))[:, None]
        cut1 = p[:, 0] + t1 * (p[:, 1] - p[:, 0])
        cut2 = p[:, 0] + t2 * (p[:, 2] - p[:, 0])
        if wanted == 1:
            pieces.append(np.stack([p[:, 0], cut1, cut2], axis=1))
        else:
            pieces.append(np.stack([cut1, p[:, 1], p[:, 2]], axis=1))
            pieces.append(np.stack([cut1, p[:, 2], cut2], axis=1))
    cut = np.concatenate(pieces)
    # With the apex in the cutting plane the missing lid adds no volume.
    centre = mesh.vertices.mean(axis=0)
    apex = centre + (level - centre @ axis) * axis
    volume, middle = tetrahedra(
        cut.reshape(-1, 3), np.arange(3 * len(cut)).reshape(-1, 3), apex
    )
    total = volume.sum()
    if total <= 0:
        raise ValueError("Nothing is enclosed below the fill level")
    return total, apex + volume @ (middle - apex) / total


def centre_of_mass(
    mesh, model="solid", up=(0, 0, 1), fill=None, shell_mass_g=None, content_mass_g=None
):
    up = np.asarray(up, dtype=float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError("up must be a non-zero direction")
    up = up / np.linalg.norm(up)
    volume, exterior = solid(mesh)
    details = {}
    extra = (fill, shell_mass_g, content_mass_g)
    if model != "container" and any(v is not None for v in extra):
        raise ValueError("fill level and masses belong to the container model")
    if model == "solid":
        centre = exterior
    elif model == "shell":
        centre = shell(mesh)[1]
    elif model == "container":
        if fill is None or shell_mass_g is None or content_mass_g is None:
            raise ValueError("container needs fill, shell mass and content mass")
        masses = np.array([shell_mass_g, content_mass_g], dtype=float)
        if not np.isfinite(masses).all() or masses.min() < 0 or masses.sum() <= 0:
            raise ValueError("Masses must be non-negative and not both zero")
        if not 0 < fill <= 1:
            raise ValueError("fill must be above 0 and at most 1")
        heights = mesh.vertices[np.unique(mesh.faces)] @ up
        level = heights.min() + fill * np.ptp(heights)
        skin = shell(mesh)[1]
        amount, content = (volume, exterior) if fill == 1 else below(mesh, level, up)
        centre = (masses[0] * skin + masses[1] * content) / masses.sum()
        details = {
            "shell_centre_m": skin.tolist(),
            "content_centre_m": content.tolist(),
            "content_volume_m3": float(amount),
            "total_mass_g": float(masses.sum()),
        }
    else:
        raise ValueError("model must be solid, shell or container")
    points = mesh.vertices[np.unique(mesh.faces)]
    heights = points @ up
    lo, hi = points.min(axis=0), points.max(axis=0)
    height = float(centre @ up - heights.min())
    return {
        "model": model,
        "centre_of_mass_m": centre.tolist(),
        "height_above_bottom_m": height,
        "height_ratio": height / float(np.ptp(heights)),
        "offset_from_box_centre_m": (centre - (lo + hi) / 2).tolist(),
        "volume_m3": float(volume),
        "size_m": (hi - lo).tolist(),
        "up": up.tolist(),
        **details,
        "notes": list(mesh.notes),
        "assumption": ASSUMPTIONS[model],
    }


ASSUMPTIONS = {
    "solid": "Uniform density inside the exterior mesh. The real contents, air and "
    "packaging are unknown.",
    "shell": "All mass in an even thin skin. Thicker lids or bases are not modelled.",
    "container": "Even thin skin plus contents of one density up to the fill level, "
    "upright and at rest. Wall thickness is ignored; liquid moves when tilted.",
}


def load(path, allow_hull=False):
    import open3d as o3d

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Mesh not found: {path}")
    read = o3d.io.read_triangle_mesh(str(path))
    vertices, faces = np.asarray(read.vertices), np.asarray(read.triangles)
    if len(faces) == 0:
        raise ValueError(f"No triangles in {path}; a point cloud is not a mesh")
    try:
        return prepare(vertices, faces)
    except ValueError:
        if not allow_hull:
            raise
        used = vertices[np.unique(faces)]
        if not np.isfinite(used).all():
            raise
        return hull(used)


def parse(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m product_scan.mass_center",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--mesh", required=True, help="Closed mesh in metres (.ply)")
    parser.add_argument("--output", help="New result file (.json)")
    parser.add_argument(
        "--model", choices=("solid", "shell", "container"), default="solid"
    )
    parser.add_argument(
        "--fill", type=float, help="Contents level, 0-1 of the outer height"
    )
    parser.add_argument("--shell-g", type=float, help="Mass of the empty container")
    parser.add_argument("--content-g", type=float, help="Mass of the contents")
    parser.add_argument("--up", type=float, nargs=3, default=(0, 0, 1))
    parser.add_argument(
        "--allow-hull", action="store_true", help="Rough estimate for an unusable mesh"
    )
    parser.add_argument(
        "--marker", help="New .ply with a 5 mm sphere at the centre, to view"
    )
    return parser.parse_args(argv)


def write_marker(path, centre):
    import open3d as o3d

    ball = o3d.geometry.TriangleMesh.create_sphere(0.0025)
    ball.translate(centre)
    ball.paint_uniform_color([0.85, 0.1, 0.1])
    if not o3d.io.write_triangle_mesh(str(path), ball):
        raise ValueError(f"Could not write {path}")


def main(argv=None):
    args = parse(argv)
    try:
        for path in (args.output, args.marker):
            if path and Path(path).exists():
                raise ValueError(f"Output already exists: {path}")
        mesh = load(args.mesh, args.allow_hull)
        result = centre_of_mass(
            mesh, args.model, args.up, args.fill, args.shell_g, args.content_g
        )
        result = {"mesh": args.mesh, **result}
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            with Path(args.output).open("x", encoding="utf-8") as stream:
                stream.write(text)
        if args.marker:
            write_marker(args.marker, result["centre_of_mass_m"])
        print(text)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
