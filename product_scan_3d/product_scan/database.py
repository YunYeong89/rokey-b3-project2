"""SQLite registration. Store model artifacts together with candidate metadata."""

from dataclasses import asdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .reconstruction import ply_bytes


SCHEMA = """
CREATE TABLE IF NOT EXISTS product_models (
    sku TEXT NOT NULL,
    version TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    metadata_json TEXT NOT NULL,
    cloud_ply BLOB NOT NULL,
    mesh_ply BLOB NOT NULL,
    PRIMARY KEY (sku, version)
);
CREATE TABLE IF NOT EXISTS grasp_candidates (
    sku TEXT NOT NULL,
    version TEXT NOT NULL,
    rank INTEGER NOT NULL,
    grasp_json TEXT NOT NULL,
    validated INTEGER NOT NULL DEFAULT 0 CHECK (validated IN (0, 1)),
    PRIMARY KEY (sku, version, rank),
    FOREIGN KEY (sku, version) REFERENCES product_models(sku, version)
);
"""


def register(db, sku, version, model, candidates, scan, gripper, *, product_reference=None, quality=None):
    if not sku.strip() or not version.strip():
        raise ValueError("SKU and version are required")
    if not candidates:
        raise ValueError("No geometric grasp candidates; check scan and gripper dimensions")
    cloud = ply_bytes(model.points, colors=model.point_colors)
    mesh = ply_bytes(model.vertices, model.faces, colors=model.vertex_colors)
    if product_reference is not None:
        cloud = cloud.replace(b'format ascii 1.0\n', b'format ascii 1.0\ncomment role model_projected_not_raw_measurement\n', 1)
        mesh = mesh.replace(b'format ascii 1.0\n', b'format ascii 1.0\ncomment role ideal_catalog_reference\n', 1)
    metadata = {
        "sku": sku, "version": version, "units": "m",
        "mesh_method": "convex_hull_with_flat_support",
        "center_definition": "uniform_density_exterior_volume_centroid",
        "center_m": model.center_m.tolist(), "size_m": model.size_m.tolist(),
        "volume_m3": model.volume_m3, "base_from_object_at_scan": model.base_from_object.tolist(),
        "object_axes": "+X front, +Z up; right-handed; origin bottom bounding-box center",
        "grasp_axes": "+X closing, +Z approach; origin pad midpoint",
        "mesh_sha256": hashlib.sha256(mesh).hexdigest(), "scan_settings": asdict(scan),
        "gripper_settings": asdict(gripper),
    }
    if product_reference is not None:
        metadata.update(mesh_method='catalog_' + product_reference.model,
                        product_reference=product_reference.snapshot(), reference_quality=quality,
                        object_axes='catalog geometry axes, not label front; +Z nominal height; origin bottom center',
                        note='Ideal measured-reference geometry; not validation of camera accuracy or robot execution.')
    path = Path(db)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        try:
            with conn:
                conn.execute("INSERT INTO product_models (sku,version,metadata_json,cloud_ply,mesh_ply) VALUES (?,?,?,?,?)",
                             (sku, version, json.dumps(metadata, allow_nan=False), cloud, mesh))
                conn.executemany("INSERT INTO grasp_candidates (sku,version,rank,grasp_json) VALUES (?,?,?,?)",
                                 [(sku, version, c["rank"], json.dumps(c, allow_nan=False)) for c in candidates])
        except sqlite3.IntegrityError as exc:
            raise ValueError("SKU/version already exists; use a new version") from exc
    return metadata


def fetch(db, sku, version):
    path = Path(db).resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute("SELECT metadata_json, cloud_ply, mesh_ply FROM product_models WHERE sku=? AND version=?",
                           (sku, version)).fetchone()
        if row is None:
            raise ValueError("SKU/version not found")
        candidates = [json.loads(row[0]) for row in conn.execute(
            "SELECT grasp_json FROM grasp_candidates WHERE sku=? AND version=? ORDER BY rank", (sku, version))]
    metadata, cloud, mesh = row
    return json.loads(metadata), candidates, cloud, mesh


def export(db, sku, version, folder):
    metadata, candidates, cloud, mesh = fetch(db, sku, version)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "cloud.ply").write_bytes(cloud)
    (folder / "mesh.ply").write_bytes(mesh)
    (folder / "model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (folder / "grasps.json").write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    if 'product_reference' in metadata:
        (folder / 'product.json').write_text(json.dumps(metadata['product_reference'], ensure_ascii=False, indent=2), encoding='utf-8')
        (folder / 'quality.json').write_text(json.dumps(metadata['reference_quality'], ensure_ascii=False, indent=2), encoding='utf-8')
