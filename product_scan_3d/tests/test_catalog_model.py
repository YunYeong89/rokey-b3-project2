import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from product_scan.catalog import Product, FAMILIES, add_product, read_catalog, select_product, apply_product
from product_scan.cli import main
from product_scan.product_model import (geometry, fit_reference, support_height, project_local,
                                        build_reference, export_reference, registration_model)
from product_scan.session import open_session
from product_scan.settings import load_settings


def reference(family='can'):
    dims = {'can': dict(diameter=53, height=134), 'box': dict(width=80, depth=55, height=120),
            'cup': dict(top_diameter=100, bottom_diameter=70, height=110),
            'bag': dict(width=120, depth=50, height=180)}[family]
    return Product(family, family, family, dims, dict(width=15, depth=10, height=20) if family == 'bag' else {})


def sample_model(product, dims=None, inverted=False, seed=8, count=2200):
    rng = np.random.default_rng(seed)
    dims = product.dimensions_m if dims is None else dims
    v, f, _, _ = geometry(product.family, dims)
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    tri = tri[rng.choice(len(tri), count, p=area / area.sum())]
    uv = rng.random((count, 2)); uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    local = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    r = Rotation.from_euler('z', 37, degrees=True).as_matrix()
    if inverted:
        r = r @ np.diag([1., -1., -1.])
    centre = np.array([.45, .01, support_height(product.family, dims, r)])
    return local @ r.T + centre + rng.normal(0, .0003, local.shape), r, centre


def test_catalog_cli_add_list_and_show_preserve_existing_text(tmp_path, capsys):
    path = tmp_path / 'products.toml'
    path.write_text('format = 1\n# Keep this comment\n[products]\n')
    assert main(['products', 'add', 'narangd', '--catalog', str(path), '--name', '나랑드',
                 '--family', 'can', '--dimensions-mm', '53', '134']) == 0
    assert '# Keep this comment' in path.read_text()
    p = read_catalog(path)['narangd']
    assert np.allclose(p.expected_size_m, [.053, .053, .134])
    assert main(['products', 'show', 'narangd', '--catalog', str(path)]) == 0
    assert main(['products', 'list', '--catalog', str(path)]) == 0
    assert '나랑드' in capsys.readouterr().out
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        main(['products', 'add', 'narangd', '--catalog', str(path), '--name', 'duplicate',
              '--family', 'can', '--dimensions-mm', '55', '140'])
    assert path.read_bytes() == before


@pytest.mark.parametrize('family,dimensions,slack', [
    ('can', {'diameter': -1, 'height': 134}, {}),
    ('can', {'diameter': float('nan'), 'height': 134}, {}),
    ('box', {'width': 1, 'height': 2}, {}),
    ('bag', {'width': 100, 'depth': 40, 'height': 180}, {}),
    ('bag', {'width': 100, 'depth': 40, 'height': 180}, {'width': 110, 'depth': 10, 'height': 10}),
])
def test_invalid_measurements_are_rejected(family, dimensions, slack):
    with pytest.raises(ValueError):
        Product('test', 'test', family, dimensions, slack)


def test_session_reference_is_immutable_for_capture_and_portable_offline(tmp_path):
    config = Path(__file__).parents[1] / 'config/scan.example.toml'
    p = reference()
    scan, _ = load_settings(config, p); scan = apply_product(scan, p)
    folder = open_session(tmp_path / 'session', scan, p)
    before = (folder / 'session.json').read_bytes()
    assert select_product(None, tmp_path / 'missing.toml', [folder]).snapshot() == p.snapshot()
    open_session(folder, scan, p)
    changed = Product(p.id, p.name, p.family, dict(diameter=54, height=134), {})
    with pytest.raises(ValueError, match='Product reference'):
        open_session(folder, scan, changed)
    catalog = tmp_path / 'products.toml'; add_product(catalog, changed)
    # Explicitly corrected references are allowed offline and do not rewrite raw sessions.
    assert select_product(p.id, catalog, [folder]).dimensions_mm['diameter'] == 54
    assert (folder / 'session.json').read_bytes() == before
    other = reference('box'); add_product(catalog, other)
    with pytest.raises(ValueError, match='disagrees'):
        select_product(other.id, catalog, [folder])


def test_environment_config_can_omit_product_dimensions(tmp_path):
    config = Path(__file__).parents[1] / 'config/scan.example.toml'
    text = '\n'.join(line for line in config.read_text().splitlines()
                     if not line.startswith(('expected_size_m', 'size_tolerance_m')))
    path = tmp_path / 'scan.toml'; path.write_text(text)
    scan, _ = load_settings(path, reference())
    assert scan.expected_size_m == [.053, .053, .134]
    with pytest.raises(ValueError, match='Choose --product'):
        load_settings(path)


@pytest.mark.parametrize('family', ['can', 'box', 'cup', 'bag'])
def test_reference_geometry_is_closed_and_fits_noisy_observations_without_moving_them(family):
    p = reference(family); points, _, _ = sample_model(p)
    original = points.copy()
    fit = fit_reference(points, p, 0., .002)
    assert fit.quality['status'] == 'reference_consistent'
    assert fit.quality['observed_to_reference_p90_mm'] < 2
    assert np.array_equal(points, original)
    assert np.allclose(fit.dimensions, p.dimensions_m, atol=.001)
    local = (fit.projected - fit.base_from_model[:3, 3]) @ fit.base_from_model[:3, :3]
    assert np.allclose(project_local(local, family, fit.dimensions), local, atol=1e-9)
    edges = np.sort(np.vstack([fit.faces[:, [0, 1]], fit.faces[:, [1, 2]], fit.faces[:, [2, 0]]]), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)


def test_inverted_cup_does_not_swap_top_and_bottom_measurements():
    p = reference('cup'); points, _, _ = sample_model(p, inverted=True)
    fit = fit_reference(points, p, 0., .002, inverted=True)
    assert fit.quality['observed_to_reference_p90_mm'] < 2
    assert fit.base_from_model[2, 2] < -.99
    assert fit.dimensions.tolist() == [.10, .07, .11]


def test_bad_reference_is_reported_instead_of_scaling_observations_to_match():
    p = reference(); points, _, _ = sample_model(p, dims=np.array([.09, .16]))
    fit = fit_reference(points, p, 0., .002)
    assert fit.quality['status'] == 'review_required'
    assert fit.dimensions.tolist() == [.053, .134]
    assert np.array_equal(fit.observed, points)


def test_bag_is_bounded_deformable_proxy_and_not_registered_for_grasping():
    p = reference('bag'); actual = p.dimensions_m + [.008, -.004, .012]
    points, _, _ = sample_model(p, actual)
    fit = fit_reference(points, p, 0., .002)
    assert np.allclose(fit.dimensions, actual, atol=.002)
    assert fit.product.snapshot()['geometry_role'] == 'deformable_envelope'
    with pytest.raises(ValueError, match='deformable'):
        registration_model((fit, fit.observed, fit.projected, fit.vertices,
                            {'status': 'reference_consistent'}, {}))


def test_flat_observations_cannot_validate_reference_pose():
    p = reference()
    rng = np.random.default_rng(4)
    points = np.c_[rng.uniform(-.01, .01, (300, 2)) + [.45, .01], np.full(300, .134)]
    fit = fit_reference(points, p, 0., .002)
    assert fit.quality['status'] == 'review_required'
    assert not fit.quality['pose_observable']


def test_model_cli_reuses_legacy_scans_and_preserves_raw_files(tmp_path):
    from test_surface_merge import make_scans
    up, scan = make_scans(tmp_path / 'up', seed=81)
    down, _ = make_scans(tmp_path / 'down', flipped=True, seed=82)
    p = reference('box'); catalog = tmp_path / 'products.toml'; add_product(catalog, p)
    from test_robot_filter import write_config
    config = write_config(tmp_path / 'scan.toml', scan)
    original = {str(path): path.read_bytes() for folder in (up, down) for path in folder.glob('*')}
    output = tmp_path / 'out'
    args = ['merge', '--config', str(config), '--catalog', str(catalog), '--product', p.id,
            '--up', str(up), '--down', str(down), '--output', str(output)]
    assert main(args) == 0
    report = json.loads((output / 'summary.json').read_text())
    assert report['method'] == 'catalog_reference' and report['model_size_m'] == [.08, .055, .12]
    assert report['capture_product_references'] == [None, None]
    assert 'model_projected_not_raw' in (output / 'model_cloud.ply').read_text()
    assert 'measured_filtered' in (output / 'observed_cloud.ply').read_text()
    assert 'ideal_catalog_reference' in (output / 'model_mesh.ply').read_text()
    assert all(Path(path).read_bytes() == value for path, value in original.items())
    with pytest.raises(SystemExit):
        main(args)
    for folder in (up, down):
        path = folder / 'session.json'; data = json.loads(path.read_text()); data['product'] = p.snapshot(); path.write_text(json.dumps(data))
    # Saved references need neither --product nor the catalog file.
    catalog.unlink()
    assert main(['preview', '--config', str(config), '--session', str(up), '--output', str(tmp_path / 'preview')]) == 0


def test_capture_cli_saves_reference_and_resumes_from_snapshot_without_catalog(tmp_path, monkeypatch):
    from product_scan import capture
    p = reference(); catalog = tmp_path / 'products.toml'; add_product(catalog, p)
    config = Path(__file__).parents[1] / 'config/scan.example.toml'
    folder = tmp_path / 'capture'
    received = []
    def record(path, scan, *args, product=None):
        received.append(product.snapshot())
        open_session(path, scan, product)
    monkeypatch.setattr(capture, 'record', record)
    common = ['capture', '--config', str(config), '--session', str(folder)]
    assert main([*common, '--catalog', str(catalog), '--product', p.id]) == 0
    catalog.unlink()
    assert main(common) == 0
    assert received == [p.snapshot(), p.snapshot()]


def test_reference_registration_and_export_keep_measurement_provenance(tmp_path):
    from test_surface_merge import make_scans
    from test_robot_filter import write_config
    from product_scan.database import fetch
    folder, scan = make_scans(tmp_path / 'scan', seed=91)
    p = reference('box'); catalog = tmp_path / 'products.toml'; add_product(catalog, p)
    config = write_config(tmp_path / 'scan.toml', scan); db = tmp_path / 'products.sqlite'
    assert main(['register', '--config', str(config), '--catalog', str(catalog), '--product', p.id,
                 '--session', str(folder), '--db', str(db), '--sku', 'BOX', '--version', '1']) == 0
    metadata, candidates, cloud, mesh = fetch(db, 'BOX', '1')
    assert metadata['mesh_method'] == 'catalog_box'
    assert metadata['product_reference']['id'] == p.id
    assert candidates and all(not c['validated'] for c in candidates)
    assert b'model_projected_not_raw' in cloud and b'ideal_catalog_reference' in mesh
    assert main(['export', '--db', str(db), '--sku', 'BOX', '--version', '1', '--output', str(tmp_path / 'export')]) == 0
    assert (tmp_path / 'export/product.json').exists() and (tmp_path / 'export/quality.json').exists()
