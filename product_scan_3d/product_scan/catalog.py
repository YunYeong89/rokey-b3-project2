"""Product references in millimetres, separate from the camera/ROI settings."""

from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile
import tomllib

import numpy as np

# Bag (pillow): seal fin length when the catalog gives none, and the deepest puff a
# flat film tube of the given width can reach (a round tube: 2/pi = 0.64).
DEFAULT_SEAL_MM = 10.0
MAX_BAG_DEPTH_RATIO = 0.6

FAMILIES = {
    'can': ('cylinder', ('diameter', 'height')),
    'box': ('box', ('width', 'depth', 'height')),
    'cup': ('frustum', ('top_diameter', 'bottom_diameter', 'height')),
    'bag': ('pillow', ('width', 'depth', 'height')),
}


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    family: str
    dimensions_mm: dict
    slack_mm: dict
    fit_tolerance_mm: float = 6.0
    seal_mm: float = None  # bag only: length of the flat seal fin at each end
    # Other spoken names ("뚱캔") and whether the dimensions came from the camera
    # instead of a ruler. Neither is part of the session snapshot.
    aliases: tuple = ()
    estimated: bool = False

    def __post_init__(self):
        object.__setattr__(self, 'aliases', tuple(self.aliases))
        if (not all(isinstance(a, str) and a.strip() for a in self.aliases)
                or not isinstance(self.estimated, bool)):
            raise ValueError('aliases must be non-empty names and estimated true or false')
        if (not isinstance(self.id, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', self.id)
                or not isinstance(self.name, str) or not self.name.strip()):
            raise ValueError('Product ID must use lowercase letters, digits, _ or -; name is required')
        if self.family not in FAMILIES:
            raise ValueError(f'Unknown product family {self.family}; choose {", ".join(FAMILIES)}')
        keys = FAMILIES[self.family][1]
        if not isinstance(self.dimensions_mm, dict) or not isinstance(self.slack_mm, dict):
            raise ValueError('dimensions_mm and slack_mm must be tables')
        if set(self.dimensions_mm) != set(keys):
            raise ValueError(f'{self.family} dimensions_mm must contain exactly {keys}')
        for value in self.dimensions_mm.values():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError('Product measurements must be positive finite millimetres')
        if (not isinstance(self.fit_tolerance_mm, (int, float)) or isinstance(self.fit_tolerance_mm, bool)
                or not np.isfinite(self.fit_tolerance_mm) or self.fit_tolerance_mm <= 0):
            raise ValueError('fit_tolerance_mm must be positive')
        if self.family == 'bag':
            if set(self.slack_mm) != set(keys):
                raise ValueError('A bag needs slack_mm for width, depth and height')
            for key, value in self.slack_mm.items():
                if (not isinstance(value, (int, float)) or isinstance(value, bool)
                        or not np.isfinite(value) or not 0 < value < self.dimensions_mm[key]):
                    raise ValueError('Bag slack must be positive and smaller than the corresponding dimension')
            if self.seal_mm is None:
                object.__setattr__(self, 'seal_mm', DEFAULT_SEAL_MM)
            seal = self.seal_mm
            low = {k: self.dimensions_mm[k] - self.slack_mm[k] for k in keys}
            high = {k: self.dimensions_mm[k] + self.slack_mm[k] for k in keys}
            if (not isinstance(seal, (int, float)) or isinstance(seal, bool) or not np.isfinite(seal)
                    or not 2 <= seal < low['height'] / 4):
                raise ValueError('Bag seal_mm must be at least 2 mm and under a quarter of the smallest height')
            if high['depth'] > MAX_BAG_DEPTH_RATIO * low['width']:
                raise ValueError(f'A bag {low["width"]:g} mm wide cannot puff to {high["depth"]:g} mm; '
                                 f'depth + slack must stay within {MAX_BAG_DEPTH_RATIO} x (width - slack)')
            if low['depth'] <= 2:
                raise ValueError('Bag depth - slack must exceed the 2 mm seal thickness')
        else:
            if self.slack_mm:
                raise ValueError('Rigid products use fixed measured dimensions; slack_mm is only for bags')
            if self.seal_mm is not None:
                raise ValueError('seal_mm is only for bags')

    @property
    def seal_m(self):
        return None if self.seal_mm is None else self.seal_mm / 1000

    @property
    def model(self):
        return FAMILIES[self.family][0]

    @property
    def dimensions_m(self):
        return np.array([self.dimensions_mm[k] for k in FAMILIES[self.family][1]], float) / 1000

    @property
    def expected_size_m(self):
        d = self.dimensions_mm
        if self.family == 'can':
            size = [d['diameter'], d['diameter'], d['height']]
        elif self.family == 'cup':
            diameter = max(d['top_diameter'], d['bottom_diameter'])
            size = [diameter, diameter, d['height']]
        else:
            size = [d['width'], d['depth'], d['height']]
        return (np.array(size) / 1000).tolist()

    def snapshot(self):
        data = {'format': 1, 'id': self.id, 'name': self.name, 'family': self.family,
                'model': self.model, 'dimensions_mm': dict(self.dimensions_mm),
                'slack_mm': dict(self.slack_mm), 'fit_tolerance_mm': self.fit_tolerance_mm,
                'dimension_policy': 'bounded' if self.family == 'bag' else 'fixed',
                'geometry_role': 'deformable_envelope' if self.family == 'bag' else 'ideal_reference'}
        if self.family == 'bag':
            data['seal_mm'] = self.seal_mm
        return data


def from_snapshot(data):
    if data.get('format') != 1:
        raise ValueError('Unknown product snapshot format')
    p = Product(data['id'], data['name'], data['family'], data['dimensions_mm'],
                data.get('slack_mm', {}), data.get('fit_tolerance_mm', 6.0), data.get('seal_mm'))
    if p.snapshot() != data:
        raise ValueError('Invalid/inconsistent product snapshot')
    return p


def read_catalog(path):
    with Path(path).expanduser().open('rb') as stream:
        data = tomllib.load(stream)
    if data.get('format', 1) != 1 or not isinstance(data.get('products'), dict):
        raise ValueError('Catalog needs format = 1 and [products.ID] entries')
    result = {}
    for key, item in data['products'].items():
        if not isinstance(item, dict):
            raise ValueError(f'{key}: product entry must be a table')
        allowed = {'name', 'family', 'dimensions_mm', 'slack_mm', 'fit_tolerance_mm', 'seal_mm',
                   'aliases', 'estimated'}
        if set(item) - allowed:
            raise ValueError(f'{key}: unknown catalog fields {sorted(set(item) - allowed)}')
        result[key] = Product(key, item['name'], item['family'], item['dimensions_mm'],
                              item.get('slack_mm', {}), item.get('fit_tolerance_mm', 6.0),
                              item.get('seal_mm'), item.get('aliases', ()),
                              item.get('estimated', False))
    return result


def select_product(product_id, catalog_path, sessions=()):
    saved = []
    for folder in sessions:
        path = Path(folder) / 'session.json'
        if path.exists():
            value = json.loads(path.read_text()).get('product')
            if value is not None:
                saved.append(from_snapshot(value))
    if product_id:
        catalog = read_catalog(catalog_path)
        if product_id not in catalog:
            raise ValueError(f'Unknown product {product_id}; run product-scan products list')
        product = catalog[product_id]
        if any(p.id != product.id for p in saved):
            raise ValueError('Selected product ID disagrees with the captured session; do not mix products')
        return product
    if saved:
        if any(p.snapshot() != saved[0].snapshot() for p in saved):
            raise ValueError('Sessions have different product references; explicitly select the correct --product')
        if len(saved) != len(sessions):
            raise ValueError('A labeled and an unlabeled session need an explicit --product selection')
        return saved[0]
    return None


def apply_product(scan, product):
    if product is None:
        return scan
    return replace(scan, expected_size_m=product.expected_size_m,
                   size_tolerance_m=max(product.fit_tolerance_mm / 1000,
                                        scan.roi_min_m[2] - scan.support_z_m))


def add_product(path, product):
    """Append an entry atomically, preserving existing catalog text/comments."""
    path = Path(path).expanduser()
    original = path.read_bytes() if path.exists() else b''
    if original and product.id in read_catalog(path):
        raise ValueError(f'Product {product.id} already exists; edit its catalog entry to update measurements')
    quote = lambda text: json.dumps(text, ensure_ascii=False)
    lines = [f'\n[products.{product.id}]', f'name = {quote(product.name)}',
             f'family = {quote(product.family)}', f'fit_tolerance_mm = {product.fit_tolerance_mm}',
             *([f'seal_mm = {float(product.seal_mm)}'] if product.family == 'bag' else []),
             *([f'aliases = {_names(product.aliases)}'] if product.aliases else []),
             *(['estimated = true'] if product.estimated else []),
             f'[products.{product.id}.dimensions_mm]']
    lines += [f'{key} = {float(value)}' for key, value in product.dimensions_mm.items()]
    if product.slack_mm:
        lines += [f'[products.{product.id}.slack_mm]']
        lines += [f'{key} = {float(value)}' for key, value in product.slack_mm.items()]
    text = (original.decode('utf-8') if original else 'format = 1\n[products]\n') + '\n'.join(lines) + '\n'
    _replace(path, original, text)


def _names(names):
    return '[' + ', '.join(json.dumps(n, ensure_ascii=False) for n in names) + ']'


def add_alias(path, product_id, alias):
    """Remember another spoken name of a catalog product. Returns False if known."""
    path = Path(path).expanduser()
    original = path.read_bytes()
    product = read_catalog(path).get(product_id)
    if product is None:
        raise ValueError(f'Unknown product {product_id}')
    alias = alias.strip()
    if not alias or alias == product.name or alias in product.aliases:
        return False
    text = original.decode('utf-8')
    header = re.search(rf'^\[products\.{re.escape(product_id)}\][ \t]*$', text, re.MULTILINE)
    if header is None:
        raise ValueError(f'{product_id} is not written as a [products.{product_id}] table; add the alias by hand')
    end = re.search(r'^\[', text[header.end():], re.MULTILINE)
    stop = header.end() + (end.start() if end else len(text) - header.end())
    section = text[header.end():stop]
    line = f'aliases = {_names((*product.aliases, alias))}'
    if re.search(r'^aliases\s*=.*$', section, re.MULTILINE):
        section = re.sub(r'^aliases\s*=.*$', line, section, count=1, flags=re.MULTILINE)
    else:
        section = '\n' + line + section
    text = text[:header.end()] + section + text[stop:]
    _replace(path, original, text)
    if alias not in read_catalog(path)[product_id].aliases:
        raise ValueError('The alias was not stored; check the catalog file')
    return True


def _replace(path, original, text):
    # Parse and validate the complete result before touching the destination.
    tomllib.loads(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(text)
    try:
        current = path.read_bytes() if path.exists() else b''
        if hashlib.sha256(current).digest() != hashlib.sha256(original).digest():
            raise ValueError('Catalog changed while adding the product; retry')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
