"""Fetch official checkpoints into the mounted model directory; weights are not in Git.

Run on the host: python -m pip install gdown
                python model/FoundationPose/download_weights.py
gdown is a download-only tool, not a robot runtime or Docker dependency.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent/'weights/no_diffusion'
FILES = (
    ('2023-10-28-18-33-37', '1E9FPB5WFIBMLrOJqZLpoVOK4Mjzrrxhv',
     '774700586ddc435d408fc01c9809c43e151232936369dfbea0f0f964ba471d60'),
    ('2024-01-11-20-02-45', '1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4',
     '81924d384bf5c26c646ee4783104982ae3d1e049c181c36641b6a7aeae494c26'),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    for folder, file_id, expected in FILES:
        target = ROOT/folder/'model_best.pth'
        if target.is_file() and sha256(target) == expected:
            print(f'Verified {target}')
            continue
        try:
            import gdown
        except ImportError as error:
            raise SystemExit('Install the host download tool: python -m pip install gdown') from error
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.download')
        result = gdown.download(id=file_id, output=str(temporary), quiet=False)
        if result is None or sha256(temporary) != expected:
            raise RuntimeError(f'Official checkpoint download/hash validation failed: {target}')
        temporary.replace(target)
        print(f'Installed {target}')


if __name__ == '__main__':
    main()
