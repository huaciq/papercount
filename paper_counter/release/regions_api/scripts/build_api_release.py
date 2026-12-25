"""Bundle the standalone generic regions wheel and its rebuildable source."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import zipfile

from setuptools.build_meta import build_wheel


CORE_FILES = (
    'adaptive_strip_selection.py',
    'api.py',
    'compact_output.py',
    'config.py',
    'contracts.py',
    'coordinates.py',
    'engine.py',
    'exports.py',
    'geometry_alignment.py',
    'instances.py',
    'models.py',
    'paper_geometry.py',
    'period.py',
    'preprocessing.py',
    'profiles.py',
    'recipe.py',
    'region_adaptive.py',
    'region_evidence.py',
    'region_joint.py',
    'region_output.py',
    'region_postvalidation.py',
    'region_sequence.py',
    'split_validation.py',
    'region_thickness.py',
    'registry.py',
    'visualization.py',
    'pipelines/__init__.py',
    'pipelines/parameters.py',
    'pipelines/regions_generic/__init__.py',
    'pipelines/regions_generic/local_seams.py',
    'pipelines/regions_generic/narrow_seams.py',
    'pipelines/regions_generic/contact_review.py',
    'pipelines/regions_generic/contact_sections.py',
    'pipelines/regions_generic/native_profiles.py',
    'pipelines/regions_generic/scan_regions.py',
    'pipelines/regions_generic/parameters.py',
    'pipelines/regions_generic/pipeline.py',
    'pipelines/regions_generic/preparation.py',
    'pipelines/regions_generic/repeat_units.py',
    'recipes/capture/unspecified_v1.yaml',
    'recipes/materials/regions_generic_v1.yaml',
    'shared/__init__.py',
    'shared/preparation.py',
    'shared/region_stages.py',
)
RELEASE_FILES = ('pyproject.toml', 'API_README.md', 'requirements.txt',
                 'examples/example.py', 'scripts/build_api_release.py')
PACKAGE = 'paper_regions_counter'


def stage_source(root, staging):
    shutil.copytree(root / PACKAGE, staging / PACKAGE,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.pyo'))
    for name in RELEASE_FILES:
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, destination)
    vendored = staging / PACKAGE / '_engine'
    # The released source already has the snapshot. A checkout supplies the
    # engine from the working tree, including any current algorithm changes.
    if not (vendored / 'api.py').is_file():
        engine = root.parent.parent / 'paper_counter'
        for name in CORE_FILES:
            destination = vendored / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(engine / name, destination)


def build_release(root, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.regions_release_', dir=output_dir) as directory:
        workspace = Path(directory)
        staging = workspace / 'source'
        stage_source(root, staging)
        source_files = sorted(path for path in staging.rglob('*') if path.is_file())
        previous = Path.cwd()
        os.chdir(staging)
        try:
            wheel = workspace / build_wheel(str(workspace))
        finally:
            os.chdir(previous)
        version = wheel.name.split('-')[1]
        archive = output_dir / f'{PACKAGE}_api_{version}.zip'
        staged_archive = workspace / archive.name
        with zipfile.ZipFile(staged_archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            bundle.write(wheel, wheel.name)
            bundle.write(staging / 'API_README.md', 'README.md')
            bundle.write(staging / 'examples/example.py', 'example.py')
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            bundle.writestr('SHA256SUMS.txt', f'{digest}  {wheel.name}\n')
            for path in source_files:
                bundle.write(path, f'source/{path.relative_to(staging).as_posix()}')
        staged_archive.replace(archive)
    return archive


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=root / 'dist')
    args = parser.parse_args()
    print(build_release(root, args.output_dir.resolve()))


if __name__ == '__main__':
    main()
