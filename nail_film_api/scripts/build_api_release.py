"""Build the wheel and a shareable ZIP (no datasets, no historical outputs).

The detection code is copied from the main project (../paper_counter/paper_counter)
on every build, so the API always ships exactly the algorithm of this branch.
"""
from pathlib import Path
import hashlib
import os
import shutil
import zipfile

from setuptools.build_meta import build_wheel

VERSION = '0.1.1'
SHARED = ('film_counter.py', 'film_output.py', 'models.py', 'preprocessing.py')


def sync(root: Path) -> None:
    src = root.parent / 'paper_counter' / 'paper_counter'
    if not src.is_dir():  # building from the distributed source/ folder
        return
    for name in SHARED:
        shutil.copyfile(src / name, root / 'nail_film_counter' / name)


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sync(root)
    dist = root / 'dist'
    if dist.exists():
        shutil.rmtree(dist)
    dist.mkdir()
    for leftover in (root / 'build', *root.glob('*.egg-info')):
        shutil.rmtree(leftover, ignore_errors=True)
    wheel = dist / build_wheel(str(dist))
    archive = dist / f'nail_film_counter_api_{VERSION}.zip'
    files = sorted((root / 'nail_film_counter').glob('*.py'))
    files += [root / 'pyproject.toml', root / 'API_README.md', root / 'requirements.txt',
              root / 'examples' / 'example.py', Path(__file__).resolve()]
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(wheel, wheel.name)
        bundle.write(root / 'API_README.md', 'README.md')
        bundle.write(root / 'examples' / 'example.py', 'example.py')
        bundle.writestr('SHA256SUMS.txt', hashlib.sha256(wheel.read_bytes()).hexdigest() + '  ' + wheel.name + '\n')
        for path in files:
            bundle.write(path, 'source/' + path.relative_to(root).as_posix())
    shutil.rmtree(root / 'build', ignore_errors=True)
    for leftover in root.glob('*.egg-info'):
        shutil.rmtree(leftover, ignore_errors=True)
    print(archive)


if __name__ == '__main__':
    main()
