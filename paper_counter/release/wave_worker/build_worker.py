"""Build a wave-only replacement for the installed regions Worker, using its original packager."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import zlib

from PIL import ImageFont
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = PROJECT.parent
ENGINE = PROJECT / 'paper_counter'
PYTHON311 = Path.home() / 'AppData/Roaming/uv/python/cpython-3.11.15-windows-x86_64-none/python.exe'
EXE = 'paper_regions_worker.exe'
TOOL = ROOT / '通用框打包工具/build_regions_worker.py'

# The existing packager imports only these Python modules from its input ZIP.
# Keep the adapter isolated from any older paper_counter sources in _internal.
MODULES = (
    'api.py', 'config.py', 'contracts.py', 'coordinates.py', 'engine.py',
    'instances.py', 'models.py', 'paper_geometry.py', 'preprocessing.py',
    'recipe.py', 'region_output.py', 'registry.py',
    'pipelines/__init__.py', 'pipelines/parameters.py',
)
CATALOG = '''from .registry import PipelineSpec
from .pipelines.corrugated_projection.pipeline import CorrugatedProjectionPipeline
from .pipelines.corrugated_projection.parameters import ProjectionParameters

def builtin_pipeline_specs():
    return (PipelineSpec("corrugated_wave_projection_v1", CorrugatedProjectionPipeline,
                         ProjectionParameters, ("corrugated",), ("board",), "projection"),)
'''


def label_masks():
    # The installed runtime has OpenCV but no FreeType. Rasterize just the
    # fixed Chinese labels here. Only compressed alpha masks go into the EXE.
    labels = {
        'title': ('瓦楞芯层数', 22), 'ok': ('检测完成', 17), 'review_required': ('待复核', 17),
        'insufficient_evidence': ('证据不足，请重拍', 17),
        'legend': ('左图为逐层标注，右图为条带镜像', 15),
        'unit': ('每框计一层，纸板张数由上位机换算', 15),
    }
    output = {}
    for name, (text, size) in labels.items():
        font = ImageFont.truetype('msyh.ttc', size)
        mask = font.getmask(text, mode='L')
        output[name] = (mask.size, zlib.compress(bytes(mask), 9))
    return output


def source_archive(destination):
    def read_yaml(path):
        return yaml.safe_load(path.read_text(encoding='utf-8'))

    recipe = read_yaml(ENGINE / 'recipes/materials/corrugated_wave_projection_strip_v2.yaml')
    recipe['capture_profile'] = read_yaml(ENGINE / 'recipes/capture' / (recipe['capture_profile']+'.yaml'))
    # One group per complete, validated flute. No material or expected count input.
    recipe['parameters']['grouping']['flute_layers_per_board'] = 1
    assets = f'RECIPE = {recipe!r}\nLABELS = {label_masks()!r}\n'
    package = 'paper_regions_counter/'
    engine = package + '_engine/'
    with ZipFile(destination, 'x') as bundle:
        bundle.writestr(package+'__init__.py', 'from .api import RegionsDetector\n')
        bundle.write(HERE / 'detector.py', package+'api.py')
        bundle.writestr(package+'_assets.py', assets.encode('utf-8'))
        bundle.writestr(engine+'__init__.py', '')
        bundle.writestr(engine+'pipeline_catalog.py', CATALOG)
        for name in MODULES:
            bundle.write(ENGINE/name, engine+name)
        for path in sorted((ENGINE/'pipelines/corrugated_projection').glob('*.py')):
            bundle.write(path, engine+path.relative_to(ENGINE).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory, separate from special_counter')
    parser.add_argument('--runtime', type=Path, default=ROOT/'special_counter')
    parser.add_argument('--packager', type=Path, default=TOOL)
    parser.add_argument('--python311', type=Path, default=PYTHON311)
    args = parser.parse_args()
    runtime, dest = args.runtime.resolve(), args.output.resolve()
    if dest.exists() or runtime in dest.parents:
        parser.error('Choose a fresh output directory outside the installed runtime')
    with TemporaryDirectory(prefix='wave_build_') as tmp:
        # Original tool checks the pinned baseline hash and the 3.11 bytecode header.
        module_zip = Path(tmp) / 'worker_modules.whl'
        source_archive(module_zip)
        subprocess.run([args.python311, '-B', args.packager, module_zip, runtime, dest], check=True)
    with ZipFile(dest/'paper_regions_update.zip') as bundle:
        if bundle.namelist() != ['special_counter/'+EXE] or bundle.read('special_counter/'+EXE) != (dest/EXE).read_bytes():
            raise ValueError('Unexpected update ZIP contents')
    checksums = ''.join(f'{sha256((dest/name).read_bytes()).hexdigest()}  {name}\n'
                        for name in (EXE, 'paper_regions_update.zip'))
    (dest/'SHA256SUMS.txt').write_text(checksums, encoding='ascii')
    print(dest)


if __name__ == '__main__':
    main()
