"""Example for the installed paper-regions-counter wheel."""
import argparse
import json
from pathlib import Path

from paper_regions_counter import RegionsDetector


IMAGE_SUFFIXES = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp'}


def main():
    parser = argparse.ArgumentParser(description='通用框检测示例')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--folder', type=Path)
    parser.add_argument('--orientation', choices=('auto', 'keep', 'ccw90'), default='auto')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    detector = RegionsDetector()
    if args.image is not None:
        result = detector.detect(args.image, orientation=args.orientation, output_dir=args.output)
        payload = result.to_dict()
        payload['usable_count'] = result.usable_count
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        return

    folder = args.folder.resolve()
    output = args.output.resolve() if args.output is not None else None
    if not folder.is_dir():
        parser.error(f'图像目录不存在：{folder}')
    if output == folder:
        parser.error('批量输出目录需要与输入目录分开')
    nested_output = output is not None and output.is_relative_to(folder)
    images = sorted(path for path in folder.rglob('*')
                    if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
                    and not (nested_output and path.is_relative_to(output)))
    for path in images:
        relative = path.relative_to(folder)
        target = output / relative if output is not None else None
        result = detector.detect(path, orientation=args.orientation, output_dir=target)
        count = result.usable_count if result.usable_count is not None else '需重拍'
        print(f'{relative}\t{count}\t{result.status}')


if __name__ == '__main__':
    main()
