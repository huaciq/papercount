"""Run after installing nail-film-counter; works from any directory.

    python example.py --image "美甲.bmp"
    python example.py --image "美甲.bmp" --output result/one
    python example.py --folder "图片目录" --output result/batch
"""
import argparse
import json
from pathlib import Path

from nail_film_counter import FilmDetector


def main():
    parser = argparse.ArgumentParser(description='Nail film counting API example')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image')
    source.add_argument('--folder')
    parser.add_argument('--output', default=None, help='write result images and JSON here')
    args = parser.parse_args()
    detector = FilmDetector()
    if args.image:
        result = detector.detect(args.image, output_dir=args.output)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False))
        return
    for path in sorted(p for p in Path(args.folder).rglob('*') if p.suffix.lower() in {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}):
        out = Path(args.output) / path.stem if args.output else None
        result = detector.detect(path, output_dir=out)
        print(f'{path.name}\t{result.count}\t{result.status}\t' + ' | '.join(result.warnings))


if __name__ == '__main__':
    main()
