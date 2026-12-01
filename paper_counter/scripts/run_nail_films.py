# -*- coding: utf-8 -*-
"""Batch-run the films detector on a nail-film dataset (optionally beside regions).

Usage (from paper_counter/):
    python -X utf8 scripts/run_nail_films.py --data "<dataset root>" --output output/nail_films_run \
        [--compare-regions] [--ground-truth gt.csv]

The dataset root is searched recursively for .bmp/.png/.jpg images; the parent
folder name is used as the class label.  Ground truth (optional) is a CSV with
columns ``image,count`` where ``image`` is the file name.
"""
from __future__ import annotations

import argparse
import csv
import html
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paper_counter import CounterConfig, PaperCounter  # noqa: E402
from paper_counter.film_output import save_films  # noqa: E402
from paper_counter.preprocessing import read_image  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--config', type=Path, default=ROOT / 'configs' / 'nail_films.yaml')
    ap.add_argument('--compare-regions', action='store_true', help='also run configs/regions.yaml (slow)')
    ap.add_argument('--reuse-regions', type=Path, default=None,
                    help='summary.csv of an earlier --compare-regions run; reuse its regions column instead of rerunning')
    ap.add_argument('--ground-truth', type=Path, default=None)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    cfg = CounterConfig.from_yaml(args.config)
    regions_cfg = CounterConfig.from_yaml(ROOT / 'configs' / 'regions.yaml') if args.compare_regions else None
    reused = {}
    if args.reuse_regions:
        with args.reuse_regions.open(encoding='utf-8-sig') as fh:
            reused = {(row['label'], row['image']): row['regions'] for row in csv.DictReader(fh) if row.get('regions')}
    truth = {}
    if args.ground_truth:
        with args.ground_truth.open(encoding='utf-8-sig') as fh:
            truth = {row['image']: int(row['count']) for row in csv.DictReader(fh)}
    images = sorted(p for p in args.data.rglob('*') if p.suffix.lower() in {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'})
    if args.limit:
        images = images[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(images, 1):
        label = path.parent.name
        out = args.output / 'images' / label / path.stem
        image = read_image(path)
        t = time.time()
        result = PaperCounter(cfg).process(image)
        save_films(result, out, cfg, full=False)
        d = result.debug_info
        row = dict(image=path.name, label=label, films=result.count, status=d['status'],
                   method=d.get('count_method'), path_vote=d.get('path_vote_count'),
                   agreement=round(float(d.get('agreement', 0)), 3), inferred=d['count_breakdown']['thickness_inferred'],
                   pitch=round(float(d['period']), 2) if d.get('period') else '',
                   path_counts=' '.join(str(p['count']) for p in d.get('paths', [])),
                   seconds=round(time.time() - t, 2), overlay=str((out / 'result_overlay.png').relative_to(args.output)))
        if (label, path.name) in reused:
            value = reused[(label, path.name)]
            row['regions'] = int(value) if value.lstrip('-').isdigit() else value
        elif regions_cfg is not None:
            try:
                row['regions'] = PaperCounter(regions_cfg).process(image).count
            except Exception as error:  # keep the batch going; record the failure
                row['regions'] = f'error: {error}'
        if path.name in truth:
            row['truth'] = truth[path.name]
            row['films_error'] = result.count - truth[path.name]
            if isinstance(row.get('regions'), int):
                row['regions_error'] = row['regions'] - truth[path.name]
        rows.append(row)
        print(f"[{i}/{len(images)}] {label}/{path.name}: films={row['films']} ({row['status']}, "
              f"paths {row['path_counts']})" + (f" regions={row['regions']}" if 'regions' in row else ''), flush=True)

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    cells = []
    for r in rows:
        extra = f" | regions {r['regions']}" if 'regions' in r else ''
        extra += f" | truth {r['truth']}" if 'truth' in r else ''
        cells.append(f"<figure><a href='{html.escape(r['overlay'])}'><img loading='lazy' src='{html.escape(r['overlay'])}'></a>"
                     f"<figcaption>{html.escape(r['label'])}/{html.escape(r['image'])}: <b>{r['films']}</b> "
                     f"({html.escape(str(r['status']))}, paths {html.escape(r['path_counts'])}){html.escape(extra)}</figcaption></figure>")
    (args.output / 'index.html').write_text(
        "<!doctype html><meta charset='utf-8'><title>nail films</title><style>body{font:14px sans-serif;background:#222;color:#ddd}"
        "figure{display:inline-block;width:480px;margin:6px;vertical-align:top}img{width:100%}</style>"
        + ''.join(cells), encoding='utf-8')
    print(f'wrote {args.output / "summary.csv"} and index.html')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
