# -*- coding: utf-8 -*-
"""Build a manual-review page for images whose films count differs from ground truth.

Usage (from paper_counter/):
    python -X utf8 scripts/review_nail_films.py --run output/nail_films_261119 \
        --data "<dataset root>" --ground-truth output/nail_films_261119/ground_truth_by_class.csv

Wrong images are sorted into ``检测不准/<group>/`` (group = ``group`` column of
the ground-truth CSV, else the image folder name).  Each image gets
``<name>_真值X_检测Y_编号图.png`` (described below) and
``<name>_真值X_检测Y_检测过程.png`` (the detector's own overlay).
The numbered image is: the whole stack with
every counted film numbered at the row where it was measured, plus full
resolution crops around suspicious places:
  red     spacing < 0.7 pitch   -> possible extra / duplicate film
  magenta spacing > 1.4 pitch   -> possible missed film
  orange  film inferred from the pitch prior (not observed)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paper_counter.preprocessing import read_image, to_gray  # noqa: E402

GREEN, ORANGE, RED, MAGENTA = (0, 220, 0), (0, 140, 255), (0, 0, 255), (255, 0, 255)


def suspicious(films, pitch):
    out = []
    for a, b in zip(films, films[1:]):
        gap = b['input_x'] - a['input_x']
        if gap < 0.7 * pitch:
            out.append(dict(kind='extra?', x=(a['input_x'] + b['input_x']) / 2, y=(a['input_y'] + b['input_y']) / 2,
                            note=f"#{a['number']}-#{b['number']} spacing {gap:.0f}px", color=RED))
        elif gap > 1.4 * pitch:
            out.append(dict(kind='missed?', x=(a['input_x'] + b['input_x']) / 2, y=(a['input_y'] + b['input_y']) / 2,
                            note=f"#{a['number']}-#{b['number']} spacing {gap:.0f}px", color=MAGENTA))
    for f in films:
        if f['source'] == 'inferred':
            out.append(dict(kind='inferred', x=f['input_x'], y=f['input_y'], note=f"#{f['number']} inferred", color=ORANGE))
    return out


def render(gray, films, marks, width=1800):
    x0 = int(max(0, min(f['input_x'] for f in films) - 120))
    x1 = int(min(gray.shape[1], max(f['input_x'] for f in films) + 120))
    s = width / (x1 - x0)
    view = cv2.cvtColor(cv2.resize(gray[:, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    for f in films:
        x, y = int((f['input_x'] - x0) * s), int(f['input_y'] * s)
        color = ORANGE if f['source'] == 'inferred' else GREEN
        cv2.line(view, (x, max(0, y - 22)), (x, y + 22), color, 2)
        cv2.putText(view, str(f['number']), (x - 8, max(14, y - 28 - 14 * (f['number'] % 2))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for m in marks:
        cv2.circle(view, (int((m['x'] - x0) * s), int(m['y'] * s)), 30, m['color'], 2)
    crops = []
    for m in marks[:8]:
        cx, cy = int(m['x']), int(m['y'])
        a, b = max(0, cx - 160), min(gray.shape[1], cx + 160)
        c0, c1 = max(0, cy - 220), min(gray.shape[0], cy + 220)
        crop = cv2.cvtColor(gray[c0:c1, a:b], cv2.COLOR_GRAY2BGR)
        for f in films:
            if a <= f['input_x'] < b:
                x, y = int(f['input_x'] - a), int(f['input_y'] - c0)
                color = ORANGE if f['source'] == 'inferred' else GREEN
                cv2.line(crop, (x, max(0, y - 30)), (x, min(crop.shape[0] - 1, y + 30)), color, 2)
                cv2.putText(crop, str(f['number']), (x - 8, max(14, y - 36)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        crop = cv2.copyMakeBorder(crop, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(crop, m['note'], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, m['color'], 1, cv2.LINE_AA)
        crop = cv2.copyMakeBorder(crop, 0, 440 + 24 - crop.shape[0], 0, 320 - crop.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
        crops.append(crop)
    if crops:
        per_row = width // 330
        rows = []
        for i in range(0, len(crops), per_row):
            chunk = crops[i:i + per_row]
            chunk += [np.full_like(crops[0], 30)] * (per_row - len(chunk))
            rows.append(np.hstack([np.pad(c, ((0, 6), (0, 10), (0, 0)), constant_values=30) for c in chunk]))
        strip = np.vstack(rows)
        strip = cv2.copyMakeBorder(strip, 0, 0, 0, max(0, view.shape[1] - strip.shape[1]), cv2.BORDER_CONSTANT, value=(30, 30, 30))
        view = np.vstack([view, np.full((8, view.shape[1], 3), 80, np.uint8), strip[:, :view.shape[1]]])
    return view


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True, help='output folder of run_nail_films.py')
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--ground-truth', type=Path, required=True)
    ap.add_argument('--reference-label', default='真值', help='what the reference count is, e.g. 众数 when no ground truth exists')
    ap.add_argument('--folder', default='检测不准')
    args = ap.parse_args()
    gt_rows = list(csv.DictReader(args.ground_truth.open(encoding='utf-8-sig')))
    truth = {r['image']: int(r['count']) for r in gt_rows}
    groups = {r['image']: r.get('group') for r in gt_rows}
    rows = list(csv.DictReader((args.run / 'summary.csv').open(encoding='utf-8-sig')))
    paths = {p.name: p for p in args.data.rglob('*') if p.suffix.lower() in {'.bmp', '.png', '.jpg', '.jpeg'}}
    review = args.run / args.folder
    review.mkdir(exist_ok=True)
    import shutil
    out_rows, cells = [], []
    for r in rows:
        gt = truth.get(r['image'])
        if gt is None or int(r['films']) == gt:
            continue
        det = json.loads((args.run / Path(r['overlay']).parent / 'film_detections.json').read_text(encoding='utf-8'))
        films, pitch = det['films'], det['pitch']
        marks = suspicious(films, pitch) if films else []
        gray = to_gray(read_image(paths[r['image']]))
        group = groups.get(r['image']) or r['label']
        folder = review / group
        folder.mkdir(exist_ok=True)
        stem = f"{Path(r['image']).stem}_{args.reference_label}{gt}_检测{r['films']}"
        name = f"{group}/{stem}_编号图.png"
        ok, buf = cv2.imencode('.png', render(gray, films, marks) if films else gray)
        buf.tofile(str(review / name))
        if (args.run / r['overlay']).exists():
            shutil.copyfile(args.run / r['overlay'], folder / f"{stem}_检测过程.png")
        diff = int(r['films']) - gt
        out_rows.append(dict(group=group, image=r['image'], label=r['label'], truth=gt, films=r['films'], error=diff,
                             regions=r.get('regions', ''), path_counts=r['path_counts'], path_vote=r['path_vote'],
                             suspicious='; '.join(f"{m['kind']} {m['note']}" for m in marks), your_count=''))
        cells.append(f"<section><h3>{html.escape(r['image'])} - {html.escape(args.reference_label)} {gt}, films {r['films']} ({diff:+d}), "
                     f"regions {html.escape(str(r.get('regions', '')))}, paths {html.escape(r['path_counts'])}</h3>"
                     f"<p>{html.escape(out_rows[-1]['suspicious']) or 'no spacing anomaly: check the stack ends'}</p>"
                     f"<a href='{name}'><img src='{name}'></a></section>")
    out_rows.sort(key=lambda o: (o['group'], o['image']))
    with (review / '检测不准清单.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]) if out_rows else ['image'])
        w.writeheader(); w.writerows(out_rows)
    (review / 'index.html').write_text(
        "<!doctype html><meta charset='utf-8'><title>films review</title><style>body{font:14px sans-serif;background:#1e1e1e;color:#ddd;margin:16px}"
        "img{max-width:100%}section{margin-bottom:40px}h3{margin:4px 0}p{color:#bbb}</style>"
        "<p>Green: counted film (number at the measured row). Orange: inferred. Circles: red = spacing &lt; 0.7 pitch (extra?), "
        "magenta = spacing &gt; 1.4 pitch (missed?). Crops below each image are full resolution.</p>" + ''.join(cells),
        encoding='utf-8')
    print(f'{len(out_rows)} images to review -> {review / "index.html"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
