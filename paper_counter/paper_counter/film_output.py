# -*- coding: utf-8 -*-
"""Overlay and JSON export for the films (nail carrier film) detector."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .coordinates import detection_to_original

GREEN, RED, BLUE, YELLOW, GREY = (0, 220, 0), (60, 60, 255), (255, 140, 0), (0, 255, 255), (28, 28, 28)


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise OSError(f'Cannot encode {path}')
    buf.tofile(str(path))


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(a, 0, 255).astype(np.uint8)


def _crop(result) -> tuple[int, int]:
    art = result.artifacts
    if art.get('final_films'):
        xs = [f['work_x'] for f in art['final_films']]
        return int(max(0, min(xs) - 120)), int(min(art['full'].shape[1], max(xs) + 120))
    return art['x0'], art['x1']


def _overview(result, width: int) -> np.ndarray:
    art = result.artifacts
    a, b = _crop(result)
    s = width / (b - a)
    view = cv2.cvtColor(_u8(art['full'][:, a:b]), cv2.COLOR_GRAY2BGR)
    view = cv2.resize(view, (width, max(1, round(view.shape[0] * s))), interpolation=cv2.INTER_AREA)
    primary, half, off = art.get('primary'), art.get('half', 1), art['x0'] - a
    if primary is None:
        return view
    chosen = {i for _, i in primary['films']}
    for i, t in enumerate(art['tracks']):
        pts = np.stack([(t[:, 1] + off) * s, (t[:, 0] + 1) * half * s], 1).astype(np.int32)
        cv2.polylines(view, [pts], False, GREEN if i in chosen else RED, 1, cv2.LINE_AA)
    for r in art['cuts']:
        if r['votes'] or r is primary:
            x = np.arange(len(r['pos']))[::8]
            pts = np.stack([(x + off) * s, (r['pos'][::8] + 1) * half * s], 1).astype(np.int32)
            cv2.polylines(view, [pts], False, BLUE, 3 if r is primary else 1, cv2.LINE_AA)
    for f in art['final_films']:
        x, y = int((f['work_x'] - a) * s), int(f['work_y'] * s)
        cv2.line(view, (x, y - 9), (x, y + 9), YELLOW, 2)
    return view


def _strip(result, width: int) -> np.ndarray | None:
    """The chosen cut straightened at full resolution, films numbered."""
    art = result.artifacts
    primary = art.get('primary')
    if primary is None:
        return None
    a, b = _crop(result)
    half, n = art['half'], len(primary['pos'])
    H = max(60, 5 * half)
    xs = np.arange(a, b)
    yc = (primary['pos'][np.clip(xs - art['x0'], 0, n - 1)] + 1) * half
    rows = np.clip(np.round(yc[None] + np.arange(-H, H)[:, None]).astype(int), 0, art['full'].shape[0] - 1)
    strip = cv2.cvtColor(_u8(art['full'][rows, xs[None]]), cv2.COLOR_GRAY2BGR)
    strip = cv2.copyMakeBorder(strip, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=GREY)
    for f in art['final_films']:
        x = int(round(f['work_x'])) - a
        color = GREEN if f['evidence'] >= .6 else (0, 140, 255)
        cv2.line(strip, (x, H - 14), (x, H + 14), color, 2)
        cv2.putText(strip, str(f['number']), (x - 9, 2 * H + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    out = []
    for k in range(0, strip.shape[1], width):
        c = strip[:, k:k + width]
        out.append(cv2.copyMakeBorder(c, 0, 6, 0, width - c.shape[1], cv2.BORDER_CONSTANT, value=GREY))
    return np.vstack(out)


def render_overlay(result, max_width: int = 1600) -> np.ndarray:
    d = result.debug_info
    lines = [f"Films: {result.count}   status: {d['status']}   confidence: {result.confidence:.2f}"]
    if d.get('period'):
        lines[0] += f"   pitch: {d['period']:.1f}px   method: {d.get('count_method')}"
    lines.append('Cuts (count/quality/irregularity): ' + '  '.join(
        f"{p['count']}/{p['quality']:.2f}/{p['irregularity']:.2f}{'*' if p['primary'] else ''}" for p in d['paths'] if p['votes']))
    lines += d['warnings']
    lines.append('blue: cuts (thick = used) | green: film tracks | red: rejected lines | yellow: counted films | orange number: weak evidence')
    header = np.full((26 * len(lines) + 10, max_width, 3), 28, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(header, t, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    parts = [header, _overview(result, max_width)]
    strip = _strip(result, max_width)
    if strip is not None:
        parts.append(strip)
    return np.vstack(parts)


def quality_image(result, max_width: int = 1600) -> np.ndarray:
    art = result.artifacts
    work = _u8(art['full'][:, art['x0']:art['x1']])
    heat = cv2.applyColorMap(_u8(255 * cv2.resize(art['Q'], (work.shape[1], work.shape[0]))), cv2.COLORMAP_JET)
    mix = cv2.addWeighted(cv2.cvtColor(work, cv2.COLOR_GRAY2BGR), .55, heat, .45, 0)
    width = min(max_width, mix.shape[1])
    height = max(1, round(mix.shape[0] * width / mix.shape[1]))
    return cv2.resize(mix, (width, height), interpolation=cv2.INTER_AREA)


def film_coordinates(result) -> list[dict[str, Any]]:
    debug = result.debug_info
    height, width = debug.get('input_original_shape', debug['image_shape'])[:2]
    rotation = debug.get('rotation_ccw_degrees', 0)
    films = []
    for film in debug['films']:
        x, y = film['input_x'], film['input_y']
        input_x, input_y = detection_to_original(x, y, rotation, width, height)
        films.append(dict(film, detection_x=x, detection_y=y, input_x=input_x, input_y=input_y))
    return films


def film_records(result) -> dict[str, Any]:
    d = result.debug_info
    return dict(count=result.count, status=d['status'], confidence=result.confidence,
                confidence_interpretation='agreement x cleanness x regularity; uncalibrated, not a probability',
                pitch=d.get('period'), films=film_coordinates(result), paths=d['paths'], warnings=d['warnings'],
                coordinates='input_x/input_y in the original image; detection_x/detection_y after requested rotation; '
                            'work_x/work_y in the films-vertical frame')


def save_films(result, output, cfg, full: bool = False) -> dict[str, Any]:
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    _write_png(directory / 'result_overlay.png', render_overlay(result, cfg.display_max_width))
    if full and result.artifacts.get('Q') is not None:
        _write_png(directory / 'quality_map.png', quality_image(result, cfg.display_max_width))
    records = film_records(result)
    (directory / 'film_detections.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    debug = {k: v for k, v in result.debug_info.items() if k != 'films'}
    (directory / 'debug_info.json').write_text(
        json.dumps(debug, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    return records
