"""Projection-specific exports keep core layers, hypotheses and uncertainty."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ...coordinates import build_render_metadata
from ...preprocessing import display_preview
from ...region_output import box_coordinates
from .observations import projection_source, projection_support_mask
from .parameters import ProjectionPreparation


def core_coordinates(result):
    cores = result.debug_info['wave_projection']['core_layers']
    width = result.debug_info['image_shape'][1]
    boxes = [dict(core, number=i+1, detection_xyxy=[0., float(core['top']), float(width), float(core['bottom'])])
             for i, core in enumerate(cores)]
    return box_coordinates(SimpleNamespace(debug_info=result.debug_info, region_boxes=boxes))


def public_summary(result):
    wave = result.debug_info['wave_projection']
    summary = dict(core_layers=core_coordinates(result), visible_core_count=len(wave['core_layers']),
                   grouping=wave['grouping'], count_breakdown=result.debug_info['count_breakdown'],
                   count_interpretation=result.debug_info['count_interpretation'])
    selection = result.debug_info['geometry_preprocessing'].get('strip_selection')
    if selection is not None:
        summary['strip_selection'] = {key: value for key, value in selection.items() if key != 'candidates'}
    return summary


def strip_selection_preview(stack, selection, config):
    from ...visualization import display_uint8
    preview = display_uint8(display_preview(stack, config.display_max_height, config.display_max_width))
    image = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    height, width = preview.shape
    left, right = selection['selected_x1'], selection['selected_x2']
    left_px = min(width-1, int(round(left*width/stack.shape[1])))
    right_px = max(left_px, min(width-1, int(round(right*width/stack.shape[1]))-1))
    color = (0, 180, 255)
    cv2.rectangle(image, (left_px, 0), (right_px, height-1), color, 2)
    header = np.full((42, width, 3), 28, np.uint8)
    label = f'Selected X [{left}, {right}) | width {right-left} px'
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0]
    if width >= 100:
        cv2.putText(header, label, (7, 27), cv2.FONT_HERSHEY_SIMPLEX,
                    min(.65, (width-14)/text_width), color, 1, cv2.LINE_AA)
    return np.vstack([header, image])


def save_projection(result, directory, config, full=False):
    from ...visualization import display_uint8, write_png
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = result.artifacts['roi']
    gray = display_uint8(display_preview(raw, config.display_max_height, config.display_max_width))
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    sx, sy = canvas.shape[1]/raw.shape[1], canvas.shape[0]/raw.shape[0]
    prepared_preview = canvas.copy()
    wave = result.debug_info['wave_projection']
    for core in wave['core_layers']:
        y = int(round(core['center']*sy))
        cv2.line(canvas, (canvas.shape[1]-20, y), (canvas.shape[1]-1, y), (255, 220, 0), 1)
    for box in result.region_boxes:
        x1, y1, x2, y2 = box['detection_xyxy']
        color = (0, 220, 0) if box['instance_state'] == 'observed' else (0, 180, 255)
        a = (int(x1*sx), max(0, int(y1*sy)))
        b = (min(canvas.shape[1]-1, int(x2*sx)-1), min(canvas.shape[0]-1, int(y2*sy)-1))
        cv2.rectangle(canvas, a, b, color, 1)
        cv2.putText(canvas, f"B{box['number']}: {box['core_layer_count']} cores", (5, min(a[1]+13, canvas.shape[0]-2)),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    for partial in wave['grouping']['partial_groups']:
        ids = set(partial['core_layer_ids'])
        for core in wave['core_layers']:
            if core['id'] in ids:
                cv2.line(canvas, (0, int(core['center']*sy)), (30, int(core['center']*sy)), (0, 0, 255), 2)
    selection = result.debug_info['geometry_preprocessing'].get('strip_selection')
    header_height = 145 if selection is not None else 120
    width = max(900, 2*canvas.shape[1])
    header = np.full((header_height, width, 3), 28, np.uint8)
    counts = result.debug_info['count_breakdown']
    lines = [f"Wave projection | Estimated boards: {result.count} | Visible cores: {len(wave['core_layers'])}",
             f"Status: {result.debug_info['status']} | Confirmed hypotheses: {counts['confirmed']} | Uncertain: {counts['uncertain']}",
             f"Grouping: {wave['grouping']['mode']} | Conditional count range: {wave['grouping']['count_range']}",
             'Left: board hypotheses | Right: prepared stack | Orange: uncertain | Cyan ticks: observed cores | Red: excluded partial']
    if selection is not None:
        left, right = selection['selected_x1'], selection['selected_x2']
        lines.append(f'Detection uses X [{left}, {right}) of the deskewed stack | width {right-left} px')
    for i, line in enumerate(lines):
        cv2.putText(header, line, (8, 23+i*27), cv2.FONT_HERSHEY_SIMPLEX, .43, (235, 235, 235), 1, cv2.LINE_AA)
    body = np.full((canvas.shape[0], width, 3), 28, np.uint8)
    panel_width = canvas.shape[1]
    offset_x = (width-2*panel_width)//2 if selection is not None else 0
    body[:, offset_x:offset_x+panel_width] = canvas
    body[:, offset_x+panel_width:offset_x+2*panel_width] = prepared_preview
    overlay = np.vstack([header, body])
    write_png(directory/'result_overlay.png', overlay)
    metadata = build_render_metadata(result.debug_info, canvas.shape[1], canvas.shape[0],
                                      width, overlay.shape[0], header_height, offset_x)
    metadata['comparison_panel'] = dict(offset_x=offset_x+panel_width, offset_y=header_height,
                                         width=canvas.shape[1], height=canvas.shape[0], horizontal_mirror=False)
    def write(name, value):
        (directory/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    boxes = box_coordinates(result, metadata)
    write('detection_boxes.json', dict(count=result.count, unit='board', boxes=boxes, render_metadata=metadata,
                                       count_interpretation=result.debug_info['count_interpretation']))
    write('wave_projection.json', public_summary(result))
    write('debug_info.json', result.debug_info)
    write('render_metadata.json', metadata)
    with (directory/'detection_boxes.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['number', 'state', 'core_layer_ids', 'detection_x1', 'detection_y1', 'detection_x2', 'detection_y2'])
        for box in boxes:
            writer.writerow([box['number'], box['instance_state'], ','.join(box['core_layer_ids']), *box['detection_xyxy']])
    if full:
        import matplotlib.pyplot as plt
        artifacts = result.artifacts
        activity = artifacts['activity']
        if selection is not None:
            write('strip_selection.json', selection)
            write_png(directory/'strip_selection.png',
                      strip_selection_preview(artifacts['stack_before_strip'], selection, config))
        positive = activity[activity > 0]
        scale = max(float(np.percentile(positive, 99)) if positive.size else 1., 1e-8)
        write_png(directory/'wave_activity.png', np.clip(activity*255/scale, 0, 255).astype(np.uint8))
        write_png(directory/'prepared_input.png', display_uint8(raw))
        support = projection_support_mask(artifacts['valid'], artifacts['foreground_rows'])
        write_png(directory/'projection_support.png', support.astype(np.uint8)*255)
        if wave['quality'].get('reason') == 'insufficient_image_contrast':
            source_preview = np.zeros(raw.shape, np.uint8)
        else:
            preparation = ProjectionPreparation(**result.debug_info['resolved_recipe']['parameters']['preparation'])
            source = projection_source(artifacts['raw'], preparation)
            source_preview = np.rint(source*255).astype(np.uint8)
        write_png(directory/'projection_source.png', source_preview)
        names = ('profile', 'window_profiles', 'liner_profile', 'straight_liner_profile', 'valid', 'foreground_rows',
                 'inclined_liner_profile', 'shaded_liner_profile')
        np.savez_compressed(directory/'projection_arrays.npz', **{key:artifacts[key] for key in names if key in artifacts})
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True, constrained_layout=True)
        for index, profile in enumerate(artifacts['window_profiles']):
            axes[0].plot(profile, lw=.6, alpha=.5, label=f'window {index+1}')
        axes[0].plot(artifacts['profile'], color='black', lw=.9, label='fused wave activity')
        axes[1].plot(artifacts['liner_profile'], lw=.7, label='raw bright liner occupancy')
        axes[1].plot(artifacts['straight_liner_profile'], lw=.6, alpha=.7, label='long liner support')
        if 'shaded_liner_profile' in artifacts:
            axes[1].plot(artifacts['shaded_liner_profile'], lw=.6, alpha=.65, label='inclined / shaded liner support')
            for cut in wave['quality'].get('inclined_liner_splits', []):
                axes[0].axvline(cut['y'], color='darkorange', lw=.8, linestyle='--')
        for core in wave['core_layers']:
            axes[0].axvspan(core['top'], core['bottom'], color='cyan', alpha=.15)
        for edge in wave['interfaces']:
            axes[1].axvline(edge['seam_y'], color='red' if edge['strong_split'] else 'orange', lw=.7)
        for ax in axes:
            ax.legend(loc='upper right', fontsize=7)
        axes[1].set_xlabel('Prepared Y row (native pixels); values aggregate across X')
        fig.savefig(directory/'projection_profiles.png', dpi=120)
        plt.close(fig)
