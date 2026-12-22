"""Worker adapter. Count one complete flute per optical unit; the host owns sheet conversion."""
from pathlib import Path
import csv
import json
import zlib

import cv2
import numpy as np
import yaml

from ._assets import LABELS, RECIPE
from ._engine.api import PaperDetector
from ._engine.coordinates import build_render_metadata
from ._engine.instances import counted_instances
from ._engine.preprocessing import display_preview, read_image
from ._engine.recipe import Recipe
from ._engine.region_output import box_coordinates

PRESET = 'regions_generic_v1'  # routing key used by the existing Qt worker slot
UNIT = 'optical_unit'
MASKS = {key: np.frombuffer(zlib.decompress(data), np.uint8).reshape(h, w)
         for key, ((w, h), data) in LABELS.items()}


def _text(canvas, key, x, y, color):
    alpha = MASKS[key][:, :, None].astype(np.float32)/255
    h, w = alpha.shape[:2]
    area = canvas[y:y+h, x:x+w]
    area[:] = area*(1-alpha) + np.asarray(color, np.float32)*alpha


def _overlay(raw, status, config, directory):
    """Same adjacent mirrored reference strip and coordinate convention as the original Worker."""
    roi = raw.artifacts['roi']
    preview = display_preview(roi, config.display_max_height, config.display_max_width)
    if preview.dtype == np.uint16:
        preview = np.rint(preview/257.).astype(np.uint8)
    gray = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
    h, w = preview.shape
    header = 100
    image = np.full((header+h, max(510, 2*w), 3), 29, np.uint8)
    image[header:, :w] = gray
    image[header:, w:2*w] = gray[:, ::-1]
    canvas = image[header:, :w]
    sx, sy = w/roi.shape[1], h/roi.shape[0]
    for box in raw.region_boxes:
        x1, y1, x2, y2 = box['detection_xyxy']
        a = (int(round(x1*sx)), max(0, int(round(y1*sy))))
        b = (min(w-1, int(round(x2*sx))-1), min(h-1, int(round(y2*sy))-1))
        color = (33, 216, 87) if box['instance_state'] == 'observed' else (0, 174, 255)
        cv2.rectangle(canvas, a, b, color, 1)
        text = str(box['number'])
        pos = (4, min(h-2, (a[1]+b[1])//2+5))
        cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    _text(image, 'title', 14, 12, (246, 246, 246))
    label = str(raw.count) if status != 'insufficient_evidence' else '--'
    cv2.putText(image, label, (142, 34), cv2.FONT_HERSHEY_SIMPLEX, .92, (240, 240, 240), 2, cv2.LINE_AA)
    colors = {'ok': (87, 222, 121), 'review_required': (0, 183, 255), 'insufficient_evidence': (86, 106, 255)}
    _text(image, status, image.shape[1]-MASKS[status].shape[1]-16, 15, colors[status])
    _text(image, 'unit', 15, 50, (220, 220, 220))
    _text(image, 'legend', 15, 73, (190, 190, 190))
    success, png = cv2.imencode('.png', image)
    if not success:
        raise OSError('Failed to encode result_overlay.png')
    png.tofile(directory/'result_overlay.png')
    metadata = build_render_metadata(raw.debug_info, w, h, image.shape[1], image.shape[0], header)
    metadata['comparison_panel'] = dict(offset_x=w, offset_y=header, width=w, height=h,
                                        horizontal_mirror=True, gap_px=0)
    return metadata


def _export(directory, result, config):
    directory.mkdir(parents=True, exist_ok=True)
    raw = result.raw_result
    metadata = _overlay(raw, result.status, config, directory)
    boxes = box_coordinates(raw, metadata)

    def dump(name, data):
        (directory/name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                                               separators=(',', ':')), encoding='utf-8')

    dump('render_metadata.json', metadata)
    dump('detection_boxes.json', dict(count=result.count, unit=UNIT, structure='flute_layer',
                                      physical_sheet_identity='unverified', boxes=boxes,
                                      render_metadata=metadata, bounds='x2/y2 exclusive'))
    dump('instances.json', dict(schema_version=1, count=result.count, count_unit=UNIT,
                                pipeline_id=result.pipeline_id, recipe_id=result.recipe_id,
                                coordinate_system='original_input', instances=[x.to_dict() for x in result.instances]))
    dump('debug_info.json', raw.debug_info)
    (directory/'resolved_recipe.yaml').write_text(
        yaml.safe_dump(result.resolved_recipe, allow_unicode=True, sort_keys=False), encoding='utf-8')
    with (directory/'detection_boxes.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['编号','结构类型','检测x1','检测y1','检测x2','检测y2','得分','原图外接框x1','原图外接框y1','原图外接框x2','原图外接框y2'])
        for b in boxes:
            writer.writerow([b['number'], b['structure'], *b['detection_xyxy'], b['score'], *b['input_xyxy']])
    (directory/'boxes_README.md').write_text(
        '每个框计一层完整瓦楞芯。纸板张数由上位机换算。右侧为同一条带的镜像。原图坐标见 input_polygon。\n',
        encoding='utf-8')


class RegionsDetector:
    def __init__(self):
        recipe = Recipe.from_dict(RECIPE)
        if recipe.parameters.grouping.flute_layers_per_board != 1:
            raise ValueError('Wave Worker requires one flute per output box')
        self._detector = PaperDetector(recipe=recipe)

    def detect(self, image, *, output_dir):
        pixels = read_image(image)
        storage_dtype = str(pixels.dtype)
        if pixels.dtype == np.uint16:
            # Some hosts expand 8-bit samples to 16 bits by duplicating
            # each byte (v * 257). Undo only that lossless encoding before
            # affine interpolation. Keep genuine high-precision frames.
            pairs = pixels.view(np.uint8).reshape(-1, 2)
            if np.array_equal(pairs[:, 0], pairs[:, 1]):
                pixels = pixels.astype(np.uint8)
        result = self._detector.detect(pixels, orientation='auto')
        raw = result.raw_result
        raw.debug_info.update(input_image=str(Path(image).resolve()), input_storage_dtype=storage_dtype,
                              decoded_dtype=str(pixels.dtype))
        if len(raw.region_boxes) != result.count or any(len(b['core_layer_ids']) != 1 for b in raw.region_boxes):
            raise ValueError('Expected exactly one complete flute per counted box')
        for box in raw.region_boxes:
            box.update(id=box['core_layer_ids'][0], structure='flute_layer',
                       physical_sheet_identity='unverified', partial=False)
        result.boxes = box_coordinates(raw)
        result.count_unit = UNIT
        result.preset = PRESET
        result.instances = counted_instances(result.count, UNIT, result.boxes, [])
        raw.debug_info['count_interpretation'] = 'One complete flute per optical unit. Host converts units to sheets.'
        raw.debug_info['region_detection'] = dict(unit=UNIT, structure='flute_layer')
        _export(Path(output_dir), result, self._detector.config)
        return result
