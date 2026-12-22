"""Physical count/identity, uncertainty and public I/O for wave projection."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from paper_counter import PaperDetector, Recipe
from paper_counter.pipelines.corrugated_projection.grouping import group_cores
from paper_counter.pipelines.corrugated_projection.parameters import ProjectionGrouping, ProjectionParameters


def wave_boards(structures=(2, 2, 2), width=540, heights=(28,), seam=4):
    """Each board has shared internal liners and two outer liners at contact."""
    rows = 40+sum(heights[i % len(heights)]+3 for i in range(sum(structures)))+len(structures)*(3+seam)
    image = np.zeros((rows, width), np.uint8)
    x = np.arange(width)
    cursor, cores, boards = 20, [], []
    index = 0
    for layers in structures:
        start = cursor
        for _ in range(layers):
            height = heights[index % len(heights)]
            image[cursor:cursor+3] = 210
            a, b = cursor+3, cursor+3+height
            y = (a+b)/2+(height/2-2)*np.sin(2*np.pi*x/70+.3*index)
            cv2.polylines(image, [np.c_[x, np.rint(y)].astype(np.int32)], False, 235, 2)
            image[b:b+3] = 210
            cores.append((a, b))
            cursor = b
            index += 1
        boards.append((start, cursor+3))
        cursor += 6+seam
    return image, cores, boards


def full_width_recipe():
    return Recipe(recipe_id='full_width_projection_test', material_family='corrugated', count_unit='board',
                  pipeline='corrugated_wave_projection_v1', parameters=ProjectionParameters())


def detector(k=None, **overrides):
    payload = full_width_recipe().to_dict()
    payload['parameters']['preparation']['automatic_geometry'] = False
    payload['parameters']['grouping']['flute_layers_per_board'] = k
    for key, value in overrides.items():
        payload['parameters']['observation'][key] = value
    return PaperDetector(recipe=Recipe.from_dict(payload))


@pytest.mark.parametrize('k', [1, 2, 3])
def test_fixed_multiwall_counts_boards_once(k):
    image, expected, _ = wave_boards((k, k, k))
    result = detector(k).detect(image)
    assert len(result.core_layers) == len(expected)
    assert result.count == 3
    assert all(len(b['core_layer_ids']) == k for b in result.boxes)
    assert len({core for b in result.boxes for core in b['core_layer_ids']}) == len(expected)


def test_no_waves_cannot_be_counted_from_straight_liners():
    image = np.zeros((300, 540), np.uint8)
    image[20:280:20] = 230
    result = detector().detect(image)
    assert result.count == 0 and not result.core_layers
    assert result.status == 'insufficient_evidence'


def test_horizontal_fiber_noise_is_not_a_repeated_wave_layer():
    rng=np.random.default_rng(917)
    image=np.zeros((300,540),np.uint8)
    for top in range(30,270,40):
        image[top:top+12]=np.clip(rng.normal(160,35,(12,540)),0,255).astype(np.uint8)
    result=detector().detect(image)
    assert result.count==0 and not result.core_layers
    rejected=result.raw_result.debug_info['wave_projection']['quality']['rejected_bands']
    assert rejected and any('no_coherent_repeated_wave' in row['reasons'] for row in rejected)


def test_unknown_six_cores_preserve_alternative_board_counts():
    cores = [dict(id=f'core:{i}', partial=False, score=1.) for i in range(6)]
    edges = [dict(split_score=0., join_score=0., strong_split=False) for _ in range(5)]
    boards, audit = group_cores(cores, edges, ProjectionGrouping(allowed_layers=(2, 3)))
    assert audit['ambiguous']
    assert audit['count_range'] == [2, 3]
    assert {p['count'] for p in audit['count_hypotheses']} == {2, 3}
    assert sorted(i for b in boards for i in b['core_indices']) == list(range(6))


def test_fixed_structure_mismatch_does_not_round_up_or_invent_a_core():
    cores = [dict(id=f'core:{i}', partial=False, score=1.) for i in range(5)]
    edges = [dict(split_score=0., join_score=0., strong_split=False) for _ in range(4)]
    boards, audit = group_cores(cores, edges, ProjectionGrouping(flute_layers_per_board=2))
    assert len(boards) == 2
    assert audit['conflict'] and audit['ambiguous']
    assert audit['unassigned_core_ids'] == ['core:4']


@pytest.mark.parametrize('value', [True, 0, 4, 2.5, float('nan')])
def test_invalid_material_parameters_fail_before_inference(value):
    payload = Recipe.load('corrugated_wave_projection_strip_v2').to_dict()
    payload['parameters']['grouping']['flute_layers_per_board'] = value
    with pytest.raises(ValueError):
        Recipe.from_dict(payload)


def test_recipe_roundtrip_and_unknown_parameter_validation():
    recipe = Recipe.load('corrugated_wave_projection_strip_v2')
    assert Recipe.from_dict(recipe.to_dict()).to_dict() == recipe.to_dict()
    payload = recipe.to_dict()
    payload['parameters']['observation']['expected_count'] = 24
    with pytest.raises(ValueError, match='Unknown'):
        Recipe.from_dict(payload)


def test_strip_recipe_bounds_only_angle_analysis(monkeypatch):
    from paper_counter.pipelines.corrugated_projection import preparation

    recipe = Recipe.load('corrugated_wave_projection_strip_v2')
    options = recipe.parameters.preparation
    assert options.fast_deskew and options.strip_width_px == 255
    assert not ProjectionParameters().preparation.fast_deskew
    image, _, _ = wave_boards((1,)*8, width=1200)
    monkeypatch.setattr(preparation, 'stack_bounds', lambda im, strict: ((0, 0, 1200, len(im)), True))
    calls = []
    def capture(edges, rho, theta, **kwargs):
        calls.append((max(edges.shape), theta))
        return None
    monkeypatch.setattr(cv2, 'HoughLinesP', capture)
    frame, _ = preparation.prepare(image, options, auto_quarter_turn=False)
    assert calls == [(768, pytest.approx(np.pi/360))]
    assert frame.image.shape[1] == image.shape[1]
    assert frame.geometry['scale_x'] == frame.geometry['scale_y'] == 1
    payload = recipe.to_dict()
    payload['parameters']['preparation']['fast_deskew'] = 1
    with pytest.raises(ValueError, match='fast_deskew'):
        Recipe.from_dict(payload)


def test_parallel_illumination_has_no_tile_edges():
    from paper_counter.pipelines.corrugated_projection.observations import _illumination

    image = np.random.default_rng(19).uniform(0, 255, (781, 659)).astype(np.float32)
    expected = cv2.GaussianBlur(image, (0, 0), 25.)
    np.testing.assert_allclose(_illumination(image, 25.), expected, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize('width', [63, 254, 255, 256])
def test_paired_liner_profiles_match_independent_binary_openings(width):
    from paper_counter.pipelines.corrugated_projection.strip_structure import (
        inclined_liner_profile, liner_profiles)

    rng = np.random.default_rng(width)
    raw = rng.random((79, width))
    valid = rng.random(raw.shape) > .004
    bright, shaded = (raw > .39) & valid, (raw > .23) & valid
    profiles = liner_profiles(bright, valid, shaded=shaded)
    for mask, (support, tilt) in zip((bright, shaded), profiles):
        expanded = cv2.dilate(mask.astype(np.uint8), np.ones((5, 1), np.uint8))*valid
        kernel = np.ones((1, max(15, round(.36*width))), np.uint8)
        slopes = np.linspace(-.16, .16, 17)
        references = []
        for slope in slopes:
            shear = np.array([[1., 0., 0.], [-slope, 1., slope*(width-1)/2]])
            warped = cv2.warpAffine(expanded, shear, (width, len(raw)), flags=cv2.INTER_NEAREST)
            opened = cv2.morphologyEx(warped, cv2.MORPH_OPEN, kernel,
                                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
            references.append(opened.mean(axis=1))
        np.testing.assert_array_equal(support, np.max(references, axis=0))
        np.testing.assert_array_equal(tilt, np.where(support, slopes[np.argmax(references, axis=0)], 0.))
        partial, slopes = inclined_liner_profile(mask, valid, row_range=(11, 50))
        np.testing.assert_array_equal(partial[11:50], support[11:50])
        np.testing.assert_array_equal(slopes[11:50], tilt[11:50])


def test_neighbor_probe_preserves_evidence_inside_search_range():
    from paper_counter.pipelines.corrugated_projection.observations import observe

    image, _, _ = wave_boards((1,)*8, width=255, heights=(24, 40, 27))
    params = Recipe.load('corrugated_wave_projection_strip_v2').parameters
    args = (image, np.ones_like(image, bool), params.preparation, params.observation,
            dict(source_top_touched=True, source_bottom_touched=True))
    bands, _, _ = observe(*args)
    assert len(bands) >= 5
    for first, last in ((0, 1), (2, 4), (-2, -1)):
        a, b = bands[first]['top']+1, bands[last]['bottom']-1
        witnesses, _, _ = observe(*args, probe_rows=(a, b))
        expected = [{k: v for k, v in band.items() if k != 'id'} for band in bands
                    if band['bottom'] > a and band['top'] < b]
        assert witnesses == expected


def test_contact_scores_preserve_masked_medians_and_first_tie():
    from scipy.ndimage import maximum_filter1d
    from paper_counter.pipelines.corrugated_projection.grouping import _best_trough

    rng = np.random.default_rng(67)
    for width in (12, 13, 255):
        values = rng.uniform(0, 255, (24, width)).astype(np.float32)
        valid = rng.random(values.shape) > .12
        valid[0] = False
        best = dict(score=0.)
        expected = best
        for radius in (1, 2, 3, 6):
            flank = np.minimum(values[:-2*radius], values[2*radius:])
            delta = maximum_filter1d(flank-values[radius:-radius], size=7, axis=0, mode='nearest')
            for i, row in enumerate(delta):
                y = i+radius
                support = valid[i] & valid[y] & valid[y+radius]
                if not support.any():
                    continue
                coverage = float(np.mean(((flank[i] >= 35) & (row >= 10))[support]))
                contrast = float(np.median(np.maximum(row[support], 0)))
                score = coverage*min(1., contrast/20)
                if score > expected['score']:
                    expected = dict(score=score, y=float(y), coverage=coverage, contrast=contrast, radius=radius)
            best = _best_trough(values, valid, 0, len(values), radius, 10., best)
            assert best == expected

    values = np.tile(np.array([220, 0, 220, 0, 220], np.float32)[:, None], (1, 12))
    best = _best_trough(values, np.ones_like(values, bool), 0, 5, 1, 10., dict(score=0.))
    assert best['y'] == 1. and best['score'] == 1.


def test_blank_and_uint16_unicode_export(tmp_path):
    image, _, _ = wave_boards((2, 2))
    image16 = image.astype(np.uint16)*257
    before = image16.copy()
    result = detector(2).detect(image16, output_dir=tmp_path/'投影')
    np.testing.assert_array_equal(image16, before)
    assert result.count == 2
    assert result.count_unit == 'board'
    assert result.pipeline_id == 'corrugated_wave_projection_v1'
    assert len(result.instances) == result.count
    payload = result.to_dict()
    json.dumps(payload, allow_nan=False)
    assert len(payload['wave_projection']['core_layers']) == 4
    for name in ('instances.json', 'wave_projection.json', 'detection_boxes.json', 'resolved_recipe.yaml', 'result_overlay.png'):
        assert (tmp_path/'投影'/name).is_file()
    blank = detector().detect(np.zeros((80, 100), np.uint8))
    assert blank.count == 0 and blank.status == 'insufficient_evidence'


def test_auto_geometry_restores_original_coordinates_under_manual_rotation():
    image, _, _ = wave_boards((2, 2, 2))
    original = np.rot90(image, -1).copy()
    payload = full_width_recipe().to_dict()
    payload['parameters']['grouping']['flute_layers_per_board'] = 2
    engine = PaperDetector(recipe=Recipe.from_dict(payload))
    automatic = engine.detect(original)
    manual = engine.detect(original, rotate_ccw=True)
    assert automatic.count == manual.count == 3
    for a, b in zip(automatic.boxes, manual.boxes):
        np.testing.assert_allclose(a['input_polygon'], b['input_polygon'], atol=1.)
    for instance, box in zip(automatic.instances, automatic.boxes):
        assert instance.geometry['polygon'] == box['input_polygon']


def test_refined_crop_removes_outer_background_without_losing_original_coordinates(monkeypatch):
    from paper_counter.pipelines.corrugated_projection import preparation
    from paper_counter.pipelines.corrugated_projection.parameters import ProjectionPreparation

    image = np.zeros((450, 500), np.uint8)
    image[200:261, 90:410] = 210
    image[:, :35] = 255  # Bright fixture outside the located stack footprint.
    monkeypatch.setattr(preparation, 'estimate_quarter_turn', lambda _: (0, {}))
    monkeypatch.setattr(preparation, 'stack_bounds', lambda _, strict: ((52, 10, 450, 420), True))
    monkeypatch.setattr(preparation, 'estimate_angle', lambda _, bounded_analysis: (5., {}))
    frame, valid = preparation.prepare(image, ProjectionPreparation(refine_stack_crop=True))
    geometry = frame.geometry
    top, bottom = geometry['deskewed_crop_rows']
    assert top > 0 and bottom < geometry['deskewed_shape'][0]
    assert frame.image.shape[0] == bottom-top
    assert frame.image.max() == 210
    point = (250, 229)
    x, y = (np.asarray(geometry['input_to_detection']) @ np.array([*point, 1.]))[:2]
    assert valid[round(y), round(x)]
    assert frame.image[round(y), round(x)] == 210
    np.testing.assert_allclose(frame.to_input(x, y), point, atol=1e-8)


def test_adaptive_strip_projects_clear_region_and_remaps_original_coordinates(tmp_path):
    from paper_counter.preprocessing import read_image

    image, _, boards = wave_boards((1, 1, 1), width=780)
    image[boards[0][0]:boards[-1][1], :500] = 254
    payload = Recipe.load('corrugated_wave_projection_strip_v2').to_dict()
    payload['parameters']['preparation']['automatic_geometry'] = False
    payload['parameters']['grouping']['flute_layers_per_board'] = 1
    payload['runtime']['export'] = 'full_debug'
    result = PaperDetector(recipe=Recipe.from_dict(payload)).detect(image, output_dir=tmp_path)
    geometry = result.raw_result.debug_info['geometry_preprocessing']
    selection = geometry['strip_selection']
    left, right = selection['selected_x1'], selection['selected_x2']
    assert left >= 500 and right-left == 255
    assert result.count == 3
    assert result.raw_result.debug_info['wave_projection']['quality']['window_bounds'] == [(0, 255)]
    assert all(min(p[0] for p in box['input_polygon']) >= left-1 for box in result.boxes)
    np.testing.assert_array_equal(read_image(tmp_path/'prepared_input.png'), image[:, left:right])
    assert (tmp_path/'strip_selection.png').is_file()
    exported_selection = json.loads((tmp_path/'strip_selection.json').read_text(encoding='utf-8'))
    assert exported_selection['selected_x1'] == left


def test_mixed_wall_groups_follow_visible_contacts_with_nonuniform_heights():
    image, expected, _ = wave_boards((1, 3, 2, 1), heights=(24, 38))
    result = detector().detect(image)
    assert len(result.core_layers) == len(expected)
    assert result.count == 4
    assert [b['core_layer_count'] for b in result.boxes] == [1, 3, 2, 1]
    assert all(a['detection_xyxy'][3] <= b['detection_xyxy'][1]
               for a, b in zip(result.boxes, result.boxes[1:]))


def test_visible_strong_contact_cannot_be_crossed_to_fit_fixed_structure():
    cores = [dict(id=f'core:{i}', partial=False, score=1.) for i in range(4)]
    edges = [dict(split_score=1., join_score=0., strong_split=True) for _ in range(3)]
    boards, audit = group_cores(cores, edges, ProjectionGrouping(flute_layers_per_board=2))
    assert audit['conflict'] and audit['ambiguous']
    assert not boards and len(audit['unassigned_core_ids']) == 4


def test_fixed_strips_resync_at_measured_board_contacts():
    cores = [dict(id=f'core:{i}', partial=False, score=1.) for i in range(5)]
    edges = [dict(split_score=1. if i in {0, 2} else 0.,
                  join_score=1. if i in {1, 3} else 0., strong_split=i in {0, 2})
             for i in range(4)]
    config = ProjectionGrouping(flute_layers_per_board=2, resync_at_visible_contacts=True)
    boards, audit = group_cores(cores, edges, config)
    assert [board['core_indices'] for board in boards] == [[1, 2], [3, 4]]
    assert audit['unassigned_core_ids'] == ['core:0'] and audit['ambiguous']


def test_shaded_inclined_liner_separates_two_waves_in_one_projection_band():
    from paper_counter.pipelines.corrugated_projection.observations import split_wide_bands
    from paper_counter.pipelines.corrugated_projection.strip_structure import inclined_liner_profile

    raw = np.zeros((145,255), np.uint8)
    x = np.arange(raw.shape[1])
    liner_y = np.rint(65+.08*(x-127)).astype(int)
    raw[liner_y,x] = 95
    valid = np.ones(raw.shape, bool)
    bright, bright_slopes = inclined_liner_profile(raw > 130, valid)
    shaded, shaded_slopes = inclined_liner_profile(raw > 90, valid)
    rows = np.arange(raw.shape[0])
    profile = .2+np.exp(-((rows-46)/9)**2)+np.exp(-((rows-83)/9)**2)
    options = Recipe.load('corrugated_wave_projection_strip_v2').parameters.observation
    result, audit = split_wide_bands([(5,27),(33,98),(109,134)], profile, bright, bright_slopes,
                                    shaded, shaded_slopes, options)
    assert len(result) == 4 and len(audit) == 1
    assert abs(result[1][1]-65) <= 2
    assert result[2][0] == result[1][1] and audit[0]['source'] == 'shaded_liner'


def test_unresolved_wave_blocks_pairing_across_visible_gap():
    from paper_counter.pipelines.corrugated_projection.strip_verification import mark_unresolved_gaps

    cores = [dict(id='core:1',top=10,bottom=25,partial=False,score=1.),
             dict(id='core:2',top=55,bottom=70,partial=False,score=1.)]
    edges = [dict(split_score=0.,join_score=1.,strong_split=False)]
    band = dict(top=33,bottom=48,reasons=['no_coherent_repeated_wave'],mean_wave_activity=.012,
                effective_columns=.7,sustained_slope_fraction=.65)
    quality = dict(rejected_bands=[band])
    assert mark_unresolved_gaps(cores,edges,quality,.008) == [band]
    assert edges[0]['unresolved_wave_bands'] == [[33,48]]
    config = ProjectionGrouping(flute_layers_per_board=2,resync_at_visible_contacts=True)
    boards, audit = group_cores(cores,edges,config)
    assert not boards and audit['unassigned_core_ids'] == ['core:1','core:2']


def test_full_debug_and_excluded_partial_groups(tmp_path):
    image, _, _ = wave_boards((2, 2))
    payload = detector(2).recipe.to_dict()
    payload['runtime']['export'] = 'full_debug'
    result = PaperDetector(recipe=Recipe.from_dict(payload)).detect(image, output_dir=tmp_path)
    assert result.count == 2
    assert (tmp_path/'projection_arrays.npz').is_file()
    assert (tmp_path/'projection_profiles.png').is_file()
    assert (tmp_path/'wave_activity.png').is_file()
    for name in ('prepared_input.png', 'projection_source.png', 'projection_support.png'):
        exported = cv2.imread(str(tmp_path/name), cv2.IMREAD_GRAYSCALE)
        assert exported is not None and exported.shape == result.detection_shape
    cores = [dict(id='core:0', partial=True, score=1.), dict(id='core:1', partial=False, score=1.)]
    boards, audit = group_cores(cores, [dict(split_score=0., join_score=.8, strong_split=False)],
                                ProjectionGrouping(flute_layers_per_board=2))
    assert not boards and audit['partial_groups'] and audit['ambiguous']


def test_cli_batch_replays_projection_recipe_and_checks_geometry(tmp_path):
    import yaml
    root = Path(__file__).resolve().parents[1]
    folder = tmp_path/'inputs'
    folder.mkdir()
    image, _, _ = wave_boards((2, 2))
    cv2.imencode('.png', image)[1].tofile(folder/'纸板.png')
    single = folder/'single'
    single.mkdir()
    cv2.imencode('.png', image)[1].tofile(single/'另一种结构.png')
    excluded=folder/'thin'
    excluded.mkdir()
    (excluded/'invalid.png').write_bytes(b'not an image; excluded before inventory')
    recipe = tmp_path/'recipe.yaml'
    recipe.write_text(yaml.safe_dump(detector().recipe.to_dict(), allow_unicode=True), encoding='utf-8')
    material=tmp_path/'materials.json'
    material.write_text(json.dumps({'materials':{'.':2, 'single':1},'excluded_directories':['thin']}),encoding='utf-8')
    output = tmp_path/'batch'
    proc = subprocess.run([sys.executable, str(root/'scripts/batch_detect.py'), '--input', str(folder),
                           '--recipe', str(recipe), '--material-map', str(material),
                           '--workers', '1', '--output', str(output)],
                          capture_output=True, text=True, encoding='utf-8', errors='replace',
                          env={**os.environ, 'PYTHONIOENCODING':'utf-8'}, timeout=90)
    assert proc.returncode == 0, proc.stdout+proc.stderr
    verification = json.loads((output/'audit/verification.json').read_text(encoding='utf-8'))
    assert verification['source_matches_current'] and verification['inputs_unchanged']
    assert verification['exported'] == verification['pngs_verified'] == 2
    assert verification['algorithm']=='projection' and verification['material_map_applied']
    assert verification['excluded_directories']==['thin']
    rows = json.loads((output/'audit/results.json').read_text(encoding='utf-8'))
    assert {r['flute_layers_per_board']: r['count'] for r in rows} == {1: 4, 2: 2}
    for row in rows:
        assert row['algorithm'] == 'projection' and row['visible_core_count'] == 4
        assert row['cli_ms'] > 0
        assert row['geometry']['nonoverlap'] and row['geometry']['count_matches_boxes']


def test_material_map_longest_directory_match_and_missing_entry(tmp_path):
    from scripts.batch_detect import material_assignments, directory_prefix
    path=tmp_path/'map.json'
    path.write_text(json.dumps({'paper':1,'paper/double':2}),encoding='utf-8')
    recipe=Recipe.load('corrugated_wave_projection_strip_v2')
    _, selected=material_assignments(path,['paper/a.png','paper/double/b.png'],recipe)
    assert selected=={'paper/a.png':1,'paper/double/b.png':2}
    with pytest.raises(ValueError,match='no matching'):
        material_assignments(path,['other/a.png'],recipe)
    for unsafe in ('../paper','F:/paper','/paper'):
        with pytest.raises(ValueError):directory_prefix(unsafe)
    path.write_text(json.dumps({'.':True}),encoding='utf-8')
    with pytest.raises(ValueError,match='integer'):
        material_assignments(path,['a.png'],recipe)


def test_raw_contact_inside_activity_band_cannot_overlap_adjacent_boxes(monkeypatch):
    from paper_counter.pipelines.corrugated_projection import pipeline
    original = pipeline.measure_interfaces
    def drifting_contact(cores, raw, valid, parameters):
        edges = original(cores, raw, valid, parameters)
        edges[0]['seam_y'] = cores[1]['center']
        return edges
    monkeypatch.setattr(pipeline,'measure_interfaces',drifting_contact)
    image, _, _ = wave_boards((1,1,1))
    result=detector(1).detect(image)
    assert result.count==3
    assert all(a['detection_xyxy'][3] <= b['detection_xyxy'][1]
               for a,b in zip(result.boxes,result.boxes[1:]))
    edge=result.raw_result.debug_info['wave_projection']['interfaces'][0]
    assert edge['box_boundary_constrained']
    assert edge['seam_y'] != edge['box_boundary_y']
    assert result.status=='review_required'


def test_supported_liner_splits_two_cores_above_activity_floor():
    from paper_counter.pipelines.corrugated_projection.observations import split_at_liners
    y=np.arange(100)
    response=.2+np.exp(-.5*((y-30)/7)**2)+np.exp(-.5*((y-70)/7)**2)
    liner=np.exp(-.5*((y-50)/3)**2)
    bands,evidence=split_at_liners([(0,100)],response,liner,1.4)
    assert len(bands)==2 and evidence
    unsplit,_=split_at_liners([(0,100)],response,np.zeros(100),1.4)
    assert unsplit==[(0,100)]


def test_curved_double_wall_with_unequal_core_heights():
    image,expected,_=wave_boards((2,2,2),heights=(18,45))
    y,x=np.mgrid[:image.shape[0],:image.shape[1]].astype(np.float32)
    curved=cv2.remap(image,x,y-5*np.sin(2*np.pi*x/image.shape[1]),cv2.INTER_LINEAR)
    result=detector(2).detect(curved)
    assert len(result.core_layers)==len(expected)
    assert result.count==3
