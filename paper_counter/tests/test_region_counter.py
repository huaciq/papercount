from dataclasses import replace
import json
import numpy as np
import pytest
from paper_counter import CounterConfig,PaperCounter,PaperDetector
from paper_counter.region_counter import region_nms,select_nonconflicting


def stack(count=12,width=300,noise=0,weak=False):
    y,x=np.mgrid[:(count+3)*30,:width]
    curve=.02*(x-width/2)+1.2*np.sin(x/45)
    raw=np.full(y.shape,15.,dtype=float)
    for i in range(count):
        center=45+30*i
        for offset,amplitude in [(-5,130),(5,70 if weak else 130)]:
            # Some horizontal texture, without requiring a uniformly bright body.
            level=amplitude*(.8+.2*np.sin(x/15+i)**2)
            raw+=level*np.exp(-.5*((y-curve-center-offset)/1.4)**2)
    raw+=np.random.default_rng(5).normal(0,noise,raw.shape)
    return np.clip(raw,0,255).astype(np.uint8)


@pytest.mark.parametrize('weak',[False,True])
def test_complete_double_structure_is_one_box_not_locally_one_or_two(weak):
    result=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(stack(noise=1,weak=weak))
    assert result.count==len(result.region_boxes)==12
    assert result.period==pytest.approx(30,abs=1)
    assert result.paper_edge_tracks==[]
    used=[]
    for b in result.region_boxes:
        assert b['structure']=='double_bright'
        assert b['evidence']['bright_lobes']==2
        assert b['evidence']['dark_depth']>0
        used+=b['band_ids']
    assert len(used)==len(set(used))


def test_single_band_mode_is_an_explicit_different_unit():
    image=stack()
    a=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(image)
    b=PaperCounter(CounterConfig(algorithm='regions',region_structure='single_bright')).process(image)
    assert a.count==12 and b.count==24
    assert all(r['structure']=='single_bright' for r in b.region_boxes)


@pytest.mark.parametrize('value',[0,30,255])
def test_blank_regions_have_no_boxes(value):
    result=PaperCounter(CounterConfig(algorithm='regions')).process(np.full((300,225),value,np.uint8))
    assert result.count==0


def test_large_black_gap_is_not_a_complete_region():
    image=stack(count=12)
    image[170:290]=15
    result=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(image)
    assert result.count==8
    assert not any(b['aligned_xyxy'][1]<190 and b['aligned_xyxy'][3]>270 for b in result.region_boxes)


def test_two_isolated_bands_cannot_box_the_large_black_background():
    y=np.arange(400)[:,None]
    image=np.broadcast_to(15+130*np.exp(-.5*((y-60)/1.5)**2)+130*np.exp(-.5*((y-330)/1.5)**2),(400,225))
    result=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(image.astype(np.uint8))
    assert result.count==0


def test_missing_lobe_remains_unresolved_instead_of_changing_counting_unit():
    image=stack(count=12)
    image[196:205]=15 # Remove the first lobe of the sixth complete structure.
    result=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(image)
    assert result.count==11
    assert result.debug_info['region_detection']['unresolved_bands']
    assert all(b['evidence']['bright_lobes']==2 for b in result.region_boxes)


def test_nms_and_ownership_are_different_operations():
    a=dict(id='a',top=0.,bottom=12.,score=3.,band_ids=[0,1])
    duplicate=dict(id='duplicate',top=1.,bottom=13.,score=2.,band_ids=[0,1])
    shared=dict(id='shared',top=10.,bottom=22.,score=2.,band_ids=[1,2])
    next_unit=dict(id='next',top=20.,bottom=32.,score=3.,band_ids=[2,3])
    kept,log=region_nms([a,duplicate,shared,next_unit])
    assert {b['id'] for b in kept}=={'a','shared','next'}
    assert log[0]['candidate']=='duplicate'
    assert [b['id'] for b in select_nonconflicting(kept)]==['a','next']


def test_nms_records_the_first_accepted_overlapping_owner():
    right = dict(id='right', top=4., bottom=14., score=3.)
    left = dict(id='left', top=0., bottom=10., score=2.)
    middle = dict(id='middle', top=2., bottom=12., score=1.)
    kept, removed = region_nms([middle, left, right], threshold=.55)
    assert kept == [left, right]
    assert removed == [dict(candidate='middle', owner='right', reason='duplicate_region_iou')]


def test_api_compact_and_full_boxes_use_explicit_coordinates(tmp_path):
    from paper_counter.region_output import save_regions
    image=stack(count=6)
    cfg=CounterConfig(algorithm='regions',region_structure='double_bright')
    api=PaperDetector(config=cfg).detect(image,output_dir=tmp_path)
    assert api.count==6 and len(api.boxes)==6 and not api.tracks
    assert api.to_dict()['boxes']==api.boxes
    exported=json.loads((tmp_path/'detection_boxes.json').read_text(encoding='utf-8'))
    assert exported['count']==6 and not (tmp_path/'detection_points.csv').exists()
    for box in exported['boxes']:
        x1,y1,x2,y2=box['detection_xyxy']
        assert np.allclose(box['input_xyxy'],[x1+(image.shape[1]-225)//2,y1,x2+(image.shape[1]-225)//2,y2])
        assert box['overlay_xyxy'][1]==pytest.approx(y1+116)
    save_regions(api.raw_result,tmp_path/'full',cfg,full=True)
    assert (tmp_path/'full/region_arrays.npz').is_file()


def test_invalid_structure_is_rejected():
    with pytest.raises(ValueError,match='region_structure'):
        replace(CounterConfig(),region_structure='auto_switch_per_peak')


def test_auto_structure_is_chosen_once_and_detects_alternating_two_lobe_motif():
    cfg=CounterConfig(algorithm='regions')
    result=PaperCounter(cfg).process(stack(count=14,weak=True))
    assert result.debug_info['region_detection']['identity']['optical_structure_before_physical_sequence']=='double_bright'
    assert result.count==14
    assert {b['structure'] for b in result.region_boxes}=={'paper_body'}


def test_auto_does_not_blindly_pair_equally_spaced_single_bands():
    y=np.arange(450)[:,None];image=np.full((450,225),15.)
    for center in range(35,420,18):image+=130*np.exp(-.5*((y-center)/1.5)**2)
    result=PaperCounter(CounterConfig(algorithm='regions')).process(image.astype(np.uint8))
    assert result.count==len(range(35,420,18))
    rd=result.debug_info['region_detection']
    assert rd['identity']['optical_structure_before_physical_sequence']=='single_bright'
    assert rd['identity']['structure_selection']['physical_unit_ambiguous']


def test_auto_recognizes_equal_gap_but_alternating_width_lobes():
    y=np.arange(650)[:,None];image=np.full((650,225),15.)
    centers=list(range(40,610,20))
    for i,center in enumerate(centers):
        sigma=1.1 if i%2 else 2.8
        image+=130*np.exp(-.5*((y-center)/sigma)**2)
    result=PaperCounter(CounterConfig(algorithm='regions')).process(image.astype(np.uint8))
    rd=result.debug_info['region_detection']
    assert rd['identity']['optical_structure_before_physical_sequence']=='double_bright'
    assert rd['identity']['structure_selection']['alternating_shape_fractions']['width']>.55
    # There are 14 complete motifs plus one unmatched lobe. Explicit optical
    # mode still counts only complete motifs; physical mode may infer a partial
    # section, but must keep the full 40px cycle and expose that uncertainty.
    assert rd['thickness_postprocess']['normal_height']==pytest.approx(40,abs=1)
    assert len(centers)//2<=result.count<=len(centers)//2+1
    if result.count>len(centers)//2:
        assert rd['thickness_postprocess']['inferred_regions']>0
    explicit=PaperCounter(CounterConfig(algorithm='regions',region_structure='double_bright')).process(image.astype(np.uint8))
    assert explicit.count==len(centers)//2


def test_box_input_polygon_handles_requested_rotation_and_geometry(tmp_path):
    from paper_counter.coordinates import detection_to_original
    image=stack(count=6)
    vertical=np.rot90(image,-1).copy()
    cfg=CounterConfig(algorithm='regions',auto_geometry_enabled=True,region_structure='double_bright')
    a=PaperDetector(config=cfg).detect(image)
    b=PaperDetector(config=cfg).detect(vertical,rotate_ccw=True,output_dir=tmp_path)
    assert a.count==b.count==6
    for box in b.boxes:
        x1,y1,x2,y2=box['detection_xyxy']
        for (x,y),mapped in zip([(x1,y1),(x2,y1),(x2,y2),(x1,y2)],box['input_polygon']):
            px,py=detection_to_original(x-.5,y-.5,90,vertical.shape[1],vertical.shape[0],b.raw_result.debug_info['geometry_preprocessing'])
            assert np.allclose(mapped,[px+.5,py+.5])


@pytest.mark.parametrize('orientation', ['auto', 'ccw90'])
def test_local_deskew_counts_tilted_layers_without_the_textured_margin(orientation):
    height, width, count, pitch = 1110, 760, 60, 8
    y, x = np.mgrid[:height, :width]
    slope = np.tan(np.deg2rad(18))
    start = 280 + slope * width / 2
    surface = slope * (x - (width - 1) / 2) + 1.3 * np.sin(x / 48)
    distance = y - surface - start
    index = np.rint(distance / pitch)
    offset = distance - index * pitch
    texture = 21 + 5 * np.cos((y - .31 * x) / 3) + 6 * np.cos(.15 * x + .02 * y)
    image = np.where(distance < -pitch / 2, texture, 16.)
    image += ((index >= 0) & (index < count)) * (130 + 12 * np.sin(x / 29 + index)) * np.exp(-.5 * (offset / 1.25)**2)
    original = np.rot90(image.astype(np.uint8), -1).copy()
    if orientation == 'ccw90':
        gray = original.astype(np.uint16) * 257
        original = np.stack([gray, gray, gray, np.full_like(gray, 65535)], axis=2)

    config = CounterConfig(algorithm='regions', auto_geometry_enabled=True, region_structure='single_bright')
    result = PaperDetector(config=config).detect(original, orientation=orientation)
    geometry = result.raw_result.debug_info['geometry_preprocessing']
    assert geometry['geometry_method'] == 'source_strip_then_local_shear'
    assert geometry['detector_resampling_passes'] == 1
    assert geometry['rotation_degrees'] == pytest.approx(18, abs=2)
    assert result.count == count
    assert result.detection_shape[1] == 225
    assert all(a['detection_xyxy'][3] <= b['detection_xyxy'][1] for a, b in zip(result.boxes, result.boxes[1:]))

    # Each exported box must map to its actual layer in the untouched input.
    centers = np.array([np.mean(box['input_polygon'], axis=0) for box in result.boxes]) - .5
    raw_x, raw_y = centers[:, 1], height - 1 - centers[:, 0]
    raw_distance = raw_y - (slope * (raw_x - (width - 1) / 2) + 1.3 * np.sin(raw_x / 48)) - start
    assert raw_distance / pitch == pytest.approx(np.arange(count), abs=.3)


def test_local_deskew_preserves_a_nearly_horizontal_strip():
    height, width, count, pitch = 720, 520, 64, 8
    y, x = np.mgrid[:height, :width]
    distance = y - 95 - .01 * (x - width / 2)
    layer = np.rint(distance / pitch)
    offset = distance - layer * pitch
    image = 20 + 132 * ((0 <= layer) & (layer < count)) * np.exp(-.5 * (offset / 1.35)**2)

    result = PaperDetector(recipe='regions_generic_v1').detect(image.astype(np.uint8), orientation='keep')
    geometry = result.raw_result.debug_info['geometry_preprocessing']
    assert result.count == count
    assert result.detection_shape[1] == 225
    assert geometry['angle_estimation']['selected_source'] == 'source_strip'
    assert geometry['angle_estimation']['measured_angle_degrees'] == pytest.approx(.57, abs=.25)
    assert geometry['rotation_degrees'] == geometry['input_to_detection'][1][0] == 0.


@pytest.mark.parametrize('flip', [False, True])
def test_crop_keeps_a_detached_paper_and_ignores_a_local_reflection(flip):
    height, width, count, pitch = 5472, 230, 65, 7
    y, x = np.ogrid[:height, :width]
    slanted = y - .024 * (x - width / 2)
    distance = slanted - 160
    layer = np.rint(distance / pitch)
    offset = distance - layer * pitch
    image = 6 + 204 * ((layer >= 0) & (layer < count - 1)) * np.exp(-.5 * (offset / 1.1)**2)
    outer = 160 + (count - 2) * pitch + 35
    image += 38 * np.exp(-.5 * ((slanted - outer) / 1.2)**2)
    image += 170 * (abs(x - width / 2) < 11) * np.exp(-.5 * ((slanted - outer - 2 * pitch) / 1.1)**2)
    camera = np.rot90(np.rint(image).astype(np.uint8), -1)
    if flip:
        camera = np.fliplr(camera)

    result = PaperDetector(recipe='regions_generic_v1').detect(camera.copy())

    assert result.count == count
    centers = sorted(float(np.mean(np.asarray(box['input_polygon'])[:, 0])) for box in result.boxes)
    if flip:
        assert centers[-1] == pytest.approx(outer, abs=2.)
        assert centers[-1] - centers[-2] == pytest.approx(35., abs=2.)
    else:
        assert centers[0] == pytest.approx(height - 1 - outer, abs=2.)
        assert centers[1] - centers[0] == pytest.approx(35., abs=2.)


@pytest.mark.parametrize('use_fallback', [False, True])
def test_count_retains_distant_sloped_papers_on_both_ends(use_fallback, monkeypatch):
    if use_fallback:
        from paper_counter.pipelines.regions_generic import pipeline
        monkeypatch.setattr(pipeline, 'prepare_local_strip', lambda *args, **kwargs: None)

    height, width, count, pitch = 2350, 230, 64, 7
    y, x = np.ogrid[:height, :width]
    across = x - (width - 1) / 2
    distance = y - 700 - .021 * across
    layer = np.rint(distance / pitch)
    offset = distance - layer * pitch
    image = 6 + 204 * ((0 <= layer) & (layer < count)) * np.exp(-.5 * (offset / 1.1)**2)
    image += 190 * (abs(across - 30) < 9) * np.exp(-.5 * ((y - 106) / 1.2)**2)
    image += 174 * (abs(across + 35) < 10) * np.exp(-.5 * ((y - 2090) / 1.2)**2)

    detector = PaperDetector(recipe='regions_generic_v1')
    empty_ends = detector.detect(np.rint(image).astype(np.uint8), orientation='keep')
    assert empty_ends.count == count

    for row, slope, strength in ((200, .20, 106), (1720, -.14, 125)):
        image += strength * np.exp(-.5 * ((y - row - slope * across) / 1.35)**2)
    result = detector.detect(np.rint(image).astype(np.uint8), orientation='keep')

    assert result.count == count + 2
    extremes = [np.mean(np.asarray(box['input_polygon']), axis=0) for box in (result.boxes[0], result.boxes[-1])]
    for (x_center, y_center), (row, slope) in zip(extremes, ((200, .20), (1720, -.14))):
        assert y_center == pytest.approx(row + slope * (x_center - width / 2), abs=2.5)
    geometry = result.raw_result.debug_info['geometry_preprocessing']
    evidence = geometry['outer_layer_crop_evidence']
    assert evidence['full_axis_top_row'] < 220
    assert evidence['full_axis_bottom_row'] > 1700


def test_local_alignment_follows_different_slopes_in_one_stack(tmp_path):
    y, x = np.mgrid[:1000, :400]
    offset = x - 199.5
    centers = np.arange(100, 820, 12)
    image = np.full(y.shape, 16.)
    for center in centers:
        fraction = np.clip((center - 380) / 200, 0, 1)
        slope = .28 * fraction**2 * (3 - 2*fraction)
        edge = center + slope * offset + .00006 * fraction * offset**2
        image += 135 * np.exp(-.5 * ((y - edge) / 1.8)**2)

    result = PaperDetector(recipe='regions_generic_v1').detect(image.astype(np.uint8),
                                                               orientation='keep', output_dir=tmp_path)
    geometry = result.raw_result.debug_info['geometry_preprocessing']
    assert geometry['rotation_degrees'] == 0.
    assert result.count == len(centers)
    outlines = np.array([box['input_outline'] for box in result.boxes])
    n = outlines.shape[1] // 2
    left, right = outlines[:, 0], outlines[:, n-1]
    slopes = (right[:, 1] - left[:, 1]) / (right[:, 0] - left[:, 0])
    assert np.max(abs(slopes[:10])) < .02
    assert np.median(slopes[-10:]) == pytest.approx(.28, abs=.045)
    assert np.all(outlines[:-1, n:, 1][:, ::-1] <= outlines[1:, :n, 1] + 1e-6)
    saved = json.loads((tmp_path/'detection_boxes.json').read_text(encoding='utf-8'))['boxes']
    assert saved[-1]['input_outline'] == result.boxes[-1]['input_outline']
    assert saved[-1]['overlay_outline'][0][1] != saved[-1]['overlay_outline'][n-1][1]


@pytest.mark.parametrize('depth,fraction,expected', [(10., .73, 32), (0., .73, 31), (18., .31, 31)])
def test_close_papers_require_a_gray_seam_in_multiple_strips(depth, fraction, expected):
    count, pitch, width = 32, 14, 225
    y, x = np.mgrid[:(count + 4) * pitch, :width]
    rows = y - .5 * np.sin(x / 50.)
    centers = pitch * np.arange(2, count + 2)
    pair = count // 2
    seam = np.mean(centers[pair:pair + 2])
    image = 24 + 127 * np.exp(-.5 * ((rows - seam) / 7)**4)
    for center in np.delete(centers, [pair, pair + 1]):
        image += 130 * np.exp(-.5 * ((rows - center) / 3.7)**2)
    visible = (.08 <= x / width) & (x / width <= fraction)
    image -= depth * visible * np.exp(-.5 * ((rows - seam) / .85)**2)
    image += 2 * np.cos(x / 9) + np.random.default_rng(4).normal(0, .8, image.shape)

    result = PaperDetector(recipe='regions_generic_v1').detect(np.rint(image).astype(np.uint8))
    assert result.count == expected
    region = result.raw_result.debug_info['region_detection']
    splits = region['thickness_postprocess']['narrow_seam_splits']
    if expected == count:
        assert len(splits) == 1
        assert len(splits[0]['strip_evidence']) == 2
        recovered = [box for box in result.boxes if 'narrow_seam' in box['evidence']]
        assert len(recovered) == 2
        assert recovered[0]['detection_xyxy'][3] == recovered[1]['detection_xyxy'][1]
        native_seam = np.mean(np.asarray(recovered[0]['input_polygon'])[2:, 1])
        assert native_seam == pytest.approx(seam, abs=1.)
    else:
        assert splits == []


@pytest.mark.parametrize('second_ridge', ['all_strips', 'split_proposals', 'two_strips'])
def test_recover_off_center_seam_between_two_observed_faces(second_ridge):
    from paper_counter.pipelines.regions_generic.narrow_seams import split_narrow_seams

    spans = [(3, 16), (17, 28), (29, 41), (46, 65), (69, 82), (83, 96), (97, 110)]
    unit_index = 3
    all_strips = [0, 1, 2]
    bands = [dict(center=48, source_strips=all_strips)]
    if second_ridge == 'split_proposals':
        bands.extend([dict(center=55, source_strips=[0]), dict(center=58, source_strips=[1, 2])])
        lower_faces = [55, 58, 58]
    else:
        strips = [1, 2] if second_ridge == 'two_strips' else all_strips
        bands.append(dict(center=57, source_strips=strips))
        lower_faces = [57, 57, 57]
    units = [dict(id=str(i), top=top, bottom=bottom, band_ids=[], thickness_inferred=False, evidence={})
             for i, (top, bottom) in enumerate(spans)]
    units[unit_index]['band_ids'] = list(range(len(bands)))

    rows = np.arange(120)[:, None]
    raw_signals = (22 + 70 * np.exp(-.5 * ((rows - 48) / 1.8)**2)
                   + 195 * np.exp(-.5 * ((rows - lower_faces) / 2.5)**2))
    raw = np.repeat(raw_signals, 30, axis=1)
    observation = dict(raw_signals=raw_signals.T, weights=np.ones((3, 120)), bounds=[(0, 30), (30, 60), (60, 90)])
    repaired, splits = split_narrow_seams(units, bands, observation, np.full(120, 13.),
                                         raw=raw, valid=np.ones_like(raw, dtype=bool))

    assert len(repaired) == len(units) + 1
    assert len(splits) == 1 and splits[0]['cut_row'] == pytest.approx(51.5, abs=1.)
    if second_ridge == 'two_strips':
        assert [vote['strip'] for vote in splits[0]['strip_evidence']] == [1, 2]
    assert repaired[unit_index]['band_ids'] == [0]
    assert repaired[unit_index + 1]['band_ids'] == list(range(1, len(bands)))


def test_broad_paper_face_with_no_seam_does_not_add_a_sheet():
    count, pitch = 32, 14
    y, x = np.mgrid[:(count + 6) * pitch, :225]
    wide = count // 2
    centers = pitch * np.arange(2, count + 2)
    centers[:wide] -= 7
    centers[wide + 1:] += 7
    rows = y - .15 * np.cos(x / 50)
    image = np.full(rows.shape, 24.)
    for index, center in enumerate(centers):
        spread = 5.5 if index == wide else 2.25
        image += 147 * np.exp(-.5 * ((rows - center) / spread)**2)

    result = PaperDetector(recipe='regions_generic_v1').detect(np.rint(image).astype(np.uint8), orientation='keep')

    assert result.count == count
    audit = result.raw_result.debug_info['region_detection']['thickness_postprocess']
    assert len(audit['shared_source_merges']) == 1
    assert audit['shared_source_merges'][0]['reason'] == 'unsupported_split_inside_observed_face'
