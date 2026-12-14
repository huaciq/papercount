# -*- coding: utf-8 -*-
"""Synthetic checks for the films (nail carrier film) detector."""
from dataclasses import replace
import json
from pathlib import Path
import warnings

import numpy as np
import pytest

from paper_counter import CounterConfig, PaperCounter
from paper_counter.api import detect_papers
from paper_counter.recipe import Recipe

import paper_counter.film_counter as F
from paper_counter.film_counter import select_sequence

PITCH = 58
H, W = 1000, 2400


def cfg(**kw):
    return replace(CounterConfig(algorithm='films'), **kw)


def count(img, **kw):
    return PaperCounter(cfg(**kw)).process(img)


def positions(n, start=300, jitter=4, seed=0):
    rng = np.random.default_rng(seed)
    return [start + i * PITCH + int(rng.integers(-jitter, jitter + 1)) for i in range(n)]


def render(xs, *, nail=None, tilt=0.03, width=9, level=210., noise=3., skip=None, shape=(H, W), nail_level=255.):
    """Bright film lines on a dark gap; ``nail(yy, xx)`` marks blown-out nail areas."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full(shape, 8., np.float32)
    for i, x in enumerate(xs):
        m = np.abs(xx - x - tilt * (yy - h / 2)) <= width / 2
        if skip is not None:
            m &= ~skip(i, yy)
        img[m] = level
    if nail is not None:
        img[nail(yy, xx) & (xx > min(xs) - 20) & (xx < max(xs) + 20)] = nail_level
    img += np.random.default_rng(1).normal(0, noise, shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_plain_stack():
    r = count(render(positions(30)))
    assert r.count == 30 and r.debug_info['status'] == 'ok'
    assert abs(r.period - PITCH) < 3


def test_curved_dark_band_between_blown_out_nails_is_found():
    nail = lambda y, x: np.abs(y - 450 - 160 * np.sin(x / W * np.pi)) > 110
    xs = positions(34)
    r = count(render(xs, nail=nail))
    assert r.count == 34
    for f in r.debug_info['films']:          # the cut follows the curved band
        assert abs(f['input_y'] - 450 - 160 * np.sin(f['input_x'] / W * np.pi)) < 110


def test_film_interrupted_by_glare_is_still_counted():
    nail = lambda y, x: (np.abs(y - 500) < 60) & (x > 900) & (x < 1500)
    assert count(render(positions(30), nail=nail)).count == 30


def test_thickened_lines_on_some_rows_do_not_hide_films():
    """Leopard 1124 #25: glare widens a line to ~45 px over half the height."""
    xs = positions(30)
    img = render(xs)
    yy, xx = np.mgrid[0:H, 0:W]
    img[(np.abs(xx - xs[12] - 0.03 * (yy - H / 2)) < 22) & (yy > 500)] = 255
    assert count(img).count == 30


def test_background_speckle_is_not_counted():
    xs = positions(30)
    img = render(xs)
    rng = np.random.default_rng(2)
    for _ in range(1500):
        y, x = int(rng.integers(0, H - 12)), int(rng.integers(max(xs) + 70, W - 10))
        img[y:y + int(rng.integers(2, 12)), x:x + 3] = 230
    assert count(img).count == 30


def test_dust_and_fibres_are_not_counted():
    img = render(positions(30))
    rng = np.random.default_rng(3)
    for _ in range(80):
        y, x = int(rng.integers(0, H - 50)), int(rng.integers(320, 2000))
        img[y:y + int(rng.integers(5, 45)), x:x + 3] = 230
    assert count(img).count == 30


def test_soft_glare_line_beside_a_film_is_not_counted():
    xs = positions(30)
    img = render(xs).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    img += 110 * np.exp(-.5 * ((xx - xs[12] - 28 - 0.03 * (yy - H / 2)) / 9.) ** 2) * (yy > 300)
    assert count(np.clip(img, 0, 255).astype(np.uint8)).count == 30


def test_peeled_edge_is_not_a_second_sheet():
    xs = positions(30)
    img = render(xs)
    yy, xx = np.mgrid[0:H, 0:W]
    off = np.clip((350 - yy) / 350. * 28, 0, None)   # leaves the film at the top, merges at y=350
    img[(np.abs(xx - xs[15] - off - 0.03 * (yy - H / 2)) <= 4) & (yy < 350)] = 210
    assert count(img).count == 30


def test_two_sheets_lying_close_are_both_counted():
    xs = positions(30)
    xs.insert(16, xs[15] + int(.5 * PITCH))
    xs[17:] = [x + int(.5 * PITCH) for x in xs[17:]]   # a sheet adds thickness
    assert count(render(xs)).count == 31


def test_nothing_is_inserted_into_an_empty_gap():
    xs = positions(30)
    del xs[14]
    assert count(render(xs)).count == 29


def test_small_stack():
    assert count(render(positions(10))).count == 10


@pytest.mark.parametrize('change', [
    lambda a: a[:, ::-1].copy(), lambda a: a[::-1].copy(), lambda a: np.ascontiguousarray(a.T),
    lambda a: (a * .6).astype(np.uint8), lambda a: a.astype(np.uint16) * 257, lambda a: a[150:].copy()])
def test_count_is_invariant(change):
    nail = lambda y, x: np.abs(y - 480 - 80 * np.sin(x / W * 5)) > 150
    assert count(change(render(positions(26), nail=nail))).count == 26


def test_input_coordinates_after_transposition():
    xs = positions(25)
    r = count(np.ascontiguousarray(render(xs).T))
    assert r.debug_info['transposed'] is True
    f = r.debug_info['films'][0]
    assert abs(f['input_y'] - xs[0] - 0.03 * (f['input_x'] - H / 2)) < 8


def test_sequence_model_weighs_evidence_against_spacing():
    x = np.arange(20) * 58.
    assert len(select_sequence(x, np.ones(20), 58.)[0]) == 20
    weak = np.r_[x, 10 * 58. + 29]
    order = np.argsort(weak)
    co = np.r_[np.ones(20), .35][order]
    assert len(select_sequence(weak[order], co, 58.)[0]) == 20        # half-way line, weak evidence


def test_flat_image_and_tiny_image():
    img = np.full((400, 1200), 30, np.uint8)
    img[:, 300:900] = 120
    r = count(img)
    assert r.count == 0 and r.debug_info['status'] != 'ok'
    with pytest.raises(ValueError):
        count(np.zeros((40, 40), np.uint8))


def test_config_validation():
    for bad in (dict(film_min_pitch=80., film_max_pitch=40.), dict(film_trust=2.), dict(auto_geometry_enabled=True)):
        with pytest.raises(ValueError):
            cfg(**bad)
    assert CounterConfig.from_yaml(Path(__file__).parents[1] / 'configs' / 'nail_films.yaml').algorithm == 'films'


@pytest.mark.parametrize('pitch_range,status', [((30.1, 30.8), 'no_periodic_signal'), ((110, 130), 'no_films')])
def test_short_capture_exports_when_there_is_not_enough_film_evidence(tmp_path, pitch_range, status):
    row = np.where(np.arange(1500) % 120 < 9, 210, 8).astype(np.uint8)
    image = np.tile(row, (64, 1))
    config = cfg(film_min_pitch=pitch_range[0], film_max_pitch=pitch_range[1], display_max_width=1)
    result = detect_papers(image, config=config, output_dir=tmp_path)
    assert result.count == 0 and result.status == status
    assert result.films == result.instances == []
    assert (tmp_path / 'result_overlay.png').is_file()


def test_api_preset_and_exports(tmp_path):
    r = detect_papers(render(positions(20)), preset='nail_films', output_dir=tmp_path)
    assert r.pipeline_id == 'nail_films_v2' and r.count_unit == 'film'
    assert r.count == len(r.films) == len(r.instances) == 20
    assert r.boxes == r.tracks == []
    assert r.to_dict()['films'] == r.films
    assert (tmp_path / 'result_overlay.png').exists()
    assert json.loads((tmp_path / 'film_detections.json').read_text(encoding='utf-8'))['films'] == r.films
    assert Recipe.load(tmp_path / 'resolved_recipe.yaml').to_dict() == r.resolved_recipe
    assert json.loads((tmp_path / 'instances.json').read_text(encoding='utf-8'))['count'] == r.count


def test_recipe_and_original_coordinates_after_manual_rotation(tmp_path):
    xs = positions(12)
    r = detect_papers(render(xs, tilt=0), recipe='nail_film_regions_v1', orientation='ccw90', output_dir=tmp_path)
    assert r.recipe_id == 'nail_films_v2' and r.count == len(xs)
    assert r.raw_result.debug_info['orientation']['source'] == 'configuration'
    for film, instance in zip(r.films, r.instances):
        x, y = film['input_x'], film['input_y']
        assert x == W - 1 - film['detection_y'] and y == film['detection_x']
        assert instance.geometry == {'x': x, 'y': y}
    np.testing.assert_allclose(sorted(film['input_x'] for film in r.films), xs, atol=4)


def test_fast_evidence_equals_reference_definition():
    """CutEvidence (used for speed) must give exactly the reference co-existence."""
    nail = lambda y, x: np.abs(y - 480 - 80 * np.sin(x / W * 5)) > 150
    img = render(positions(26), nail=nail).astype(np.float32)
    r = count(img.astype(np.uint8)); A = r.artifacts
    Q, AA, _ = F.quality(A['R'], A['m'], r.period); pk = F.peaks_of(A['R'], AA, r.period)
    rng = np.random.default_rng(0)
    for cut in A['cuts']:
        cr, tr = cut['cand'], A['tracks']; ev = F.CutEvidence(cr, tr, cut['pos'], F.P['K'], pk, r.period)
        for sel in (np.arange(len(cr)), np.sort(rng.choice(len(cr), len(cr) // 2, replace=False))):
            base = [cr[k] for k in sel]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                ref = [F.coexistence(sorted(set(base) | {cr[k]}), tr, cut['pos'], F.P['K'], pk, r.period,
                                     only=sorted(set(base) | {cr[k]}).index(cr[k])) for k in range(len(cr))]
            assert np.array_equal(np.array(ref), ev.scores(sel))
