"""Regression checks for physical periods independent of names and labels."""
from types import SimpleNamespace

import numpy as np
import pytest

from paper_counter import CounterConfig, PaperCounter
from paper_counter.pipelines.regions_generic.local_seams import compare_contact
from paper_counter.pipelines.regions_generic.repeat_units import review_scale


def sample(count, pitch, level, contrast, inside=.34, skew=0., seed=5):
    rng = np.random.default_rng(seed)
    width = 225
    y, x = np.mgrid[:(count+3)*pitch, :width]
    z = y - 1.5*pitch - skew*(x-width/2.) - .4*np.sin(x/32.)
    pos = z % pitch / pitch
    upper = np.exp(-((pos-.21)/.136)**4)
    lower = np.exp(-((pos-.79)/.136)**4)
    body = ((pos >= .21) & (pos <= .79)) * (inside+rng.normal(0., .04, z.shape))
    signal = np.maximum(upper+lower, body)
    field = level + contrast * ((z >= 0) & (z < count*pitch)) * signal
    return np.clip(field+rng.normal(0,1.5,z.shape),0,255).astype(np.uint8)


@pytest.mark.parametrize("args", [(13, 18, 0, 235), (21, 22, 32, 140), (29, 30, 12, 196),
                                  (17, 36, 61, 90), (31, 24, 5, 152), (16, 26, 27, 182)])
@pytest.mark.parametrize("skew", [0., .04])
def test_full_profile_with_variable_spacing_contrast_and_tilt(args, skew):
    result = PaperCounter(CounterConfig(algorithm="regions")).process(sample(*args, skew=skew))
    assert result.count == len(result.region_boxes) == args[0]
    assert result.period == pytest.approx(args[1], abs=1.)
    for i, box in enumerate(result.region_boxes):
        pair = box["evidence"]["repeat_unit"]
        assert pair["supporting_strips"] >= 2
        top, bottom = box["detection_xyxy"][1::2]
        first, second = pair["centers"]
        assert top <= first < second < bottom
        assert abs((top+bottom)/2 - (i+2)*args[1]) < .2*args[1]


def evidence(raw, centers, structure, pitch):
    groups = np.asarray(centers)
    bands = [dict(center=float(t)) for t in groups.ravel()]
    ids = np.arange(len(bands)).reshape(groups.shape)
    obs = dict(bounds=[(0, 75), (75, 150), (150, 225)],
               raw_signals=np.array([s.mean(axis=1) for s in np.split(raw, 3, axis=1)]),
               weights=np.full((3, len(raw)), 1./3.))
    return SimpleNamespace(optical_units=[dict(band_ids=list(group)) for group in ids],
                           bands=bands, structure=structure, pitch=pitch, pair_evidence_score=.8,
                           observation=obs, aligned_raw=raw, valid=np.ones_like(raw, bool))


def hypotheses(step):
    short = dict(period=step, acf=.4)
    long = dict(period=2*step, acf=.65)
    return dict(native_step=step, candidates=[long, short], selected=short)


def test_short_period_veto_requires_two_independent_strips():
    image = sample(15, 30, 20, 190)
    peaks = 45 + np.arange(15)[:, None]*30 + [6, 24]
    e = evidence(image, peaks, "double_bright", 30.)
    model = hypotheses(15.)
    period, audit, _ = review_scale(15., model, evidence=e)
    assert period == 30. and audit['previous_selection'] == model['selected']
    assert audit['repeat_review']['supporting_strips'] == 3
    e.observation['weights'][1:] = 0.
    assert review_scale(15., model, evidence=e)[0] == 15.
    e.observation['weights'][:] = 1./3.
    e.valid[:, 75:] = False
    assert review_scale(15., model, evidence=e)[0] == 15.


def test_ordinary_equal_bands_remain_separate_even_with_paired_proposals():
    y = np.arange(480)
    raw = np.repeat((35+135*np.cos(np.pi*y/15)**2)[:, None], 225, axis=1)
    e = evidence(raw, np.arange(15, 465, 15).reshape(-1, 2), "double_bright", 30.)
    period, audit, _ = review_scale(15., hypotheses(15.), evidence=e)
    assert period == 15.
    assert not audit['repeat_review']['confirmed']


@pytest.mark.parametrize("interrupted, expected", [(True, 16.), (False, 32.)])
def test_only_a_repeated_intermediate_seam_can_halve_a_long_period(interrupted, expected):
    y, x = np.mgrid[:32*20, :225]
    image = np.full(y.shape, 200., dtype=np.float32)
    image[(y % 32) < 4] = 20.
    if interrupted:
        image[((y-16) % 32 < 3) & ((x % 38) < 16)] = 20.
    e = evidence(image, np.arange(10, len(y), 16)[:, None], "single_bright", 32.)
    model = hypotheses(16.)
    model['selected'] = model['candidates'][0]
    period, _, _ = review_scale(32., model, evidence=e)
    assert period == expected
    e.pair_evidence_score = 5.
    assert review_scale(32., model, evidence=e)[0] == 32.


def test_contact_cost_does_not_infer_two_sheets_only_from_width():
    cuts = [dict(selected=True, relative_depth=.55), dict(selected=True, relative_depth=.62)]
    for ratio in (1.4, 2., 2.6):
        single = compare_contact(18., 10., [], width_ratio=ratio)
        isolated = compare_contact(18., 10., cuts[:1], width_ratio=ratio)
        double = compare_contact(18., 10., cuts, width_ratio=ratio)
        assert single['single_cost'] < single['pair_cost']
        assert isolated == single
        assert double['pair_cost'] < double['single_cost']
        assert double['prefer_pair']
    assert not compare_contact(18., 10., cuts, offset=8.99)['prefer_pair']
