"""Single-frame contacts, highlights and near-limit sampling."""
import json

import numpy as np
import pytest

from paper_counter import PaperDetector
from paper_counter.pipelines.regions_generic.local_seams import matching_fragments, trace_seam
from paper_counter.pipelines.regions_generic.narrow_seams import split_narrow_seams
from paper_counter.pipelines.regions_generic.preparation import _short_period_strip


def paired(pitch, windows, slope=0., seed=3, smear=.6):
    # Position a single wide face between two otherwise regular series.
    y = np.arange(225)[:, None] - 112
    x = np.arange(2200)[None, :] - slope*y
    pixel = np.full((225, 2200), 3., dtype=float)
    for j in range(64):
        if j in (24, 25):
            continue
        middle = 660 + j*pitch
        cols = np.arange(middle-55, middle+55)
        pixel[:, cols] += 240.*np.exp(-.5*((x[:, cols]-middle)/(.185*pitch))**2)
    z = x - (660+24.5*pitch)
    pixel += 252*np.exp(-.5*(z/(.49*pitch))**6)
    for left, right, dh in windows:
        pixel[left:right] -= 176.*np.exp(-.5*((z[left:right]-dh)/smear)**2)
    noise = np.random.default_rng(seed).normal(0, 1.15, pixel.shape)
    return np.clip(np.rint(pixel+noise), 0, 255).astype(np.uint8)


def test_two_short_notches_on_one_side_can_recover_a_missed_crest():
    frame = paired(6, [(144, 149, 0), (195, 200, 0)], slope=.13)
    detector = PaperDetector(recipe="regions_generic_v1")
    for data in (frame, np.rot90(frame).astype(np.uint16)*257):
        r = detector.detect(data, orientation="auto")
        assert r.count == len(r.boxes) == len(r.instances) == 64
        assert r.raw_result.debug_info['stage_counts']['raw_profile_bands'] == 63
        split = [b for b in r.boxes if b["thickness_inferred"]]
        assert len(split) == 2
        e = split[0]["evidence"]
        assert e["contact_score"] < .5
        assert e["contact_review"]["decision"] == "aligned_fragments"
        assert sum(t.get("selected", False) for t in e["contact_review"]["fragments"]) == 2
        assert split[0]["detection_xyxy"][3] == split[1]["detection_xyxy"][1]
        json.dumps(r.to_dict(), allow_nan=False)


@pytest.mark.parametrize("slope", [0., .08, -.12])
def test_partial_contact_or_thick_sheet_do_not_depend_on_previous_frame(slope):
    detector = PaperDetector(recipe="regions_generic_v1")
    for marks, expected in [([(144, 151, 0), (194, 202, 0)], 64), ([], 63),
                            ([(144, 151, 0)], 63), ([(144, 151, -1.5), (194, 202, 1.5)], 63)]:
        r = detector.detect(paired(9, marks, slope), orientation="auto")
        assert r.usable_count == expected
        assert sum(b["thickness_inferred"] for b in r.boxes) == (2 if expected == 64 else 0)


def test_sparse_support_needs_two_aligned_pieces_and_valid_pixels():
    gray = np.full((24, 225), 225., np.float32)
    gray[12, 147:158] = 30.
    gray[12, 198:224] = 20.
    valid = np.ones_like(gray, bool)
    runs = trace_seam(gray, 2, 22, 12., 9., valid)
    assert [(r['x0'], r['x1']) for r in runs] == [(147, 158), (198, 224)]
    assert matching_fragments(runs, 225, 9.) == pytest.approx(.5)
    valid[:, 147:158] = False
    assert matching_fragments(trace_seam(gray, 2, 22, 12., 9., valid), 225, 9.) is None
    # Two dark marks at different depths cannot corroborate each other.
    gray[12, 198:224] = 225.
    gray[8, 198:224] = 30.
    assert matching_fragments(trace_seam(gray, 2, 22, 12., 9.), 225, 9.) is None


def test_generic_three_strip_can_recover_two_openings_within_one_strip():
    raw = np.full((80, 225), 225., np.float32)
    raw[39:41, 154:164] = 50
    raw[39:41, 198:208] = 50
    observation = dict(bounds=[(0,75),(75,150),(150,225)], weights=np.ones((3,80)),
                       raw_signals=np.full((3,80),225.))
    bounds = [0, 10, 20, 30, 50, 60, 70, 80]
    units = [dict(top=a, bottom=b, id=str(k), band_ids=[k], evidence={}, thickness_inferred=False)
             for k, (a, b) in enumerate(zip(bounds, bounds[1:]))]
    bands = [dict(center=(u['top']+u['bottom'])/2) for u in units]
    out, splits = split_narrow_seams(units, bands, observation, np.full(80, 10.),
                                    raw=raw, valid=np.ones_like(raw, bool))
    assert len(out) == 8 and splits[0]['decision'] == 'aligned_fragments'
    assert out[3]['bottom'] == out[4]['top']
    assert out[3]['thickness_inferred'] and out[4]['thickness_inferred']


def test_native_spectrum_rejects_isolated_texture_and_longer_periods():
    y = np.arange(200)[:, None]
    bright = np.tile(np.where(y % 2, 225, 22), (1, 450)).astype(np.uint8)
    assert _short_period_strip(bright, 225)[2] == pytest.approx(2., abs=.05)
    bright[:, 90:] = 25
    assert _short_period_strip(bright, 225) is None
    ordinary = np.tile(np.where(y % 6 < 3, 220, 21), (1, 450)).astype(np.uint8)
    assert _short_period_strip(ordinary, 225) is None


def test_spacing_inference_is_explicit_and_needs_more_than_a_wide_plateau():
    detector = PaperDetector(recipe="regions_generic_v1")
    for extra, change, expected in ((False, .4, 64), (True, 0, 64), (True, .4, 65)):
        # One irregularly exposed highlight or a flat wide one at the
        # same pitch. Only corroborated space AND area can add an estimate.
        gray = np.zeros((225, 2000), dtype=np.float32)
        for j in range(64):
            if j != 31:
                center = 550 + 7*j + 7*(j > 31 and extra)
                gray[:, center-2:center+2] = 255
        radius = 2.8 + change*np.sin(np.arange(225)[:, None]/20.)
        offset = abs(np.arange(2000)[None, :] - (550 + 7*31 + 3*extra))
        gray += np.clip(255*(radius+.5-offset), 0., 255.)
        r = detector.detect(np.clip(gray, 0, 255).astype(np.uint8), orientation="auto")
        assert r.count == expected
        est = [b for b in r.boxes if b["thickness_inferred"]]
        if expected == 65:
            assert len(est) == 2
            for b in est:
                review = b["evidence"]["contact_review"]
                assert review["decision"] == "clipped_spacing_estimate"
                assert review["geometry"]["accepted"] and not review["fragments"]
            assert r.status == "review_required"
        else:
            assert not est
