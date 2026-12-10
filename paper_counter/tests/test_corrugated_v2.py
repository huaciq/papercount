"""Nonuniform bodies, observed boundaries and explicit algorithm versions."""
from dataclasses import replace
import json

import cv2
import numpy as np
import pytest

from paper_counter import PaperDetector, Recipe
from paper_counter.corrugated_regions import segment_corrugated_bodies
from paper_counter.pipelines.corrugated_body.parameters_v2 import CorrugatedBoundaryParameters
from paper_counter.pipelines.corrugated_body.segmentation import (
    segment_evidence_guided, select_observed_partition, strong_seam_skip_costs)
from test_corrugated_regions import observations


def test_observed_gray_seam_can_outweigh_uniform_thickness_texture():
    # Two real bodies are 48 and 72 pixels thick. A weaker texture at 60
    # must not replace the stronger measured seam solely to make both equal.
    positions = np.array([0, 48, 60, 120])
    seams = [dict(y=48, coverage=1., bright_web_fraction=0., gray_depth=80.),
             dict(y=60, coverage=.8, bright_web_fraction=.4, gray_depth=20.)]
    dark_prefix = np.zeros(121)
    old_indices, _ = select_observed_partition(positions, seams, dark_prefix, 60.)
    weights, _ = strong_seam_skip_costs(seams, {'contrast': 200.}, CorrugatedBoundaryParameters())
    new_indices, _ = select_observed_partition(positions, seams, dark_prefix, 60., weights)
    assert positions[old_indices].tolist() == [0, 60, 120]
    assert positions[new_indices].tolist() == [0, 48, 120]


def test_bright_flute_web_prevents_strong_boundary_reward():
    seams = [dict(y=50, coverage=1., bright_web_fraction=.25, gray_depth=170.),
             dict(y=100, coverage=1., bright_web_fraction=0., gray_depth=4.),
             dict(y=150, coverage=.5, bright_web_fraction=0., gray_depth=170.)]
    weights, audit = strong_seam_skip_costs(seams, {'contrast': 200.}, CorrugatedBoundaryParameters())
    assert weights == [0., 0., 0.]
    assert not any(e['strong_transverse_evidence'] for e in audit['seam_evidence'])


def test_seam_free_body_has_no_invented_cuts_even_with_large_skip_weight():
    raw = np.zeros((420,225),np.float32)
    raw[40:380] = 220
    bands, units, valid = observations(raw, range(60,380,40))
    result, audit = segment_evidence_guided(raw,valid,bands,units,40,
        CorrugatedBoundaryParameters(strong_seam_skip_cost=100.))
    assert len(result) == 1
    assert audit['selected_seams'] == []
    assert not audit['boundary_selection']['creates_boundaries']


def test_v2_preserves_crossing_flute_webs_and_gray_contact_seams():
    raw = np.full((850,225),8.,np.float32)
    centers=[]
    for top in range(40,820,130):
        bottom=top+120
        raw[top:top+5]=230
        raw[bottom-5:bottom]=230
        for x in (25,125):
            cv2.fillConvexPoly(raw,np.array([[x,top],[x+14,top],[x+65,bottom-1],
                                            [x+51,bottom-1]],np.int32),230)
        centers.extend([top+2,bottom-3])
    bands,units,valid=observations(raw,centers)
    result,audit=segment_evidence_guided(raw,valid,bands,units,40,CorrugatedBoundaryParameters())
    assert len(result)==6
    assert audit['observed_seams']['cavity_rows_rejected']>300
    assert not any(u['thickness_inferred'] for u in result)

    raw=np.full((300,225),15.,np.float32)
    raw[40:250]=210
    for y in range(70,250,30):raw[y-1:y+1]=165
    bands,units,valid=observations(raw,range(55,250,30))
    result,audit=segment_evidence_guided(raw,valid,bands,units,30,CorrugatedBoundaryParameters())
    assert len(result)==7
    assert set(audit['selected_seams'])<={s['y'] for s in audit['observed_seams']['candidates']}


def test_zero_evidence_weight_reproduces_original_partition():
    raw=np.zeros((420,225),np.float32)
    for top in (35,90,155,210,275,330):raw[top:top+44]=220
    bands,units,valid=observations(raw,(55,110,175,230,295,350))
    old,old_audit=segment_corrugated_bodies(raw,valid,bands,units,55)
    new,new_audit=segment_evidence_guided(raw,valid,bands,units,55,
        CorrugatedBoundaryParameters(strong_seam_skip_cost=0.))
    assert new==old
    assert new_audit['selected_seams']==old_audit['selected_seams']
    assert new_audit['sequence_cost']==old_audit['sequence_cost']


@pytest.mark.parametrize('values',[
    {'strong_seam_skip_cost': -1}, {'strong_seam_skip_cost': True},
    {'minimum_coverage':float('nan')}, {'maximum_web_fraction':float('inf')},
    {'minimum_relative_depth':1.1}, {'unexpected':1}])
def test_invalid_segmentation_parameters_are_rejected_before_detection(values):
    payload=Recipe.load('corrugated_side_v2').to_dict()
    payload['parameters']['segmentation'].update(values)
    with pytest.raises(ValueError):Recipe.from_dict(payload)


@pytest.mark.parametrize('weights', [[1.],[-1.,0.],[float('nan'),0.]])
def test_invalid_skip_costs_fail(weights):
    with pytest.raises(ValueError):
        select_observed_partition(np.array([0,30,60,90]),
                                  [{'coverage':1.},{'coverage':1.}],np.zeros(91),30.,weights)


def test_v2_recipe_api_exports_replayable_material_decisions(tmp_path):
    base=Recipe.load('corrugated_side_v2')
    recipe=replace(base,parameters=replace(base.parameters,
        preparation=replace(base.parameters.preparation,automatic_geometry=False)))
    image=np.zeros((380,225),np.uint8)
    for top in range(30,350,50):image[top:top+40]=220
    result=PaperDetector(recipe=recipe).detect(image,output_dir=tmp_path)
    assert result.pipeline_id=='corrugated_body_v2'
    assert result.count_unit=='board'
    assert len(result.instances)==result.count>0
    assert Recipe.from_dict(result.resolved_recipe).to_dict()==recipe.to_dict()
    assert (tmp_path/'resolved_recipe.yaml').is_file()
    assert len(json.loads((tmp_path/'instances.json').read_text(encoding='utf-8'))['instances'])==result.count
    audit=result.raw_result.debug_info['region_detection']['thickness_postprocess']
    assert audit['algorithm']=='evidence_guided_corrugated_body_sections_v2'
    assert all(e['y'] in audit['selected_seams'] for e in audit['boundary_selection']['seam_evidence'] if e['selected'])
    preset = PaperDetector(preset='corrugated')
    assert preset.recipe.pipeline == 'corrugated_body_v2'
    assert preset.recipe.parameters == base.parameters
