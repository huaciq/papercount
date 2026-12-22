"""Offline single-image paper counting CLI."""

import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np

from paper_counter.preprocessing import read_image
from paper_counter.visualization import save_debug
from paper_counter.compact_output import save_compact
from paper_counter.ground_truth import load_ground_truth, evaluate_result
from paper_counter.recipe import Recipe,load_config_or_recipe
from paper_counter.engine import DetectionEngine


def main(argv=None) -> int:
    """Load one image, run the counter and save all diagnostics."""
    parser = argparse.ArgumentParser(description="Paper counting: tracks or regions, selected by --config")
    parser.add_argument("--image", type=Path, required=True)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument("--config", type=Path, default=Path(__file__).parent / "configs" / "default.yaml")
    selection.add_argument("--recipe",help="Versioned recipe name or YAML path")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "current")
    parser.add_argument("--full-debug", action="store_true", help="Export all stage diagnostics; default exports only final overlay and compact JSON")
    parser.add_argument("--rotate-ccw", action="store_true", help="Rotate input counter-clockwise 90 degrees before detection")
    parser.add_argument("--dual-polarity", action="store_true", help="Also audit independent positive tracks; keep negative final count")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional ground_truth.json for count/edge metrics")
    args = parser.parse_args(argv)
    try:
        # CLI 使用完整 YAML 参数；CounterConfig() 的基础默认值并不等于当前生产方案。
        recipe=Recipe.load(args.recipe) if args.recipe else load_config_or_recipe(args.config)
        config = recipe.to_counter_config()
        image = read_image(args.image)
        original_shape = list(image.shape)
        if args.rotate_ccw:
            # 后续算法统一假设纸层沿 y 排列；返回坐标属于旋转后的检测图。
            image = np.rot90(image, 1).copy()
        positive_result = None
        if args.dual_polarity:
            if config.algorithm != "tracks":
                raise ValueError("Dual polarity audit requires the tracks algorithm")
            from paper_counter.dual_polarity import process_dual
            result, positive_result, _ = process_dual(image, config)
        else:
            result = DetectionEngine(recipe).process(image,image_id=str(args.image.resolve()))
        result.debug_info["input_image"] = str(args.image.resolve())
        result.debug_info["input_image_sha256"] = hashlib.sha256(args.image.read_bytes()).hexdigest()
        result.debug_info["input_original_shape"] = original_shape
        result.debug_info["rotation_ccw_degrees"] = 90 if args.rotate_ccw else 0
        result.debug_info["coordinate_system"] = "detection image after requested rotation and optional geometry preprocessing; x2/y2 exclusive"
        if args.rotate_ccw and not result.debug_info.get('geometry_preprocessing'):
            result.debug_info["coordinate_mapping_to_original"] = {
                "original_x": "original_width - 1 - detection_y", "original_y": "detection_x"}
        if result.debug_info.get('geometry_preprocessing'):
            result.debug_info['coordinate_mapping_to_original'] = {
                'steps': ['apply geometry_preprocessing.detection_to_input affine',
                          'undo requested 90 degree rotation if enabled'],
                'rotation_ccw_degrees':90 if args.rotate_ccw else 0}
        if args.ground_truth:
            result.debug_info["ground_truth"] = evaluate_result(
                result, load_ground_truth(args.ground_truth), args.image.name)
        exporter = save_debug if args.full_debug or recipe.runtime.export=='full_debug' else save_compact
        exporter(result, args.output, config)
        if positive_result is not None:
            from dataclasses import replace
            positive_result.debug_info.update(input_image=str(args.image.resolve()),
                input_original_shape=original_shape,
                rotation_ccw_degrees=90 if args.rotate_ccw else 0)
            exporter(positive_result, args.output / "positive",
                       replace(config, gradient_polarity="positive",
                               final_track_verifier_enabled=False,
                               raw_final_observation_guard_enabled=False,
                               positive_aux_weight=0.0, recovery_require_negative_evidence=False))
    except (ValueError, OSError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    debug = result.debug_info
    items = {"Image": str(args.image.resolve()), "ROI": debug["roi"],
             "Gradient polarity": result.gradient_polarity,
             "Positive score": debug["polarity_scores"]["positive"]["score"],
             "Negative score": debug["polarity_scores"]["negative"]["score"],
             "Estimated period": result.period, "Mean peak spacing": debug["mean_peak_spacing"],
             "Raw candidate count": debug["raw_candidate_count"], "Rejected count": len(result.rejected_peaks),
             "Repaired count": len(result.repaired_peaks), "Final count": result.count,
             "Confidence": round(result.confidence, 4), "Status": debug["status"],
             "Output": str(args.output.resolve())}
    for name, value in items.items():
        print(f"{name}: {value}")
    if debug.get('count_breakdown'):
        parts=debug['count_breakdown']
        label = '薄膜' if debug['algorithm'] == 'nail_films' else '纸身证据'
        print(f"{label}已确认: {parts['confirmed']}；{label}待确认: {parts['uncertain']}；估计总数: {parts['estimated_total']}")
    if debug.get('compressed_layers',{}).get('counts'):
        weak=debug['compressed_layers']['counts']
        print(f"压实弱层纹：找到 {weak['found']} 条候选，送入终判 {weak['sent_to_terminal']} 条，最终保留 {weak['retained']} 条；局部重评已有轨迹 {weak['existing_rechecked']} 条")
    if debug.get("algorithm") == "multi_strip_tracks":
        for label, key in (("Active stack ROI", "active_stack_roi"), ("Initial global period", "initial_global_period"),
                           ("Median local period", "median_local_period"), ("Strong strip candidate count", "strong_strip_candidate_count"),
                           ("Weak strip candidate count", "weak_strip_candidate_count"), ("Raw track count", "raw_track_count")):
            print(f"{label}: {debug[key]}")
        print(f"Rejected track count: {len(result.rejected_tracks)}")
        print(f"Strong track count: {len(debug.get('strong_tracks', []))}")
        print(f"Marginal track count: {len(debug.get('marginal_tracks', []))}")
        print(f"Garbage track count: {len(debug.get('garbage_tracks', []))}")
        sequence = debug.get("vertical_sequence", {})
        print(f"Sequence selected: {len(sequence.get('selected_track_ids', []))}")
        print(f"Sequence rescued: {len(sequence.get('rescued_track_ids', []))}")
        print(f"Sequence suppressed: {len(sequence.get('suppressed_track_ids', []))}")
        print(f"Sequence Total Score: {sequence.get('total_sequence_score', 0):.6f}")
        print(f"Suspicious gaps after sequence optimization: {len(debug.get('remaining_suspicious_gaps', []))}")
        reused_ids = {track_id for a in debug.get("candidate_reuse_recovery_attempts", [])
                      for track_id in a.get("final_selected_track_ids", [])}
        marginal_ids = {t.track_id for t in result.paper_edge_tracks if t.candidate_class == "marginal"}
        print(f"Candidate-reuse recoveries: {len(reused_ids & marginal_ids)}")
        print(f"Weak-image recoveries: {sum(t.source == 'recovered' for t in result.paper_edge_tracks)}")
        print(f"Recovered track count: {sum(t.source == 'recovered' for t in result.paper_edge_tracks)}")
        print(f"Sequence rescued count: {len(debug.get('sequence_rescued_tracks', []))}")
        print(f"Sequence suppressed count: {len(debug.get('sequence_suppressed_tracks', []))}")
        print(f"Final track count: {len(result.paper_edge_tracks)}")
        print(f"Final Count: {result.count}")
        regularity = debug.get("regularity", {})
        ratios = regularity.get("region_ratios", {})
        print(f"Regular region ratio: {ratios.get('REGULAR', 0):.3f}")
        print(f"Mixed region ratio: {ratios.get('MIXED', 0):.3f}")
        print(f"Irregular region ratio: {ratios.get('IRREGULAR', 0):.3f}")
        mask_thresholds = debug.get("raw_stack_mask", {}).get("thresholds", {})
        refinement = debug.get("mask_refinement", {})
        print(f"Initial stack ROI: {mask_thresholds.get('initial_top')}..{mask_thresholds.get('initial_bottom')}")
        print(f"Refined stack ROI: {refinement.get('refined_top')}..{refinement.get('refined_bottom')}")
        print(f"Regular missing hypotheses: {len(debug.get('regular_missing_hypotheses', []))}")
        print(f"Period-assisted recoveries: {len(debug.get('regular_period_assisted_recoveries', []))}")
        print(f"Geometry-only recoveries: {len(debug.get('geometry_only_recoveries', []))}")
        print(f"Short-gap competitions: {len(debug.get('secondary_texture_competitions', []))}")
        print(f"Strong texture suppressions: {sum(1 for t in debug.get('sequence_suppressed_tracks', []) if t.get('reason') == 'sequence_suppressed_short_gap')}")
        print(f"Unresolved regular gaps: {len(debug.get('unresolved_regular_gaps', []))}")
        if debug.get("ground_truth", {}).get("available"):
            print(f"Ground-truth metrics: {debug['ground_truth']}")
        for i, track in enumerate(result.paper_edge_tracks, 1):
            print(f"Track #{i} center_y: {track.center_y:.2f} support: {track.support_count}/{config.num_strips} "
                  f"({track.support_ratio:.3f}) continuity: {track.continuity_ratio:.3f} y_mad: {track.y_mad:.3f} "
                  f"gradient_score: {track.gradient_score:.3f} smoothness_score: {track.smoothness_score:.3f} "
                  f"total_score: {track.total_score:.3f} source: {track.source} decision: {track.sequence_decision}")
    for warning in debug["warnings"]:
        print(f"Warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
