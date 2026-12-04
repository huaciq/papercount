"""Image-level feasibility probes for a separate corrugated projection method.

This is an analysis tool, not a board counter. Folder names never enter signal
extraction, peak selection, or geometry estimation. Outputs are deliberately
called candidate peaks; they are not sheet-count predictions or ground truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import scipy
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from paper_counter.paper_geometry import (  # noqa: E402
    estimate_angle, estimate_quarter_turn, rotation_matrix, stack_bounds,
)
from paper_counter.preprocessing import read_image, to_gray  # noqa: E402

plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
SIGMAS = (1.0, 2.0, 4.0, 8.0)


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", image)[1].tofile(path)


def native_roi(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    quarter, axis = estimate_quarter_turn(gray)
    oriented = np.rot90(gray).copy() if quarter else gray
    bounds, located = stack_bounds(oriented, strict=True)
    if not located:
        raise ValueError("No sustained stack foreground; manual ROI needed for this probe")
    x1, y1, x2, y2 = bounds
    padding = 12
    x1, y1 = max(0, x1-padding), max(0, y1-padding)
    x2, y2 = min(oriented.shape[1], x2+padding), min(oriented.shape[0], y2+padding)
    roi = oriented[y1:y2, x1:x2]
    angle, detail = estimate_angle(roi, bounded_analysis=True)
    matrix, shape = rotation_matrix(roi.shape[1], roi.shape[0], angle)
    valid = np.ones(roi.shape, np.uint8)
    if abs(angle) >= .25:
        roi = cv2.warpAffine(roi, matrix[:2], shape, flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(valid, matrix[:2], shape, flags=cv2.INTER_NEAREST)
    else:
        angle = 0.0
    return roi, dict(quarter_turn_ccw=quarter, axis=axis, crop_oriented_xyxy=[x1,y1,x2,y2],
                    angle_degrees=angle, angle_estimation=detail,
                    roi_shape=list(roi.shape), valid=valid)


def scaled_signal(signal: np.ndarray) -> np.ndarray:
    low, high = float(signal.min()), float(signal.max())
    return (signal-low) / max(high-low, 1e-8)


def candidate_peaks(signal: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    smooth = gaussian_filter1d(scaled_signal(signal), sigma)
    peaks, _ = find_peaks(smooth, prominence=.06)
    return smooth, peaks


def wave_activity(roi: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Exploratory x variation: a straight horizontal liner has no x gradient.

    The balance weight also downweights almost vertical scratches. It is not a
    complete wave classifier: texture, bent liners and fracture edges survive.
    """
    source = cv2.GaussianBlur(roi.astype(np.float32)/255, (0,0), .8)
    gx = cv2.Scharr(source, cv2.CV_32F, 1, 0)/32
    gy = cv2.Scharr(source, cv2.CV_32F, 0, 1)/32
    energy = gx*gx + gy*gy
    balance = 2*np.abs(gx*gy)/np.maximum(energy, 1e-8)
    safe = cv2.erode(valid.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
    score = np.abs(gx)*balance*safe
    positive = score[score>0]
    if len(positive):
        score = np.minimum(score, np.percentile(positive,98))
    return score


def probe(path: Path, output: Path, sample_id: str) -> tuple[dict, np.ndarray]:
    gray = to_gray(read_image(path))
    if gray.dtype != np.uint8:
        raise ValueError("This feasibility probe expects an 8-bit image")
    roi, geometry = native_roi(gray)
    valid = geometry.pop("valid").astype(bool)
    threshold, _ = cv2.threshold(roi[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = ((roi > threshold) & valid).astype(np.uint8)
    line_length = max(15, round(roi.shape[1]*.15))
    straight = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1)))
    residual = binary & (1-straight)
    activity = wave_activity(roi, valid)
    support = np.maximum(valid.sum(axis=1), 1)
    signals = {
        "gray": (roi*valid).sum(axis=1)/support/255,
        "binary": binary.sum(axis=1)/support,
        "minus_straight": residual.sum(axis=1)/support,
        "wave_activity": activity.sum(axis=1)/support,
    }
    counts = {}
    positions = {}
    for name, signal in signals.items():
        counts[name], positions[name] = {}, {}
        for sigma in SIGMAS:
            _, peaks = candidate_peaks(signal, sigma)
            counts[name][str(sigma)] = len(peaks)
            positions[name][str(sigma)] = peaks.tolist()
    strip_counts = []
    for indices in np.array_split(np.arange(roi.shape[1]), 5):
        strip_signal = binary[:,indices].sum(axis=1)/np.maximum(valid[:,indices].sum(axis=1), 1)
        strip_counts.append(len(candidate_peaks(strip_signal, 2)[1]))
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    for ax, data, title in zip(axes[0], [roi,binary,residual,activity],
                               ["原生像素 ROI（仅旋正）", "Otsu 亮结构", "减去长水平结构（仅消融）", "斜向变化活动图（探索）"]):
        ax.imshow(data, cmap="gray", aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("沿波浪延伸方向 x / px")
        ax.set_ylabel("堆叠方向 y / px")
    for ax, (name, signal) in zip(axes[1], signals.items()):
        smooth, peaks = candidate_peaks(signal, 2)
        ax.plot(np.arange(len(signal)), smooth, lw=.9)
        ax.plot(peaks, smooth[peaks], ".", color="tab:red", markersize=3)
        ax.set_title(f"{name}: σ=2 的候选峰数 {len(peaks)}（非张数）")
        ax.set_xlabel("堆叠方向 y / px")
        ax.set_ylabel("各曲线独立归一化")
    fig.suptitle(f"{sample_id} | {path.parent.name}\n{path.name}")
    fig.savefig(output/f"{sample_id}_diagnostic.png", dpi=120)
    plt.close(fig)
    save_image(output/f"{sample_id}_roi.png", roi)
    save_image(output/f"{sample_id}_binary.png", binary*255)
    save_image(output/f"{sample_id}_minus_straight.png", residual*255)
    save_image(output/f"{sample_id}_wave_activity.png", np.rint(scaled_signal(activity)*255).astype(np.uint8))
    np.savez_compressed(output/f"{sample_id}_signals.npz", **signals)
    result = dict(id=sample_id, source=str(path), geometry=geometry, otsu_threshold=threshold,
                  line_kernel_width_px=line_length, saturated_ge250_fraction=float(np.mean(roi[valid]>=250)),
                  dark_le5_fraction=float(np.mean(roi[valid]<=5)), candidate_peak_counts=counts,
                  candidate_peak_positions=positions, binary_five_strip_counts_sigma2=strip_counts,
                  warning="These are candidate peaks, NOT board counts.")
    return result, roi


def synthetic_counterexample(output: Path) -> dict:
    mask = np.zeros((230, 768), np.uint8)
    x = np.arange(mask.shape[1])
    for center in (50, 115, 180):
        y = center + 16*np.sin(2*np.pi*x/128)
        points = np.c_[x, np.rint(y).astype(int)].astype(np.int32)
        cv2.polylines(mask, [points], False, 1, 1)
    smooth, peaks = candidate_peaks(mask.mean(axis=1), 1)
    components = cv2.connectedComponents(mask)[0]-1
    activity = wave_activity(mask*255,np.ones(mask.shape,bool)).mean(axis=1)
    activity_smooth, activity_peaks = candidate_peaks(activity,2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    axes[0].imshow(mask, cmap="gray", aspect="auto")
    axes[0].set_title(f"干净的 {components} 条波浪线：没有噪声和面纸")
    axes[0].set_xlabel("x / px")
    axes[0].set_ylabel("y / px")
    axes[1].plot(smooth, np.arange(len(smooth)))
    axes[1].plot(smooth[peaks], peaks, "r.")
    axes[1].invert_yaxis()
    axes[1].set_title(f"沿 x 累加：仍得到 {len(peaks)} 个局部峰")
    axes[1].set_xlabel("投影强度")
    axes[1].set_ylabel("y / px")
    axes[2].plot(activity_smooth, np.arange(len(smooth)))
    axes[2].plot(activity_smooth[activity_peaks], activity_peaks, "r.")
    axes[2].invert_yaxis()
    axes[2].set_title(f"斜向活动投影：{len(activity_peaks)} 个候选峰（探索）")
    axes[2].set_xlabel("斜向活动强度")
    axes[2].set_ylabel("y / px")
    fig.savefig(output/"synthetic_double_peak.png", dpi=130)
    plt.close(fig)
    return dict(wave_lines=components, projection_candidate_peaks=len(peaks),
                peak_rows=peaks.tolist(), amplitude_px=16, wavelength_px=128, sigma_px=1,
                wave_activity_candidate_peaks=len(activity_peaks),
                conclusion="A perfectly clean sine-wave line can create two projection peaks.")


def write_summary(summary: dict, output: Path) -> None:
    rows = []
    for sample in summary["samples"]:
        if "error" in sample:
            rows.append(dict(id=sample["id"],source=sample["source"],error=sample["error"]))
            continue
        row = dict(id=sample["id"],source=sample["source"],
                   saturation_ge250=sample["saturated_ge250_fraction"])
        for method, counts in sample["candidate_peak_counts"].items():
            row.update({f"{method}_sigma{sigma}":count for sigma,count in counts.items()})
        row["binary_strip_counts_sigma2"] = ",".join(map(str,sample["binary_five_strip_counts_sigma2"]))
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output/"candidate_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 投影可行性诊断", "", "所有数值都是候选峰数，不是纸板张数。目录名中的张数没有参与计算。", "",
             f"数据清单 {summary['total_images']} 张，诊断样本 {len(rows)} 张。", "",
             "| 样本 | 灰度 σ2 | 二值 σ2 | 减直线 σ2 | 斜向活动 σ1/2/4/8 | 二值五窗口 σ2 |", "| --- | ---: | ---: | ---: | --- | --- |"]
    for sample in summary["samples"]:
        if "error" in sample:
            lines.append(f"| {sample['id']} | 失败 | | | | {sample['error']} |")
            continue
        counts = sample["candidate_peak_counts"]
        activity = "/".join(str(counts["wave_activity"][str(sigma)]) for sigma in SIGMAS)
        strips = "/".join(map(str,sample["binary_five_strip_counts_sigma2"]))
        lines.append(f"| [{sample['id']}]({sample['id']}_diagnostic.png) | {counts['gray']['2.0']} | {counts['binary']['2.0']} | {counts['minus_straight']['2.0']} | {activity} | {strips} |")
    lines += ["", "合成反例：3 条干净波浪线产生 6 个灰度投影峰；探索性斜向活动产生 3 个候选峰。", "",
              "这些观测不构成准确率评价；局部峰检测和斜向活动图均未实现最终带合并、原图复核或纸板身份判定。", ""]
    (output/"PROBE_SUMMARY.md").write_text("\n".join(lines),encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT.parent/"数据"/"261116瓦楞纸")
    parser.add_argument("--output", type=Path, default=PROJECT/"output"/"corrugated_projection_analysis_20261117")
    parser.add_argument("--samples-per-group", type=int, default=3)
    parser.add_argument("--summary-only", action="store_true", help="Regenerate tables from an existing analysis.json")
    args = parser.parse_args()
    if args.summary_only:
        summary = json.loads((args.output/"analysis.json").read_text(encoding="utf-8"))
        write_summary(summary,args.output)
        return
    if args.samples_per_group < 1:
        parser.error("--samples-per-group must be positive")
    files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    if not files:
        parser.error(f"No images found in {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    manifest = []
    for path in files:
        group = str(path.parent.relative_to(args.input))
        groups[group].append(path)
        with Image.open(path) as im:
            manifest.append(dict(path=str(path.relative_to(args.input)),group=group,width=im.width,height=im.height,mode=im.mode))
    with (args.output/"manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    results, previews = [], []
    for group_index, (group, paths) in enumerate(sorted(groups.items()), 1):
        indices = np.unique(np.linspace(0, len(paths)-1, min(args.samples_per_group,len(paths))).astype(int))
        for sample_index, index in enumerate(indices, 1):
            sample_id = f"g{group_index:02d}_s{sample_index:02d}"
            try:
                result, roi = probe(paths[index], args.output, sample_id)
                results.append(result)
                previews.append((sample_id, group, paths[index].name, roi))
                print(f"{sample_id}: {paths[index].name} ROI={roi.shape} candidates={result['candidate_peak_counts']['binary']}", flush=True)
            except Exception as error:
                results.append(dict(id=sample_id,source=str(paths[index]),error=str(error)))
                print(f"{sample_id}: FAILED {error}", flush=True)
    if previews:
        fig, axes = plt.subplots(len(groups), args.samples_per_group,
                                 figsize=(5*args.samples_per_group, 4*len(groups)),
                                 squeeze=False, constrained_layout=True)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (sample_id, group, name, roi) in zip(axes.flat, previews):
            ax.imshow(roi,cmap="gray",aspect="auto")
            ax.set_title(f"{sample_id} | {group}\n{name}",fontsize=8)
        fig.savefig(args.output/"sample_overview.png",dpi=100)
        plt.close(fig)
    summary = dict(purpose="Algorithm feasibility only; no production counter and no accuracy claim.",
                   dataset=str(args.input.resolve()), total_images=len(files),
                   groups={key:len(value) for key,value in sorted(groups.items())},
                   representative_rule="Lexically sorted first/middle/last per directory; no count-based selection.",
                   sigmas_px=SIGMAS,peak_prominence_fraction=.06,
                   synthetic=synthetic_counterexample(args.output), samples=results)
    summary["environment"] = dict(python=platform.python_version(),executable=sys.executable,
                                  opencv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__,
                                  matplotlib=matplotlib.__version__)
    sources = [Path(__file__),PROJECT/"paper_counter"/"paper_geometry.py",PROJECT/"paper_counter"/"preprocessing.py"]
    audit = args.output/"audit_source"
    audit.mkdir(exist_ok=True)
    summary["source_sha256"] = {}
    for source in sources:
        summary["source_sha256"][str(source.relative_to(PROJECT))] = hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source,audit/source.name)
    (args.output/"analysis.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    write_summary(summary,args.output)
    print(f"Saved {len(results)} probes and dataset census to {args.output}",flush=True)


if __name__ == "__main__":
    main()
