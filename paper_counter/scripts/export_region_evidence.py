"""Two-image inspection export for generic paper regions. Never rewrites a capture.

An input is an original image, or an archived result directory with a clean
comparison panel. A supplied manual count affects captions only.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))

INK, MUTED, NAVY, TEAL = "#142f44", "#4e6477", "#112e42", "#006e67"
RUST, ORANGE, GREEN, CYAN = "#a03b05", "#ff9c24", "#35ec9d", "#39ceff"
PAPER = "#f0f5f8"


@dataclass
class Frame:
    strip: Image.Image
    size: tuple[int, int]  # detection width, height, before any display scaling
    boxes: list[dict]
    audit: dict
    status: str
    origin: str
    spacing: float | None = None
    sampling: dict | None = None

    @property
    def contact(self):
        return self.audit.get("algorithm") in {"local_contact_evidence", "native_contact_sections"}


def read_frame(source: Path) -> Frame:
    if source.is_file():
        from paper_counter import PaperDetector
        result = PaperDetector(recipe="regions_generic_v1").detect(source, orientation="auto")
        return from_prediction(result)

    def read(name):
        return json.loads((source / name).read_text(encoding="utf-8-sig"))

    data = read("result.json")
    meta = read("render_metadata.json")
    debug = read("debug_info.json")
    panel = meta.get("comparison_panel")
    if not panel:
        raise ValueError("历史结果缺少无标记对照条带，请提供原图。")
    x, y = panel["offset_x"], panel["offset_y"]
    w, h = panel["width"], panel["height"]
    with Image.open(source / "result_overlay.png") as overlay:
        if x < 0 or y < 0 or x + w > overlay.width or y + h > overlay.height:
            raise ValueError("对照条带坐标超出了结果图。")
        strip = overlay.crop((x, y, x + w, y + h)).convert("RGB")
    if panel.get("horizontal_mirror"):
        strip = strip.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    size = meta["detection_image_width"], meta["detection_image_height"]
    origin = f"现场记录  ·  帧 {data.get('frame_id', '—')}"
    return make_frame(strip, size, data["boxes"], data["count"], debug, origin)


def from_prediction(result, origin="原图复测"):
    from paper_counter.visualization import display_uint8

    roi = display_uint8(result.raw_result.artifacts["roi"])
    strip = Image.fromarray(roi[:, :, 2::-1] if roi.ndim == 3 else roi).convert("RGB")
    return make_frame(strip, strip.size, result.boxes, result.count, result.raw_result.debug_info, origin)


def make_frame(strip, size, boxes, count, debug, origin):
    if count != len(boxes) or "region_detection" not in debug:
        raise ValueError("需要逐框计数的通用区域检测结果。")
    audit = debug["region_detection"].get("thickness_postprocess") or {}
    geometry = debug.get("geometry_preprocessing") or {}
    sampling = geometry.get("spacing_estimation") or {}
    return Frame(strip, size, boxes, audit, debug.get("status", "unknown"), origin,
                 sampling.get("measured_spacing_px"), sampling)


def joint(box):
    return box.get("evidence", {}).get("joint_resegmentation", {})


def height(box):
    return box["detection_xyxy"][3] - box["detection_xyxy"][1]


def is_estimate(box):
    return bool(box.get("thickness_inferred"))


def groups(frame):
    """Only link adjacent estimates when their recorded origins agree."""
    result = []
    for b in frame.boxes:
        if not is_estimate(b):
            continue
        if result:
            a = result[-1][-1]
            common = (set(a["band_ids"]) & set(b["band_ids"]) if frame.contact else
                      set(joint(a).get("source_unit_ids", ())) & set(joint(b).get("source_unit_ids", ())))
            if (common and b["number"] == a["number"] + 1
                    and abs(a["detection_xyxy"][3] - b["detection_xyxy"][1]) < .01
                    and not (joint(a).get("local_merge") or joint(b).get("local_merge"))):
                result[-1].append(b)
                continue
        result.append([b])
    return result


def repeat_review(frame):
    review = (frame.audit.get("scale_model") or {}).get("repeat_review", {})
    if not review.get("confirmed"):
        return {}
    if review["kind"] == "paired_ridges" and abs(frame.audit["normal_height"]/review["pitch"]-1.) > .15:
        return {}
    return review


def vote_note(frame):
    """Reconstruct the logged contact decision, counting each source only once."""
    if (frame.sampling or {}).get("near_sampling_limit"):
        info = frame.sampling
        return (f"采样接近极限，需复核。初估间距 {info['initial_spacing_px']:.1f} 像素，"
                f"频谱法测得 {info['spectral_spacing_px']:.2f} 像素，得到 {info['supporting_profiles']} 个横向位置支持。")
    review = repeat_review(frame)
    if review.get("kind") == "paired_ridges":
        s = np.median(review["short_correlations"])
        f = np.median(review["full_correlations"])
        return (f"亮、暗、亮合成一张    /    短周期相似度 {s:.2f}    ·    完整周期相似度 {f:.2f}"
                f"    ·    {review['supporting_strips']} 个分区支持    ·    采用间距 {frame.audit['normal_height']:.1f} 像素")
    if review.get("kind") == "separator_spacing":
        text = ("重复出现断续分界，按较短间距重算" if review["decision"] == "repeated_interrupted_separators"
                else "内部缺少重复分界，保留完整纸面")
        n = len(review["probe_rows"])
        return (f"{text}    /    在 {n} 对相邻清晰分界之间检查短缝，"
                f"其中 {round(n*review['intermediate_fraction'])} 处得到至少两个分区支持"
                f"    ·    采用间距 {frame.audit['normal_height']:.1f} 像素")
    if review.get("kind") == "block_edges":
        return (f"分段复核    /    多区灰度中值低于 {review['foreground_threshold']:.1f} 的连续空隙不计入纸面"
                f"    ·    采用间距 {frame.audit['normal_height']:.1f} 像素")
    if not frame.contact or not frame.boxes:
        return ""
    policy = frame.audit.get("profile_policy")
    if policy:
        method = {"native_width": "亮带宽度与局部暗缝", "local_score": "逐条判定，粘连分门槛 0.50",
                  "dim_aggregate": "弱光下综合多处得分"}[policy]
        return (f"单帧复核    /    {method}    ·    短缝印证 {frame.audit['fragment_confirmations']} 处"
                f"    ·    短缝补拆 {frame.audit['fragment_splits']} 处    ·    间距推估 {frame.audit['spacing_estimates']} 处"
                f"    ·    撤销孤立暗斑引起的拆分 {frame.audit['isolated_marks']} 处")
    scores = {}
    for box in frame.boxes:
        ids = box.get("band_ids", [])
        score = box["evidence"].get("contact_score")
        if len(ids) != 1 or score is None:
            return ""
        scores[ids[0]] = score
    if len(scores) != frame.audit.get("before_count"):
        return ""
    total = sum(scores.values())
    eligible = [s for s in scores.values() if s >= .25]
    extra = min(len(eligible), round(total))
    if len(scores) + extra != len(frame.boxes):
        return ""
    return (f"按记录回算  ·  达到 0.25 的有 {len(eligible)} 处，合计 {sum(eligible):.3f}，"
            f"其余合计 {total-sum(eligible):.3f}。总和 {total:.3f} 取整后受候选数限制，拆 {extra} 处。")


def value(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def band_label(b):
    return "、".join(str(k + 1) for k in b.get("band_ids", ())) or "无"


def review_data(box):
    evidence = box.get("evidence", {})
    return evidence.get("contact_review") or evidence.get("narrow_seam") or {}


def contact_costs(detail):
    comp = detail.get("comparison")
    if not comp:
        return ""
    return f"    ·    单张代价 {comp['single_cost']:.2f}，双张代价 {comp['pair_cost']:.2f}，越小越符合"


def reason(frame, group):
    a = group[0]
    ids = "、".join(str(b["number"]) for b in group)
    prefix = f"框 {ids}    "
    detail = review_data(a)
    decision = detail.get("decision")
    if decision == "clipped_spacing_estimate":
        g = detail["geometry"]
        return (prefix + "间距推估，未见可靠暗缝" + contact_costs(detail),
                f"相邻两带中心相距 {g['span_ratio']:.2f} 个标准间距    ·    亮度积分为附近的 {g['area_ratio']:.2f} 倍",
                f"{g['stations']} 个采样位置中 {g['agreeing']} 个支持多出一层。厚纸也可能产生相似形态，需要人工核实。")
    if decision in {"confirmed_fragments", "aligned_fragments"}:
        runs = detail["fragments"]
        best = [r for r in runs if r.get("selected")]
        intervals = "，".join(f"x {r['x0']}～{r['x1']-1}，灰度差 {r['depth']:.0f}" for r in best)
        title = "分段暗缝印证原分界" if decision == "confirmed_fragments" else "依据分段暗缝补拆"
        return (prefix + title + contact_costs(detail),
                "用于判断的两段    " + intervals,
                "两处暗缝各有上下亮面，校正弯曲后高度相近。中间未显影的部分按同一条分界连接。")
    if frame.contact:
        e = a["evidence"]
        how = f"一条亮带分成 {len(group)} 框" if len(group) > 1 else "估算框"
        support = e.get("seam_support")
        score = (f"粘连分 {value(e['contact_score'], 3)}" if "contact_score" in e
                 else f"宽度为邻近亮带的 {value(detail.get('width_ratio'))} 倍")
        return (prefix + f"{how}    ·    来源亮带 {band_label(a)}",
                f"{score}     增强前暗缝支持 {value(support, 3)}",
                "增强前未检出暗缝，需核实分界。" if support == 0 else
                "暗缝支持来自整条亮带，分界位置仍需核对。")
    j = joint(a)
    if j.get("local_merge"):
        return (prefix + "试拆后合回一框",
                f"保留 {len(a.get('band_ids', []))} 条亮带，最终框高 {height(a):.1f}，局部参考 {value(j.get('normal_height'), 1)}。",
                "内部切口已撤销，橙色保留推断记录。")
    if len(group) > 2:
        cuts = "、".join(value(joint(t).get("bottom_gray_support")) for t in group[:-1])
        return (prefix + "相邻推断框",
                f"合计高 {sum(map(height, group)):.1f}，各框匹配亮带数 " + "、".join(str(len(t["band_ids"])) for t in group),
                f"从上往下，各内界支持为 {cuts}。")
    if len(group) == 2 and j:
        b = group[1]
        span = b["detection_xyxy"][3] - a["detection_xyxy"][1]
        ref = np.mean([j["normal_height"], joint(b)["normal_height"]])
        missing = [str(t["number"]) for t in group if not t.get("band_ids")]
        note = f"框 {'、'.join(missing)} 未匹配到独立亮带。" if missing else "两框均匹配到亮带。"
        return (prefix + "同一初检区域内分成两框",
                f"合计高 {span:.1f} ÷ 局部参考 {ref:.1f} ≈ {span/ref:.2f} 倍    ·    内界支持 {value(j.get('bottom_gray_support'))}",
                note + " 若这一刀撤销，总数减 1。")
    return (prefix + "厚度推断，待复核",
            f"框高 {height(a):.1f}    局部参考 {value(j.get('normal_height'), 1)}    亮带 {band_label(a)}",
            "仅凭厚度无法确认实际张数。")


def vertices(box):
    if box.get("detection_outline"):
        return np.asarray(box["detection_outline"], dtype=float)
    l, t, r, b = box["detection_xyxy"]
    return np.array([[l, t], [r, t], [r, b], [l, b]], dtype=float)


def seam_check(frame, group):
    """Nine spatial checks on the displayed (unmarked) strip, independent of stored scores."""
    a, b = group
    shade = np.asarray(frame.strip.convert("L"))
    w, h = frame.size
    sx, sy = shade.shape[1] / w, shade.shape[0] / h
    u = np.arange(shade.shape[1])
    def edges(box):
        p, q = np.split(vertices(box), 2)
        return np.stack([np.interp((u+.5) / sx, v[:, 0], v[:, 1]) for v in (p, q[::-1])])
    l, r = edges(a), edges(b)
    centers = np.stack([l.mean(axis=0), (l[1]+r[0])/2, r.mean(axis=0)]) * sy - .5
    centers = np.clip(centers, 0., shade.shape[0]-1)
    iy = np.floor(centers).astype(int)
    uy = np.minimum(iy+1, shade.shape[0]-1)
    values = shade[iy, u] * (1 - (centers-iy)) + shade[uy, u] * (centers-iy)
    segments = np.stack([np.median(zone, axis=1) for zone in np.array_split(values, 9, axis=1)])
    return np.minimum(segments[:, 0], segments[:, 2])-segments[:, 1]


def place_rows(anchors, length, step):
    """Preserve vertical order and make room for numeric captions at thin layers."""
    seq = np.arange(len(anchors)) * step
    residual = np.asarray(anchors) - seq
    down = np.maximum.accumulate(residual)
    up = np.minimum.accumulate(residual[::-1])[::-1]
    return np.rint(seq + np.clip((up + down) / 2, step / 2, length - seq.size * step + step / 2)).astype(int)


@lru_cache(maxsize=24)
def font(size, bold=False):
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf",
                 "NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("需要安装微软雅黑、黑体或思源黑体。")


def label(draw, x, y, text, size=22, color=INK, bold=False, anchor="lm", limit=None):
    s = str(text)
    f = font(size, bold)
    if limit and f.getlength(s) > limit:
        f = font(max(11, int(size * limit / f.getlength(s))), bold)
    draw.text((x, y), s, font=f, fill=color, anchor=anchor)


def color(box):
    return ORANGE if is_estimate(box) else (GREEN if box["number"] % 2 else CYAN)


def panels(frame, width):
    w, h = frame.size
    scale = width / w
    gray = frame.strip.resize((width, round(h * scale)), Image.Resampling.BILINEAR)
    marked = gray.copy()
    draw = ImageDraw.Draw(marked)
    edges = []
    for b in frame.boxes:
        points = vertices(b) * scale - .5
        points[:, 0] = points[:, 0].clip(1, width-2)
        points[:, 1] = points[:, 1].clip(0, gray.height-1)
        edges.append(np.rint(points).astype(int))
    for i in sorted(range(len(edges)), key=lambda k: is_estimate(frame.boxes[k])):
        path = list(map(tuple, edges[i]))
        draw.line(path + [path[0]], color(frame.boxes[i]), width=3 if is_estimate(frame.boxes[i]) else 2)
    return gray, marked, edges


def heading(draw, frame, name, truth, width, evidence):
    total = len(frame.boxes)
    before = frame.audit.get("before_count")
    mode = "逐框证据" if evidence else "计数结果"
    draw.rectangle((0, 0, width, 143), fill=NAVY)
    label(draw, 34, 38, f"{name}    /    {mode}", 34, "white", True, limit=width-460)
    label(draw, width-34, 38, frame.origin, 23, "#c0dce9", anchor="rm")
    label(draw, 34, 100, f"检测 {total} 张", 35, "white", True)
    x = 278
    if truth is not None:
        gap = total - truth
        text = ("总数相符" if gap == 0 else f"{'多' if gap > 0 else '少'}计 {abs(gap)} 张")
        reference = "设定" if frame.origin.startswith("合成") else "人工"
        label(draw, x, 101, f"{reference} {truth} 张    {text}", 28, "#ffbf76" if gap else "#80edce", True)
        x += 360
    details = []
    if before is not None:
        details.append(f"初检 {before} 区")
    details.append(f"橙框 {sum(map(is_estimate, frame.boxes))} 个")
    if frame.status == "review_required":
        details.append("程序提示复核")
    elif frame.status == "insufficient_evidence":
        details.append("证据不足")
    label(draw, width-34, 101, "    ·    ".join(details), 24, "#dceef8", anchor="rm", limit=width-x-34)
    label(draw, 34, 175, "绿、青交替区分相邻框。橙框有推断过程，需核实实物分界。", 22, MUTED)
    if frame.spacing:
        label(draw, width-34, 175, f"原图初估条纹间距  {frame.spacing:.1f} 像素", 22, TEAL, True, "rm")


def result_image(frame, name, truth, panels):
    gray, marked, edges = panels
    w = gray.width
    length = max(gray.height, 23*len(edges))
    width, y0 = 2*w+144, 243
    canvas = Image.new("RGB", (width, length + y0 + 30), PAPER)
    draw = ImageDraw.Draw(canvas)
    heading(draw, frame, name, truth, width, False)
    left = 98
    right = left+w+20
    label(draw, left, 218, "检测轮廓", 22, TEAL, True)
    label(draw, right, 218, "同一条带  ·  无标记", 22, TEAL, True)
    canvas.paste(marked, (left, y0))
    canvas.paste(gray, (right, y0))
    anchors = [p[p[:, 0] == p[:, 0].min(), 1].mean() for p in edges]
    for b, anchor, y in zip(frame.boxes, anchors, place_rows(anchors, length, 23)):
        c = RUST if is_estimate(b) else TEAL
        label(draw, 55, y0+y, b["number"], 18, c, True, "rm")
        draw.line((61, y0+y, left, y0+anchor), c, 2)
    return canvas


def focus(draw, image, frame, group, panels, top):
    gray, marked, edges = panels
    indices = [b["number"]-1 for b in group]
    center = gray.width // 2
    y1 = min(edges[i][:, 1].min() for i in indices)
    y2 = max(edges[i][:, 1].max() for i in indices)
    mid = (y1 + y2) // 2
    half = max(28, (y2-y1)//2 + 16)
    review = review_data(group[0])
    traced = review.get("decision") in {"confirmed_fragments", "aligned_fragments"}
    half_w = center if review else min(center, int(half*3.15))
    bounds = (center-half_w, mid-half, center+half_w, mid+half)
    draw.rounded_rectangle((26, top, image.width-26, top+192), 12, fill="#fff4e5", outline="#efd1ae")
    for x, panel in ((40, gray), (475, marked)):
        image.paste(panel.crop(bounds).resize((420, 132), Image.Resampling.BILINEAR), (x, top+30))
    for n, text in enumerate(reason(frame, group)):
        label(draw, 922, top+29+41*n, text, 24 if n == 0 else 22, RUST if n == 0 else INK,
              n == 0, limit=image.width-963)
    if traced:
        label(draw, 922, top+156, "暗缝位置", 21, INK, True)
        x0, x1 = 1046, image.width-108
        draw.rounded_rectangle((x0, top+149, x1, top+164), 6, fill="#dbdfe1")
        for run in review["fragments"]:
            l, r = [x0+round(run[key]*(x1-x0)/frame.size[0]) for key in ("x0","x1")]
            draw.rectangle((l, top+146, r, top+167), fill=TEAL)
            draw.rectangle((40 + run['x0']*420/frame.size[0], top+165,
                            40 + run['x1']*420/frame.size[0], top+171), fill=TEAL)
        label(draw, x1+12, top+156, f"x {frame.size[0]-1}", 16, MUTED)
    elif len(group) == 2 and frame.strip.width >= 9:
        diffs = seam_check(frame, group)
        label(draw, 922, top+156, "九段暗差", 21, INK, True)
        for k, diff in enumerate(diffs):
            x = 1032 + k*78
            draw.rounded_rectangle((x, top+136, x+72, top+177), 4, fill="#d0eee6" if diff > 0 else "#ffffff")
            label(draw, x+36, top+156, f"{diff:+.1f}", 18, TEAL if diff > 0 else MUTED, True, "mm")
        label(draw, 1748, top+156, f"{sum(diffs > 0)} 段更暗", 20, TEAL, True)


def row(frame, b, status):
    e = b.get("evidence", {})
    head = [b["number"], status, band_label(b), value(height(b), 1)]
    if repeat_review(frame).get("kind") == "paired_ridges":
        pair = e.get("repeat_unit", {})
        if pair:
            first, second = pair["centers"]
            if not is_estimate(b):
                head[1] = "双亮边" if pair["supporting_strips"] >= 2 else "弱双边"
            data = [value(second-first, 1), value(pair["valley_gray"], 1),
                    value(pair["relative_depth"]), f"{pair['supporting_strips']} 区"]
        else:
            if not is_estimate(b):
                head[1] = "未配齐"
            data = ["—"] * 4
    elif frame.contact:
        widths = e.get("foreground_widths")
        costs = review_data(b).get("comparison", {})
        data = [value(widths[1] if widths else None), value(e.get("prominence"), 1),
                value(e.get("seam_support"), 3), value(e.get("contact_score"), 3),
                value(e.get("station_coverage")), value(costs.get("single_cost")), value(costs.get("pair_cost"))]
    else:
        j = joint(b)
        data = [value(j.get("normal_height"), 1), value(j.get("top_gray_support")),
                value(j.get("bottom_gray_support")), value(j.get("paper_coverage"))]
    return head + data + [value(b.get("score"), 3)]


def evidence_image(frame, name, truth, panels):
    gray, marked, edges = panels
    w = gray.width
    estimates = groups(frame)
    note = vote_note(frame)
    top = 212
    # Individual details for all estimates are always present in the table.
    featured = estimates[:16]
    nine = any(len(g) == 2 and review_data(g[0]).get("decision") not in
               {"confirmed_fragments","aligned_fragments"} for g in featured) and frame.strip.width >= 9
    if featured:
        top += 45 + 205*len(featured)
    if nine:
        top += 42
    if note:
        top += 41
    y0 = top + 154
    table = w + 170
    width = table + (1280 if frame.contact else 1070)
    step = 34
    length = max(marked.height, step*len(edges))
    img = Image.new("RGB", (width, y0+length+43), "white")
    draw = ImageDraw.Draw(img)
    heading(draw, frame, name, truth, width, True)
    if featured:
        legend = "橙框局部    /    左为无标记条带，右为相同位置的检测轮廓。"
        if any(review_data(g[0]).get('coherent_pair') for g in featured):
            legend += "绿色短线标出暗缝的水平位置。"
        if len(featured) < len(estimates):
            legend += f"    ·    放大前 {len(featured)} 处，其余见下表"
        label(draw, 34, 228, legend, 23, RUST, True)
    for k, group in enumerate(featured):
        focus(draw, img, frame, group, panels, 257+205*k)
    if nine:
        label(draw, 34, 257+205*len(featured)+17,
              "附加复核，不参与原计数。横向分九段，各段取上下框中心较暗的灰度减去分界灰度。正值表示分界更暗，不能单独证明有两张。",
              21, MUTED, limit=width-68)
    if note:
        label(draw, 34, top-22, note, 22, RUST, True, limit=width-68)
    columns = ["框号", "判读", "亮带号", "框高"]
    if repeat_review(frame).get("kind") == "paired_ridges":
        columns += ["亮边距", "谷底灰度", "相对谷深", "支持区", "框分"]
        lines = ["框高和两条亮边的中心距离以对齐图像素计。谷底灰度取亮边之间的最低灰度，相对谷深为较弱亮边到谷底的灰度差除以该区灰度跨度。",
                 "数值取左、中、右三区的中位数。支持区表示有几区看见这组亮暗亮。未配齐表示框内没有完整对应的初检亮边组合，建议复核。"]
    elif frame.contact:
        columns += ["等效宽", "峰突出度", "暗缝支持", "粘连分", "覆盖", "单张代价", "双张代价", "框分"]
        first = ("框高、等效宽以像素计。此模式根据亮带的宽度和内部暗缝判断粘连，不单独计算粘连分。"
                 if frame.audit.get("profile_policy") == "native_width" else
                 "框高、亮带等效宽以像素计。暗缝支持来自增强前的灰度，粘连分还考虑增强后的细节和宽度等特征。")
        lines = [first,
                 "代价越小越符合宽度和分界证据，用于补拆复核。首轮已拆开的框单独保留原始判断。上下两框共用同一条亮带的数值，覆盖为有响应的采样位置占比。"]
    else:
        columns += ["局部参考", "上界支持", "下界支持", "覆盖", "框分"]
        lines = ["框高取最终框，局部参考为附近典型高度，单位均为对齐图像素。上下界支持取重分段时的灰度信号，范围 0 到 1。",
                 "覆盖为分段内纸面信号的占比。亮带号按检测顺序从 1 编起，“无”表示该框没有匹配亮带。框分是算法内部评分。"]
    for i, text in enumerate(lines):
        label(draw, 34, top+24+38*i, text, 21, MUTED, limit=width-68)
    draw.rectangle((26, y0-64, width-26, y0-10), fill=PAPER)
    label(draw, 39, y0-37, "条带与轮廓    /    每条线对应一个框", 22, TEAL, True)
    xs = np.linspace(table+44, width-92, len(columns)).astype(int)
    for x, text in zip(xs, columns):
        label(draw, x, y0-37, text, 21, INK, True, "mm")
    img.paste(marked, (26, y0))
    anchors = [p[p[:, 0] == p[:, 0].max(), 1].mean() for p in edges]
    labels = {b["number"]: ("拆分上框" if n == 0 else "拆分下框")
              for group in estimates if len(group) == 2 for n, b in enumerate(group)}
    for b, anchor, y in zip(frame.boxes, anchors, place_rows(anchors, length, step)):
        est = is_estimate(b)
        status = "已合回" if joint(b).get("local_merge") else labels.get(b["number"], "估算" if est else "常规")
        status = {"clipped_spacing_estimate": "间距推估", "confirmed_fragments": "短缝印证",
                  "aligned_fragments": "短缝补拆", "isolated_mark": "保留单框"}.get(review_data(b).get("decision"), status)
        y = y0 + int(y)
        c = RUST if est else TEAL
        coord = round(y0+anchor)
        fill = "#ffecd3" if est else ("#f0f5f8" if b["number"] % 2 else "#fbfdfe")
        draw.rectangle((table-7, y-16, width-26, y+16), fill=fill)
        line = ORANGE if est else ("#209583" if b["number"] % 2 else "#338baf")
        draw.line([(w+24, coord), (w+40, coord), (table-23, y), (table-8, y)], fill=line, width=3 if est else 2)
        draw.ellipse((w+22, coord-4, w+30, coord+4), fill=line)
        for k, (x, val) in enumerate(zip(xs, row(frame, b, status))):
            label(draw, x, y, val, 20, c if est or k < 2 else INK, est or k == 0, "mm", int(xs[1]-xs[0]-8))
    label(draw, 34, y0+length+20, "各项分值均不代表正确概率。“—”表示当时未记录该项。", 19, MUTED)
    return img


def export(frame: Frame, out: Path, name: str, truth=None):
    if [b["number"] for b in frame.boxes] != list(range(1, len(frame.boxes)+1)):
        raise ValueError("框号不连续，无法核实逐框连线。")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"请使用空输出目录，原有记录已保留：{out}")
    out.mkdir(exist_ok=True, parents=True)
    width = 675 if len(frame.boxes) < 95 else 945
    pair = panels(frame, width)
    for render, file in ((result_image, "result_overlay.png"), (evidence_image, "result_evidence.png")):
        render(frame, name, truth, pair).save(out / file, compress_level=3)


def main():
    parser = argparse.ArgumentParser(description="通用框检测，仅导出结果图和逐框证据图。")
    parser.add_argument("source", type=Path, help="一张原图，或一帧现场结果的目录")
    parser.add_argument("--output", "-o", type=Path, required=True, help="新的空目录")
    parser.add_argument("--name", help="图上的样本名")
    parser.add_argument("--truth", type=int, help="人工清点张数，仅用于显示差异")
    args = parser.parse_args()
    frame = read_frame(args.source)
    export(frame, args.output, args.name or args.source.stem, args.truth)
    print(f"检测 {len(frame.boxes)} 框，已导出两张图至 {args.output.resolve()}")


if __name__ == "__main__":
    main()
