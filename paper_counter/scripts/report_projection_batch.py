"""Create a review page and honest, label-separated projection batch summaries."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import re
from urllib.parse import quote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    args = parser.parse_args()
    root = args.batch.resolve()
    rows = json.loads((root/'audit/results.json').read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for row in rows:
        groups[str(Path(row['image']).parent)].append(row)
    lines = ['# 波浪投影批量复核', '',
             '计数是所选纸板分组假设；请同时查看状态、芯层归属与条件计数范围。',
             '条件范围依赖已检测到的芯层和允许结构，不保证覆盖因遮挡/过曝漏检导致的真实总数。',
             '目录名中的张数只供人工核对，未参与检测，也不是已确认的逐图真值。', '',
             '| 子组 | 成功导出 | 待复核 | 证据不足 | 芯层数范围 | 纸板假设计数范围 |',
             '| --- | ---: | ---: | ---: | --- | --- |']
    for group, items in sorted(groups.items()):
        ok = [r for r in items if r['status'] == 'exported']
        cores = [r['visible_core_count'] for r in ok]
        counts = [r['count'] for r in ok]
        span = lambda values: f'{min(values)}～{max(values)}' if values else '—'
        lines.append(f"| {group} | {len(ok)}/{len(items)} | {sum(r['detector_status']=='review_required' for r in ok)} | "
                     f"{sum(r['detector_status']=='insufficient_evidence' for r in ok)} | {span(cores)} | {span(counts)} |")
    lines += ['', '| 图片 | 可见芯层 | 纸板假设 | 条件范围 | 检测状态 |', '| --- | ---: | ---: | --- | --- |']
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>波浪投影复核</title>',
             '<style>body{font:15px system-ui;max-width:1500px;margin:24px auto;padding:0 20px;background:#f5f5f5}'
             'article{background:white;padding:12px;margin:12px 0}img{display:block;max-width:100%;height:auto}'
             'summary{cursor:pointer;font-weight:600}p{line-height:1.6}.warn{color:#a45100}</style>',
             '<h1>波浪投影：纸板归组复核</h1><p>橙框为不确定归组，青色标记为可见芯层，红色标记为排除的端部残组。'
             '目录标签不是逐图真值；候选总数相同也不代表定位、芯层归属正确。条件计数范围不是物理总数保证。</p>']
    comparison = Counter()
    stage_names = {
        'strip_selection.png': '所选条带位置',
        'prepared_input.png': '裁剪旋正图',
        'projection_source.png': '照明校正与去噪',
        'wave_activity.png': '波浪活动图',
        'projection_profiles.png': '投影曲线',
        'strip_selection.json': '候选评分',
    }
    for row in sorted(rows, key=lambda r:r['image']):
        name = html.escape(row['image'])
        if row['status'] != 'exported':
            parts.append(f'<article><b>{name}</b><p>{html.escape(row.get("error", "error"))}</p></article>')
            continue
        range_label = '～'.join(map(str, row['count_range']))
        lines.append(f"| {row['image']} | {row['visible_core_count']} | {row['count']} | {range_label} | {row['detector_status']} |")
        labels = re.findall(r'(\d+)张', str(Path(row['image']).parent))
        if labels:
            comparison['label_present'] += 1
            comparison['count_equal_folder_label'] += row['count'] == int(labels[-1])
        image_link = quote(row['result_image'].replace('\\', '/'), safe='/')
        detail = 'audit/details/'+row['image']+'/'
        detail_link = quote(detail+'wave_projection.json', safe='/')
        caption = f"{name} ｜ 芯层 {row['visible_core_count']} ｜ 纸板假设 {row['count']} ｜ 条件范围 {range_label} ｜ {html.escape(row['detector_status'])}"
        links = []
        if 'strip_width_px' in row:
            left, right = row['strip_x_range']
            caption += f" ｜ 条带 {row['strip_width_px']} px，X [{left}, {right})"
            links = [f'<a href="{quote(detail+file, safe="/")}">{label}</a>'
                     for file, label in stage_names.items() if (root/detail/file).is_file()]
        links.append(f'<a href="{detail_link}">芯层归属及分组候选 JSON</a>')
        parts.append(f'<article><details><summary>{caption}</summary><p>{" · ".join(links)}</p>'
                     f'<img src="{image_link}" loading="lazy" alt="纸板分组与旋正后的纸堆对照"></details></article>')
    parts.append('</html>')
    (root/'PROJECTION_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (root/'REVIEW.html').write_text('\n'.join(parts), encoding='utf-8')
    summary = dict(total=len(rows), exported=sum(r['status']=='exported' for r in rows),
                   detector_status_counts=dict(Counter(r.get('detector_status', 'error') for r in rows)),
                   folder_label_comparison=dict(comparison),
                   folder_label_comparison_interpretation='exploratory agreement, NOT validated accuracy')
    (root/'audit/projection_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True))


if __name__ == '__main__':
    main()
