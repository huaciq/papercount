"""Chinese labels for detector notes shown in the desktop interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tasks import ImageResult


STATUS_HELP = {
    'ok': '本次检测已经完成。',
    'review_required': '已给出计数，需要对照原图确认检测位置和数量。',
    'insufficient_evidence': '图中可用于计数的线索偏少，需要人工确认数量。',
    'overexposed': '纸边大面积过曝，纸缝无法辨认。本帧没有有效计数，请降低曝光后重拍。',
    'error': '本次检测未能完成，原因见诊断详情。',
}

_WARNINGS = {
    'Overexposure has erased paper boundaries. Discard this count and recapture at lower exposure.':
        STATUS_HELP['overexposed'],
    'Check framing and lighting at the end of the stack. Outer sheets may be missing.':
        '纸垛末端接近画面边缘或亮度衰减，可能漏掉端纸。请检查视野和照明是否覆盖整垛。',
    'Boxes count explicit image structures; legacy edge-count ground truth is not automatically compatible.':
        '当前按图中识别出的结构框计数。核对张数时，请确认人工参考数采用相同的计数口径。',
    'Pair phase is ambiguous; structure boxes do not prove physical paper identity.':
        '相邻亮纹的配对仍有疑问，需要核对每个框对应的实际纸层。',
    'Physical unit cannot be uniquely identified from identical repeated bands; inspect or set region_structure explicitly.':
        '重复亮纹看起来相似，需要对照原图判断它们是否分别属于一张纸。',
    'RAW body evidence conflicts with template rejection; retained tracks require review.':
        '原图与纸纹模板给出的判断有分歧，需要核对保留的轨迹。',
    'No reliable period; no validated tracks. Count zero is not proof of no paper.':
        '图中未找到稳定的纸层间距，也未确认有效轨迹。当前为零条已确认的纸边。',
    'Paper-edge direction is uncertain. Select an input direction to verify this result.':
        '纸边方向不清楚，可以手动选择方向再检测一次。',
    'No validated alternating wave layer is visible; count is not a verified physical total.':
        '图中未确认清楚的波浪芯层，需要人工核对实际纸板数量。',
    'Board grouping is ambiguous or incomplete; inspect core assignments and conditional count range.':
        '部分波浪芯层的归组不明确，需要检查它们分别属于哪张纸板。',
    'Wave activity bands change with smoothing scale; layer identity requires review.':
        '调整平滑程度后，检测到的波浪区域有变化，需要核对芯层位置。',
    'Large clipped bright areas can conceal wave layers or board interfaces.':
        '图中有大面积过曝，可能遮住波浪芯层或纸板分界。',
    'A weak local band was confirmed between the same two adjacent cores in neighboring strips.':
        '有一处较弱的芯层纹理，已在相邻取样条带的对应位置找到。',
    'Some raw troughs intersect activity envelopes; shared box cuts are constrained and require review.':
        '部分暗缝与波浪区域重合，需要结合原图核对框的分界。',
    'No repeating film lines found.': '图中未找到间距规律的薄膜亮线。',
    'No stack of film lines found.': '图中未找到能连续追踪的薄膜叠层。',
}

_FILM_WARNINGS = {
    'Cuts disagree': '多条采样带的计数不一致，请对照检测图核对。',
    'Pooled evidence gives': '合并各采样带证据后的计数有差异，请核对有争议的薄膜。',
    'Film spacing is irregular': '薄膜间距变化较大，请核对图中是否拍到了散尾或翘边。',
    'No clean dark film band': '贯穿整叠的暗带不够清晰，请核对亮线被遮挡的位置。',
}

_NUMBERED_WARNINGS = {
    'candidate lobe observations were not selected; this is not a missing-sheet count.':
        '有 {count} 处候选亮纹未计入。这是候选亮纹的数量，实际漏计张数需要人工核对。',
    'regions use thickness-led subdivision; their physical sheet identity is inferred, not independently observed.':
        '有 {count} 个区域依据厚度推定了分界，需要对照原图确认实际纸层。',
    'counted tracks have unresolved paper-body identity.':
        '已计入的轨迹中有 {count} 条需要确认是否各自对应一张纸。',
    'RAW signal gaps remain unresolved; count requires review.':
        '原图有 {count} 处纸层间隔尚未确认，需要核对计数。',
    'wide corrugated bodies lack another observed seam; touching sheets may remain merged.':
        '有 {count} 处较宽区域缺少清晰接缝，相邻纸板可能被画在同一个框中。',
    'activity bands failed raw wave/support checks.':
        '有 {count} 个候选区域的波浪或原图证据偏弱，未计入芯层。',
}

_DETECTION_ERRORS = {
    'Cannot decode image': '无法读取这张图片，请确认文件能正常打开。',
    'Image has transparency': '图片含透明区域，需要先合成到不透明背景上。',
    'Supported image depths': '请使用八位或十六位图片。',
    'image must be nonempty uint8/uint16 gray or color data': '请使用非空的八位或十六位灰度图或彩色图。',
    'Image must be a nonempty gray/BGR/BGRA array': '请使用非空的灰度图或彩色图。',
    'Expected gray, BGR or BGRA input': '请使用灰度图或标准彩色图片。',
    'Region detection needs at least 8 rows and 16 columns': '检测区域太小，至少需要八行、十六列像素。',
    'Projection image exceeds preparation.max_pixels': '图片分辨率超过波浪检测的处理范围。',
    'Image too small for film counting': '薄膜检测要求图片宽和高均至少为 64 像素。',
    'Unknown recipe': '当前算法配置无法加载。',
}


def warning_text(message: str) -> str:
    if message in _WARNINGS:
        return _WARNINGS[message]
    for prefix, translation in _FILM_WARNINGS.items():
        if message.startswith(prefix):
            return translation
    count, _, text = message.partition(' ')
    if count.isdecimal() and text in _NUMBERED_WARNINGS:
        return _NUMBERED_WARNINGS[text].format(count=count)
    return '检测还有需要人工核对的地方。批量导出的诊断中保留了原始说明。'


def error_text(message: str, fallback: str) -> str:
    for prefix, translation in _DETECTION_ERRORS.items():
        if message.startswith(prefix):
            return translation
    if message == '请选择单瓦或双瓦':
        return message
    text = message.lower()
    if any(pattern in text for pattern in ('[errno 2]', '[winerror 2]', '[winerror 3]', 'no such file or directory')):
        return '找不到所需的文件或文件夹。'
    if any(pattern in text for pattern in ('[errno 13]', '[winerror 5]', 'permission denied', 'access is denied')):
        return '该文件或文件夹无法访问，请检查权限或文件是否被占用。'
    if any(pattern in text for pattern in ('[errno 28]', '[winerror 112]', 'no space left', 'disk full')):
        return '存储空间不足。'
    return fallback


def diagnostic_text(record: ImageResult) -> str:
    details = [record.settings.label]
    if record.direction_label:
        details.append(record.direction_label)
    if record.confidence is not None:
        details.append(f'检测参考分 {record.confidence * 100:.1f} / 100（反映图像对本次计数的支持程度）')
    if record.status in ('review_required', 'insufficient_evidence'):
        details.append(STATUS_HELP[record.status])
    if record.error:
        details.append(error_text(record.error, '检测中断，批量导出的汇总中保留了原始错误。'))
    if record.output_error:
        reason = error_text(record.output_error, '批量导出的汇总中保留了原始错误。')
        details.append(f'检测结果图保存失败。{reason}')
    details.extend(dict.fromkeys(warning_text(message) for message in record.warnings))
    return '\n'.join(details)
