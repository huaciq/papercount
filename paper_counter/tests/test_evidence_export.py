"""Checks for the standalone two-image inspection export."""
import json

import numpy as np
import pytest
from PIL import Image, ImageFont

from scripts import export_region_evidence as report


def sample():
    strip = np.full((24, 90), 190, dtype=np.uint8)
    strip[11:13, :40] = 30
    strip[11:13, 40:] = 230
    boxes = [
        dict(number=n + 1, detection_xyxy=[0, 4 + 8*n, 90, 12 + 8*n],
             thickness_inferred=True, band_ids=[0], score=6.,
             evidence=dict(contact_score=.9, seam_support=.4, station_coverage=1.))
        for n in range(2)
    ]
    return report.Frame(Image.fromarray(strip), (90, 24), boxes,
                        dict(algorithm="local_contact_evidence", before_count=1), "review_required", "测试")


def test_contact_counts_each_band_once_and_keeps_spatial_order():
    frame = sample()
    assert "总和 0.900" in report.vote_note(frame)
    pair, = report.groups(frame)
    assert np.allclose(report.seam_check(frame, pair), [160]*4 + [-40]*5)
    frame.boxes[1]["band_ids"] = [1]
    assert len(report.groups(frame)) == 2
    assert report.vote_note(frame) == ""


def test_dense_labels_do_not_cross():
    y = report.place_rows([0, 3, 4, 95, 98, 99], 120, 20)
    assert y.tolist() == [10, 30, 50, 70, 90, 110]


def test_archived_mirror_is_restored_and_export_is_non_destructive(tmp_path, monkeypatch):
    frame = sample()
    archive = tmp_path / "input"
    archive.mkdir()
    data = {"result": dict(count=2, boxes=frame.boxes, frame_id=84),
            "debug_info": dict(region_detection=dict(thickness_postprocess=frame.audit)),
            "render_metadata": dict(detection_image_width=90, detection_image_height=24,
                                    comparison_panel=dict(offset_x=90, offset_y=2, width=90,
                                                          height=24, horizontal_mirror=True))}
    for key, obj in data.items():
        (archive / f"{key}.json").write_text(json.dumps(obj), encoding="utf-8")
    overlay = Image.new("L", (180, 26))
    overlay.paste(frame.strip.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (90, 2))
    overlay.save(archive / "result_overlay.png")
    restored = report.read_frame(archive)
    assert np.array_equal(np.asarray(restored.strip.convert("L")), np.asarray(frame.strip))
    # CI can run without CJK fonts. Font coverage is checked on the field machine.
    from matplotlib.font_manager import findfont
    face = findfont("DejaVu Sans")
    monkeypatch.setattr(report, "font", lambda size, bold=False: ImageFont.truetype(face, size))
    out = tmp_path / "双图"
    report.export(restored, out, "测试", truth=1)
    assert {p.name for p in out.iterdir()} == {"result_overlay.png", "result_evidence.png"}
    assert restored.boxes == frame.boxes
    for p in out.iterdir():
        with Image.open(p) as im:
            im.verify()
    with pytest.raises(FileExistsError):
        report.export(restored, archive, "测试")
    assert len(list(archive.iterdir())) == 4
