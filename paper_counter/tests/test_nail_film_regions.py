import numpy as np
import pytest

from paper_counter import PaperDetector
from paper_counter.preprocessing import read_image


def film_capture():
    rows, columns = np.ogrid[:420, :1440]
    center = 220 + 44 * np.sin((columns - 500) / 185)
    film = (columns >= 504) & (columns < 1368)
    dark_bars = (columns - 504) % 36 < 18
    strong_band = abs(rows - center) < 63
    return np.where(film, np.where(dark_bars, np.where(strong_band, 22, 200), 250), 0).astype(np.uint8)


def test_film_recipe_crops_curved_band_and_exports_native_pixels(tmp_path):
    source = film_capture()
    detector = PaperDetector(recipe='nail_film_regions_v1')
    result = detector.detect(source, output_dir=tmp_path)
    band = result.raw_result.debug_info['geometry_preprocessing']['film_band']
    x1, y1, x2, y2 = band['crop_xyxy']

    assert 460 < x1 <= 510 and 1350 <= x2 < 1400
    assert 40 < y1 <= 220 - 44 - 63
    assert 220 + 44 + 63 <= y2 < 390
    assert band['stripe_polarity'] == 'dark'
    assert band['background_mask_applied']
    assert band['native_stripe_spacing_px'] == pytest.approx(36, abs=1)
    np.testing.assert_array_equal(read_image(tmp_path / 'film_crop.png'), source[y1:y2, x1:x2])
    assert 22 <= result.count <= 25
    assert all(x1 - 1e-6 <= x <= x2 + 1e-6 and y1 - 1e-6 <= y <= y2 + 1e-6
               for box in result.boxes for x, y in box['input_polygon'])

    rotated = detector.detect(source, rotate_ccw=True)
    np.testing.assert_allclose(
        [box['input_polygon'] for box in rotated.boxes],
        [box['input_polygon'] for box in result.boxes],
    )


def test_film_recipe_reports_when_repeated_band_is_absent():
    with pytest.raises(ValueError, match='visible, repeated stripe spacing'):
        PaperDetector(recipe='nail_film_regions_v1').detect(np.full((240, 600), 255, np.uint8))
