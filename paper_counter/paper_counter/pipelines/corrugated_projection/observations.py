"""Two-channel evidence: wave activity and untouched liner/contact intensity."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_dilation
from scipy.signal import find_peaks
from .strip_structure import horizontal_wave_extent, inclined_liner_profile


def intervals(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1).tolist(), np.flatnonzero(changes == -1).tolist()))


def activity_intervals(signal, liner, sigma, high, low):
    smooth = gaussian_filter1d(signal.astype(float), sigma)
    active = smooth >= low
    # Close a one-row dropout only without a strong measured straight separator.
    closed = binary_closing(active, structure=np.ones(3))
    active |= closed & (liner < .65)
    return [(a, b) for a, b in intervals(active) if np.max(smooth[a:b], initial=0) >= high], smooth


def split_at_liners(bands, smooth, liner, sigma, minimum_support=.55, valley_ratio=.7, prominence=.14):
    """A shared liner may separate cores even above the hysteresis floor.

    Peak separation alone cannot split a wave: the intervening valley must
    have independent long-liner support from the original intensity mask.
    """
    divided, evidence = [], []
    for a, b in bands:
        peaks, _ = find_peaks(smooth[a:b], prominence=prominence, distance=max(1, int(2*sigma)))
        peaks = peaks+a
        cuts = []
        for p, q in zip(peaks, peaks[1:]):
            guard = max(1, int(sigma))
            candidates = np.arange(p+guard, q-guard+1)
            candidates = candidates[liner[candidates] >= minimum_support]
            if not len(candidates):
                continue
            y = int(candidates[np.argmin(smooth[candidates]/np.maximum(liner[candidates], .1))])
            ratio = float(smooth[y]/max(min(smooth[p], smooth[q]), 1e-8))
            if ratio <= valley_ratio:
                cuts.append(y)
                evidence.append(dict(y=y, liner_support=float(liner[y]), valley_ratio=ratio,
                                     neighboring_peak_rows=[int(p),int(q)]))
        divided.extend(zip([a]+cuts, cuts+[b]))
    return divided, evidence


def split_wide_bands(bands, smooth, inclined, tilts, dimmed, dimmed_tilts, parameters):
    """Revisit merged activity at a measured, possibly inclined, liner."""
    heights = [b-a for a, b in bands if b-a >= 2*parameters.minimum_band_height]
    if not heights:
        return bands, []
    reference = float(np.median(heights))
    minimum_child = int(np.ceil(max(2*parameters.minimum_band_height, .33*reference)))
    dim_ridges = np.zeros(len(smooth), bool)
    if dimmed is not None:
        peaks, _ = find_peaks(dimmed, prominence=.16)
        dim_ridges[peaks[dimmed[peaks] >= .82]] = True
        dim_ridges = binary_dilation(dim_ridges, iterations=2)
    output, audit = [], []
    for a, b in bands:
        if b-a < 1.25*reference:
            output.append((a,b))
            continue
        peaks, _ = find_peaks(smooth[a:b], prominence=.11,
                              distance=max(minimum_child, round(.26*(b-a))))
        cuts = [a]
        for p, q in zip(peaks+a, peaks[1:]+a):
            rows = np.arange(max(p+3, cuts[-1]+minimum_child), min(q-2,b-minimum_child+1))
            if not rows.size:
                continue
            support = inclined[rows].copy()
            shaded = np.zeros(len(rows), bool)
            if dimmed is not None and b-a >= 1.55*reference:
                shaded = dim_ridges[rows] & (dimmed[rows] >= .8) & (support < .67)
                support[shaded] = dimmed[rows[shaded]]
            valley_ratio = smooth[rows]/max(min(smooth[p],smooth[q]),1e-8)
            usable = np.flatnonzero((support >= .67) & (valley_ratio <= .9))
            if not usable.size:
                continue
            best = usable[np.argmin(valley_ratio[usable]/support[usable])]
            cut = int(rows[best])
            cuts.append(cut)
            audit.append(dict(y=cut, liner_support=float(support[best]), valley_ratio=float(valley_ratio[best]),
                              neighboring_peak_rows=[int(p),int(q)], parent=[a,b],
                              slope=float(dimmed_tilts[cut] if shaded[best] else tilts[cut]),
                              source='shaded_liner' if shaded[best] else 'bright_liner'))
        output.extend(zip(cuts,cuts[1:]+[b]))
    return output, audit


def merge_wave_lobes(bands, activity, slope_sign, liner, signal, windows):
    """Merge lobes only with matching measured slope phase and no solid liner."""
    merged, audit = [], []
    signed = activity*slope_sign
    for band in bands:
        if not merged:
            merged.append(band)
            continue
        a, b = merged[-1]
        c, d = band
        gap = c-b
        bridge = float(np.mean(signal[b:c])) if gap > 0 else 1.
        separator = float(np.max(liner[max(0,b-1):min(len(liner),c+1)], initial=0))
        agreeing = 0
        correlations = []
        complementary_correlations = []
        for x1, x2 in windows:
            u = gaussian_filter1d(signed[a:b, x1:x2].sum(axis=0).astype(float), 1.5)
            v = gaussian_filter1d(signed[c:d, x1:x2].sum(axis=0).astype(float), 1.5)
            u -= np.mean(u)
            v -= np.mean(v)
            corr = float(u@v/max(np.linalg.norm(u)*np.linalg.norm(v), 1e-8))
            correlations.append(corr)
            mass_u = gaussian_filter1d(activity[a:b,x1:x2].sum(axis=0).astype(float),1.5)
            mass_v = gaussian_filter1d(activity[c:d,x1:x2].sum(axis=0).astype(float),1.5)
            mass_u -= np.mean(mass_u)
            mass_v -= np.mean(mass_v)
            complementary = float(mass_u@mass_v/max(np.linalg.norm(mass_u)*np.linalg.norm(mass_v),1e-8))
            complementary_correlations.append(complementary)
            spectrum_u = np.abs(np.fft.rfft(mass_u))
            spectrum_v = np.abs(np.fft.rfft(mass_v))
            shared_pitch = (len(spectrum_u)>2 and len(spectrum_v)>2 and
                            abs(int(np.argmax(spectrum_u[2:]))-int(np.argmax(spectrum_v[2:])))<=1)
            # Upper/lower lobes of one wave occupy complementary x phases.
            agreeing += corr >= .75 or (complementary <= -.55 and shared_pitch)
        if (gap <= max(2., min(b-a, d-c)*.5) and separator < .35 and bridge > .04
                and agreeing >= int(np.ceil(len(windows)*.6))):
            merged[-1] = (a, d)
            audit.append(dict(left=[a,b], right=[c,d], slope_correlations=correlations,
                              complementary_mass_correlations=complementary_correlations,
                              separator_occupancy=separator, bridge_activity=bridge))
        else:
            merged.append(band)
    return merged, audit


def projection_support_mask(valid, rows):
    inside = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0).astype(bool)
    return inside & rows[:, None]


def projection_source(raw, preparation):
    """Intensity supplied to the wave gradients, in [0, 1]."""
    illumination = cv2.GaussianBlur(raw, (0, 0), preparation.illumination_sigma)
    normalized = np.clip(raw*128/np.maximum(illumination, 24.), 0, 255)
    return cv2.GaussianBlur(normalized, (0, 0), preparation.denoise_sigma)/255


def wave_gradients(source):
    gx = cv2.Scharr(source, cv2.CV_32F, 1, 0)/32
    gy = cv2.Scharr(source, cv2.CV_32F, 0, 1)/32
    return gx, gy


def coherent_wave_activity(gx, gy, sigma):
    """Measure an oblique tangent shared by neighboring pixels."""
    xx = cv2.GaussianBlur(gx*gx, (0, 0), sigma)
    yy = cv2.GaussianBlur(gy*gy, (0, 0), sigma)
    xy = cv2.GaussianBlur(gx*gy, (0, 0), sigma)
    strength = np.sqrt(np.maximum(xx, 0.)) * (2*np.abs(xy)/np.maximum(xx+yy, 1e-8))
    return strength, xy


def observe(native, valid, preparation, parameters, geometry):
    raw = native.astype(np.float32) * (255./65535 if native.dtype == np.uint16 else 1.)
    values = raw[valid]
    h, w = raw.shape
    if not len(values) or np.percentile(values, 99)-np.percentile(values, 1) < 8:
        return [], dict(reason='insufficient_image_contrast', rejected_bands=[], scale_counts=[]), dict(
            roi=native, raw=raw, activity=np.zeros_like(raw), valid=valid,
            profile=np.zeros(h), window_profiles=np.zeros((parameters.windows, h)),
            liner_profile=np.zeros(h), straight_liner_profile=np.zeros(h), foreground_rows=np.zeros(h, bool))
    threshold, _ = cv2.threshold(np.clip(values, 0, 255).astype(np.uint8), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (raw > max(12., threshold)) & valid
    occupancy = bright.sum(axis=1)/np.maximum(valid.sum(axis=1), 1)
    opening_width = max(15, round(w*.1))
    expanded = cv2.dilate(bright.astype(np.uint8), np.ones((5,1),np.uint8))
    straight = cv2.morphologyEx(expanded, cv2.MORPH_OPEN, np.ones((1,opening_width),np.uint8))
    straight_profile = (straight*valid).sum(axis=1)/np.maximum(valid.sum(axis=1), 1)
    rows = occupancy > .09
    rows = binary_closing(rows, structure=np.ones(5)) | rows
    rows = binary_dilation(rows, iterations=2)
    safe = projection_support_mask(valid, rows)
    source = projection_source(raw, preparation)
    gx, gy = wave_gradients(source)
    if parameters.wave_coherence_sigma:
        activity, cross = coherent_wave_activity(gx, gy, parameters.wave_coherence_sigma)
    else:
        cross = gx*gy
        balance = 2*np.abs(cross)/np.maximum(gx*gx+gy*gy, 1e-8)
        activity = np.abs(gx)*balance
    slope_sign = np.sign(cross)
    activity *= safe
    positive = activity[activity > 0]
    cap = float(np.percentile(positive, 98)) if len(positive) else 1.
    activity = np.minimum(activity, cap)
    column_energy = activity.sum(axis=0)
    reference = float(np.median(column_energy[column_energy > 0])) if np.any(column_energy > 0) else 1.
    column_weights = np.minimum(1., 3*reference/np.maximum(column_energy, 1e-8))
    activity *= column_weights[None, :]
    width = min(w, max(8, round(w*parameters.window_fraction)))
    windows = [(int(a), int(a)+width) for a in np.linspace(0, max(0, w-width), parameters.windows)]
    profiles = []
    for a, b in windows:
        profile = activity[:, a:b].sum(axis=1)/np.maximum(valid[:, a:b].sum(axis=1), 1)
        baseline = float(np.percentile(profile[rows], 10)) if np.any(rows) else 0.
        profile = np.maximum(0., profile-baseline)
        scale = float(np.percentile(profile[rows], 95)) if np.any(rows) else 0.
        profiles.append(profile/max(scale, 1e-8))
    profiles = np.array(profiles)
    fused = np.median(profiles, axis=0)
    # Bright continuous liners separate activity bands; this map is also kept
    # intact for the later board-identity stage.
    fused *= np.maximum(.02, 1-occupancy**2)
    scale = float(np.percentile(fused[rows], 95)) if np.any(rows) else 0.
    fused /= max(scale, 1e-8)
    band_intervals, smooth = activity_intervals(fused, occupancy, parameters.smoothing_sigma,
                                               parameters.high_threshold, parameters.low_threshold)
    band_intervals, split_evidence = split_at_liners(
        band_intervals, smooth, straight_profile, parameters.smoothing_sigma,
        parameters.minimum_liner_support, parameters.valley_split_ratio, parameters.high_threshold*.5)
    inclined, traced_splits = straight_profile, []
    if parameters.verify_strip_structure:
        inclined, tilts = inclined_liner_profile(bright, valid)
        dimmed, dimmed_tilts = inclined_liner_profile((raw > max(12., .72*threshold)) & valid, valid)
        band_intervals, traced_splits = split_wide_bands(band_intervals, smooth, inclined, tilts,
                                                        dimmed, dimmed_tilts, parameters)
    separator_support = np.maximum(occupancy,np.maximum(straight_profile,inclined))
    for cut in traced_splits:
        separator_support[cut['y']] = max(separator_support[cut['y']], cut['liner_support'])
    band_intervals, merged_lobes = merge_wave_lobes(band_intervals, activity, slope_sign,
                                                   separator_support, smooth, windows)
    candidates, rejected = [], []
    measure_activity = parameters.wave_coherence_sigma or parameters.minimum_mean_wave_activity
    for a, b in band_intervals:
        reasons = []
        width_y = b-a
        if width_y < parameters.minimum_band_height:
            reasons.append('too_short')
        block = activity[a:b]
        mass = block.sum(axis=0)
        if not len(mass) or float(mass.max(initial=0)) <= 0:
            continue
        activity_mean = float(block.sum()/max(1, np.count_nonzero(valid[a:b]))) if measure_activity else 0.
        signed = (block*slope_sign[a:b]).sum(axis=0)
        slope = gaussian_filter1d(signed.astype(float), 1.5)
        slope_gate = float(np.percentile(np.abs(slope), 70))*.2
        signs = np.sign(slope[np.abs(slope) > max(slope_gate, 1e-8)])
        alternations = int(np.count_nonzero(np.diff(signs)))
        centered_slope = slope-np.mean(slope)
        power = np.abs(np.fft.rfft(centered_slope))**2
        # Record recurrence strength without assuming a calibrated flute pitch.
        eligible = power[2:max(3, len(power)//3)]
        repetition = float(np.max(np.convolve(eligible, np.ones(min(3,len(eligible))), mode='same'), initial=0)/
                           max(np.sum(power[1:]), 1e-8)) if len(eligible) else 0.
        coverage = float(np.mean(mass > max(float(np.percentile(mass, 90))*.12, 1e-8)))
        raw_contrast = float(np.median(np.percentile(raw[a:b], 99, axis=1)-np.percentile(raw[a:b], 1, axis=1)))
        supports = [bool(np.max(gaussian_filter1d(p, parameters.smoothing_sigma)[a:b], initial=0)
                         >= parameters.high_threshold) for p in profiles]
        support = float(np.mean(supports))
        if alternations < parameters.minimum_alternations:
            reasons.append('no_repeated_alternating_slopes')
        if raw_contrast < parameters.minimum_raw_contrast:
            reasons.append('no_raw_wave_contrast')
        if repetition < parameters.minimum_repetition_score:
            reasons.append('no_coherent_repeated_wave')
        if parameters.minimum_mean_wave_activity and activity_mean < parameters.minimum_mean_wave_activity:
            reasons.append('weak_oblique_wave_activity')
        if support < parameters.minimum_window_support or coverage < .15:
            reasons.append('insufficient_horizontal_support')
        extent = horizontal_wave_extent(mass, signed) if parameters.verify_strip_structure else {}
        if extent and extent['effective_columns'] < .46 and extent['sustained_slope_fraction'] < .52:
            reasons.append('localized_wave_response')
        center = float(np.average(np.arange(a, b), weights=np.maximum(smooth[a:b], 1e-8)))
        partial = bool((a <= 4 and geometry['source_top_touched']) or
                       (b >= h-4 and geometry['source_bottom_touched']))
        row = dict(top=int(a), bottom=int(b), center=center, height=int(width_y),
                   window_support=support, supported_windows=supports, horizontal_coverage=coverage,
                   alternations=alternations, raw_contrast=raw_contrast, partial=partial,
                   repetition_score=repetition,
                   score=float(min(1., support*coverage*min(1., alternations/4))),
                   coordinate_system='prepared_detection', reasons=reasons, **extent)
        if measure_activity:
            row['mean_wave_activity'] = activity_mean
        (rejected if reasons else candidates).append(row)
    for i, row in enumerate(candidates):
        row['id'] = f'core:{i+1}'
    scale_counts = []
    for sigma in (parameters.smoothing_sigma*.7, parameters.smoothing_sigma, parameters.smoothing_sigma*1.4):
        bands_at_scale, response = activity_intervals(fused, occupancy, sigma, parameters.high_threshold,
                                                     parameters.low_threshold)
        split_bands, _ = split_at_liners(bands_at_scale,response,straight_profile,sigma,
                                         parameters.minimum_liner_support,parameters.valley_split_ratio,
                                         parameters.high_threshold*.5)
        scale_counts.append(len(split_bands))
    stable = max(scale_counts, default=0)-min(scale_counts, default=0) <= max(1, len(candidates)*.12)
    quality = dict(otsu_threshold=float(threshold), saturation_ge250_fraction=float(np.mean(values >= 250)),
                   window_bounds=windows, rejected_bands=rejected, scale_counts=scale_counts,
                   merged_wave_lobes=merged_lobes,
                   liner_supported_splits=split_evidence, liner_opening_width_px=opening_width,
                   scale_stable=bool(stable), foreground_intervals=intervals(rows),
                   period_creates_layers=False, core_count=len(candidates))
    arrays = dict(roi=native, raw=raw, activity=activity, valid=valid, profile=smooth,
                  window_profiles=profiles, liner_profile=occupancy, straight_liner_profile=straight_profile,
                  foreground_rows=rows)
    if parameters.verify_strip_structure:
        quality['inclined_liner_splits'] = traced_splits
        arrays['inclined_liner_profile'] = inclined
        arrays['shaded_liner_profile'] = dimmed
    return candidates, quality, arrays
