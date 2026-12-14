# -*- coding: utf-8 -*-
"""Film counting for side views of stacked nail-tip carrier films (美甲薄膜计数).

One physical fact is used, for every product and exposure: where no nail and no
glare is in the way, a carrier film is a THIN BRIGHT LINE ON A DARK GAP.

1. line response   row bands; a line must be present in the medians of both halves
                   of a band (dust, fibres vanish) and narrower than 0.6 pitch
                   (nails, glare vanish) - white top-hat.
2. clean regions   share of dark columns around each place -> quality map. This is
                   the automatic, curved crop of the dark film band.
3. cuts            dynamic programming finds several curved cuts through the
                   cleanest regions over the whole stack.
4. lines           per-band peaks linked into vertical tracks; a cut collects the
                   tracks it crosses.
5. evidence        a line is a film if it exists at the heights where its
                   neighbours exist (co-existence) and is as thin as they are.
6. sequence        the most plausible set of films: evidence + spacing regularity
                   learned from the same image, with heavy tails so that truly close
                   or wide gaps survive. Nothing is ever inserted without a line.
7. decision        agreeing cuts are trusted; otherwise their evidence is pooled per
                   film. Disagreement or irregular spacing -> review_required.

All constants are ratios of the measured pitch or relative measures.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter1d, grey_opening, maximum_filter1d, uniform_filter1d

from .models import PaperCountResult, PeakCandidate
from .preprocessing import to_gray

P = dict(
    band_ratio=0.6,       # band height / pitch
    se_ratio=0.6,         # widest structure still called a line / pitch
    rel=0.10, floor=5.0,  # candidate peak: share of local line strength, grey levels
    smooth=0.04, slope=0.6,               # cut smoothness, rows per column
    min_track_bands=5, skip=5, sep=0.30,  # track length, tolerated interruption, closest lines / pitch
    K=25,                 # bands above/below a cut used as evidence
    tail=0.06, alpha=3.0, # spacing tail weight, evidence weight
    beta=4.0, vote_ratio=0.6, fuse_ratio=0.15, absent=0.5,  # cut weighting / pooling
    wide=1.8, wide_floor=0.35,            # line width vs the other lines of the cut
)


def band_profiles(work, bh):
    """Row bands (50% overlap). Two half-band medians: dust/fibres vanish, lines stay."""
    h, w = work.shape; half = max(3, bh // 2); n = h // half
    med = np.median(work[:n * half].reshape(n, half, w), axis=1).astype(np.float32)
    return med, half


def tophat(prof, se):
    """Bright structures narrower than ``se`` columns."""
    return prof - grey_opening(prof, size=(1, max(3, int(se))))


def acf_pitch(rows, lo, hi):
    """Pooled autocorrelation of line responses; (pitch, strength)."""
    n = rows.shape[1]
    lags = np.arange(int(lo), int(min(hi, n // 2)))
    if lags.size < 3:
        return None, 0.0
    r = rows - uniform_filter1d(rows, int(2 * hi), axis=1)
    e = np.sqrt((r ** 2).sum(1)) + 1e-6
    L = sfft.next_fast_len(2 * n, real=True)       # any length >= 2n-1 gives the same linear ACF
    sp = np.abs(sfft.rfft(r / e[:, None], L, axis=1)) ** 2
    ac = sfft.irfft(sp, L, axis=1)[:, :n]
    ac = ac / np.maximum(1 - np.arange(n) / n, 0.2)
    ac = ac / (ac[:, :1] + 1e-9)
    each = ac[:, lags].max(1)                          # how comb-like each band is
    pick = each >= np.percentile(each, 70)
    a = gaussian_filter1d(ac[pick].mean(0), 2.0)
    loc = [l for l in lags[1:-1] if a[l] >= a[l - 1] and a[l] > a[l + 1] and a[l] > 0]
    if not loc: return None, 0.0
    top = max(a[l] for l in loc)
    l = next(l for l in loc if a[l] >= 0.6 * top)
    return float(l), float(a[l])


def response(work, pitch):
    half_rows = int(max(8, round(P['band_ratio'] * pitch)))
    med, half = band_profiles(work, half_rows)
    se = P['se_ratio'] * pitch
    th = np.maximum(tophat(med, se), 0)
    d = max(1, int(round(0.06 * pitch)))               # film tilt between half bands
    fat = maximum_filter1d(th, 2 * d + 1, axis=1)
    # present in both halves -> vertically coherent line
    R = np.minimum(th[:-1], fat[1:]) * 0.5 + np.minimum(th[1:], fat[:-1]) * 0.5
    R = gaussian_filter1d(R, max(1.0, 0.04 * pitch), axis=1)
    m = np.minimum(med[:-1], med[1:]) * 0.5 + np.maximum(med[:-1], med[1:]) * 0.5
    return R, m, half


def quality(R, m, pitch):
    """Cleanliness of the film region around every (band, column)."""
    w = int(1.5 * pitch) * 2 + 1
    A = maximum_filter1d(R, w, axis=1); A = gaussian_filter1d(A, 0.5 * pitch, axis=1)
    level = maximum_filter1d(m, w, axis=1)
    base = -maximum_filter1d(-m, w, axis=1)
    bright = (m - base) > 0.35 * np.maximum(level - base, 1.0)
    duty = uniform_filter1d(bright.astype(np.float32), w, axis=1)
    clean = np.clip((0.75 - duty) / 0.40, 0, 1)        # ~0.25 in a gap, >0.6 behind nails
    strong = np.clip(A / np.maximum(0.5 * (level - base), 1.0), 0, 1)   # lines explain the contrast
    visible = np.clip((A - P['floor']) / 25.0, 0, 1)
    return clean * strong * visible, A, duty


def peaks_of(R, A, pitch):
    out = []; md = max(2, int(P['sep'] * pitch))
    for b in range(R.shape[0]):
        r = R[b]; thr = np.maximum(P['floor'], P['rel'] * A[b])
        loc = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:]) & (r[1:-1] > thr[1:-1])) + 1
        loc = loc[np.argsort(-r[loc])]; kept = []
        for x in loc:
            if all(abs(x - k) >= md for k in kept): kept.append(int(x))
        out.append(sorted(kept))
    return out


def link(peaks, pitch):
    gate0 = max(3., 0.16 * pitch); act = []; fin = []
    for b, pk in enumerate(peaks):
        keep = []
        for t in act: (fin if b - t['b'] > P['skip'] else keep).append(t)
        act = keep; cand = []
        for i, t in enumerate(act):
            pred = t['x'] + t['s'] * (b - t['b'])
            for j, x in enumerate(pk):
                d = abs(x - pred)
                if d <= gate0 * (1 + 0.4 * (b - t['b'] - 1)): cand.append((d, i, j))
        ui, uj = set(), set()
        for d, i, j in sorted(cand):
            if i in ui or j in uj: continue
            ui.add(i); uj.add(j); t = act[i]; x = pk[j]
            s = (x - t['x']) / (b - t['b']); t['s'] = s if len(t['o']) == 1 else .75 * t['s'] + .25 * s
            t['o'].append((b, x)); t['b'], t['x'] = b, x
        for j, x in enumerate(pk):
            if j not in uj: act.append(dict(o=[(b, x)], b=b, x=x, s=0.))
    fin += act
    return [np.array(t['o'], float) for t in fin if len(t['o']) >= P['min_track_bands']]


def dp_paths(Q, pitch, half, count):
    nb, W = Q.shape; step = max(4, int(0.5 * pitch)); cols = np.arange(0, W, step); q = Q[:, cols].astype(float)
    jump = max(1, int(math.ceil(P['slope'] * step / half))); work = q.copy(); res = []
    ds = np.arange(-jump, jump + 1); pen = P['smooth'] * np.abs(ds); rows = np.arange(nb)
    for _ in range(count):
        S = work[:, 0].copy(); back = np.zeros((nb, len(cols)), int)
        for j in range(1, len(cols)):
            C = np.full((len(ds), nb), -1e9)
            for k, d in enumerate(ds):          # predecessor rows, smallest shift first (ties keep it)
                C[k, max(0, -d):nb - max(0, d)] = S[max(0, d):nb + min(0, d)] - pen[k]
            k = np.argmax(C, axis=0)
            S = C[k, rows] + work[:, j]; back[:, j] = rows + ds[k]
        p = np.zeros(len(cols), int); p[-1] = int(np.argmax(S))
        for j in range(len(cols) - 1, 0, -1): p[j - 1] = back[p[j], j]
        tq = q[p, np.arange(len(cols))]
        res.append((np.interp(np.arange(W), cols, p), np.interp(np.arange(W), cols, tq), float(tq.sum())))
        for j, b in enumerate(p): work[max(0, b - 2):b + 3, j] = np.minimum(work[max(0, b - 2):b + 3, j] - .5, -.2)
    return res


def coexistence(cr, tracks, pos, K, pk, pitch, only=None):
    """Reference definition (slow, used by tests); the detector uses CutEvidence.

    Per crossing: share of the bands in which its neighbours are visible where a
    line exists at the place this film should have (its crossing shifted parallel
    to the neighbours).  Relative, and immune to a track breaking."""
    nb = len(pk); n = len(cr); tol = 0.16 * pitch
    cs = [int(round(float(pos[int(min(max(round(x), 0), len(pos) - 1))]))) for x, _ in cr]
    ks = np.arange(-K, K + 1); DX = np.full((n, 2 * K + 1), np.nan)
    for j, (x, i) in enumerate(cr):
        t = tracks[i]; b = t[:, 0]; k = cs[j] + ks; ok = (k >= b[0]) & (k <= b[-1])
        DX[j, ok] = np.interp(k[ok], b, t[:, 1]) - x
    out = []
    for j, (x, i) in enumerate(cr):
        if only is not None and j != only: continue
        m = [q for q in range(j - 3, j + 4) if q != j and 0 <= q < n]
        if len(m) < 2: out.append(0.); continue
        d = DX[m]; vis = np.isfinite(d).mean(0) >= .5; h = t_ = 0
        for c in np.flatnonzero(vis):
            b = cs[j] + ks[c]
            if not 0 <= b < nb: continue
            own = DX[j, c]; xe = x + (own if np.isfinite(own) else np.nanmedian(d[:, c])); t_ += 1
            p = pk[b]; k = np.searchsorted(p, xe); h += min([abs(p[q] - xe) for q in (k - 1, k) if 0 <= q < len(p)], default=9e9) <= tol
        out.append(h / t_ if t_ >= 3 else 0.)
    return out if only is None else out[0]


def _nanmedian_cols(d: np.ndarray) -> np.ndarray:
    """np.nanmedian(d, axis=0) for a few rows, without the masked-array path."""
    srt = np.sort(d, axis=0)                       # NaN sort last
    cnt = np.isfinite(d).sum(0)
    lo = np.clip((cnt - 1) // 2, 0, len(d) - 1); hi = np.clip(cnt // 2, 0, len(d) - 1)
    cols = np.arange(d.shape[1])
    out = (srt[lo, cols] + srt[hi, cols]) / 2
    return np.where(cnt > 0, out, np.nan)


class CutEvidence:
    """Vectorised :func:`coexistence` for one cut.

    The parallel-shift table of every candidate does not depend on which films
    are currently selected, so it is built once per cut; the nearest-line test
    uses a padded peak table.  Results are identical to calling
    ``coexistence(sorted(base | {k}), ..., only=k)`` for every candidate k.
    """

    def __init__(self, cr, tracks, pos, K, pk, pitch):
        self.n, self.K, self.nb, self.tol = len(cr), K, len(pk), 0.16 * pitch
        self.x = np.array([c[0] for c in cr], float)
        self.cs = np.array([int(round(float(pos[int(min(max(round(x), 0), len(pos) - 1))]))) for x, _ in cr])
        self.ks = np.arange(-K, K + 1)
        self.DX = np.full((self.n, 2 * K + 1), np.nan)
        for j, (x, i) in enumerate(cr):
            t = tracks[i]; b = t[:, 0]; k = self.cs[j] + self.ks; ok = (k >= b[0]) & (k <= b[-1])
            self.DX[j, ok] = np.interp(k[ok], b, t[:, 1]) - x
        width = max([len(p) for p in pk] + [1])
        self.peaks = np.full((self.nb, width), np.inf)
        for b, p in enumerate(pk):
            self.peaks[b, :len(p)] = p

    def scores(self, selected) -> np.ndarray:
        """Co-existence of every candidate with the selected films as neighbours."""
        sel = np.sort(np.asarray(selected, int)); out = np.zeros(self.n)
        for j in range(self.n):
            left = sel[sel < j][-3:]; right = sel[sel > j][:3]
            m = np.r_[left, right]
            if len(m) < 2:
                continue
            d = self.DX[m]; vis = np.isfinite(d).mean(0) >= .5
            b = self.cs[j] + self.ks
            use = vis & (b >= 0) & (b < self.nb)
            if use.sum() < 3:
                continue
            own = self.DX[j, use]
            if np.isfinite(own).all():
                shift = own
            else:
                shift = np.where(np.isfinite(own), own, _nanmedian_cols(d[:, use]))
            xe = self.x[j] + shift
            near = np.abs(self.peaks[b[use]] - xe[:, None]).min(1)
            out[j] = float((near <= self.tol).sum()) / use.sum()
        return out


def width_factor(cr, tracks, pos, m, pitch, K=6, cache=None):
    """Line width relative to the other lines of the same cut. All sheets are the
    same film, so a line much wider than the rest is glare beside a nail."""
    h = int(.5 * pitch); W = []
    for x, i in cr:
        c = float(pos[int(min(max(round(x), 0), len(pos) - 1))]); t = tracks[i]; t = t[np.abs(t[:, 0] - c) <= K]; w = []
        for b, xx in t:
            b, xx = int(b), int(xx)
            if cache is not None and (b, xx) in cache:
                w.append(cache[b, xx]); continue
            lo = max(0, xx - h); l = m[b, lo:xx + h + 1]; k = xx - lo
            top = l[max(0, k - 3):k + 4].max(); th = .5 * (top + max(l[:k + 1].min(), l[k:].min())); p = q = k
            while p > 0 and l[p] > th: p -= 1
            while q < len(l) - 1 and l[q] > th: q += 1
            w.append(q - p)
            if cache is not None:
                cache[b, xx] = q - p
        W.append(float(np.median(w)) if w else 0.)
    W = np.array(W); med = max(float(np.median(W)), .08 * pitch)
    return np.clip((P['wide'] + .8 - W / med) / .8, P['wide_floor'], 1.)


def gap_logp(g, mu, sd):
    """Heavy-tailed spacing likelihood, relative to a perfectly regular gap."""
    core = (1 - P['tail']) * np.exp(-.5 * ((g - mu) / sd) ** 2)
    return np.log(core + P['tail'] * sd / mu) - np.log(1 - P['tail'] + P['tail'] * sd / mu)


def select_sequence(x, co, pitch):
    """Most plausible set of films among candidate lines: evidence + spacing."""
    x = np.asarray(x, float); n = len(x); e = np.clip(np.asarray(co), 0, 1)
    ev = P['alpha'] * np.log((e + .05) / (1 - e + .05)); mu, sd = pitch, .2 * pitch; sel = np.arange(n)
    for _ in range(3):
        S = ev.copy(); back = -np.ones(n, int)
        for j in range(n):
            for i in range(max(0, j - 8), j):
                g = x[j] - x[i]
                if g < P['sep'] * pitch or g > 3.5 * pitch: continue
                v = S[i] + ev[j] + gap_logp(g, mu, sd)
                if v > S[j]: S[j] = v; back[j] = i
        j = int(np.argmax(S)); best = float(S[j]); sel = []
        while j >= 0: sel.append(j); j = back[j]
        sel = np.array(sel[::-1])
        if len(sel) < 4: break
        g = np.diff(x[sel]); mu = float(np.median(g)); sd = float(np.clip(1.4826 * np.median(np.abs(g - mu)), .10 * mu, .22 * mu))
    irr = float(-gap_logp(np.diff(x[sel]), mu, sd).mean()) if len(sel) > 1 else 9.
    return sel, best, irr, mu, sd


def fuse(res, pitch):
    """Film-level fusion: pool the evidence of all good cuts in the coordinates of
    the best one (tracks crossing both cuts give the shift), then select once."""
    ref = max(res, key=lambda r: r['w']); good = [r for r in res if r['w'] >= P['fuse_ratio'] * ref['w']]
    rx = {i: x for x, i in ref['cand']}; items = []; cuts = []
    for r in good:
        if r is ref: f = lambda x: x
        else:
            an = np.array(sorted((x, x - rx[i]) for x, i in r['films'] if i in rx))
            if len(an) < max(5, .3 * len(ref['films'])): continue
            off = np.array([np.median(an[max(0, k - 2):k + 3, 1]) for k in range(len(an))])
            f = lambda x, a=an[:, 0], o=off: x - np.interp(x, a, o)
        m = len(cuts); cuts.append((r, f(r['films'][0][0]), f(r['films'][-1][0])))
        sel = {i for _, i in r['films']}
        items += [(f(x), m, float(c), i in sel) for (x, i), c in zip(r['cand'], r['coall'])]
    if len(cuts) < 2: return None
    items.sort(); gr = []
    for it in items:
        if gr and it[0] - np.mean([g[0] for g in gr[-1]]) < .22 * pitch and it[1] not in {g[1] for g in gr[-1]}: gr[-1].append(it)
        else: gr.append([it])
    X, E = [], []
    for g in gr:
        x = float(np.mean([v[0] for v in g])); w = np.array([P['absent'] * c[0]['w'] if c[1] - .7 * pitch <= x <= c[2] + .7 * pitch else 0. for c in cuts])
        e = np.zeros(len(cuts))
        for v in g: e[v[1]] = v[2]; w[v[1]] = cuts[v[1]][0]['w']
        X.append(x); E.append(float((w * e).sum() / max(w.sum(), 1e-12)))
    o = np.argsort(X); X = np.array(X)[o]; E = np.array(E)[o]
    sel, sc, irr, mu, sd = select_sequence(X, E, pitch)
    return dict(count=len(sel), x=X[sel], e=E[sel], irr=irr, cuts=len(cuts), ref=ref, X=X, E=E)


def crossings(tracks, pos):
    out = []; n = len(pos)
    for i, t in enumerate(tracks):
        b, x = t[:, 0], t[:, 1]; d = b - np.interp(x, np.arange(n), pos)
        sg = np.flatnonzero(d[:-1] * d[1:] <= 0)
        if len(sg):
            k = sg[0]; w = d[k] / (d[k] - d[k + 1]) if d[k] != d[k + 1] else 0.; xc = x[k] + w * (x[k + 1] - x[k])
        elif np.abs(d).min() <= 1.5:
            k = int(np.argmin(np.abs(d))); s = np.polyfit(b, x, 1)[0] if len(b) > 1 else 0.; xc = x[k] - s * d[k]
        else: continue
        if 0 <= xc < n: out.append((float(xc), i))
    return sorted(out)


def detect_orientation(raw: np.ndarray, cfg) -> tuple[bool, dict[str, Any]]:
    """Films are long lines: gradient energy is concentrated across them."""
    if cfg.film_orientation != 'auto':
        return cfg.film_orientation == 'horizontal', dict(source='configuration', films=cfg.film_orientation)
    s = cv2.resize(raw, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    ex = float((cv2.Sobel(s, cv2.CV_32F, 1, 0) ** 2).mean())
    ey = float((cv2.Sobel(s, cv2.CV_32F, 0, 1) ** 2).mean())
    return ey > ex, dict(source='structure_tensor', gradient_energy_ratio_x_over_y=ex / max(ey, 1e-9),
                         films='horizontal' if ey > ex else 'vertical')


def measure_pitch(work: np.ndarray, cfg) -> tuple[float | None, float]:
    med, _ = band_profiles(work, 40)
    pitch, strength = acf_pitch(np.maximum(tophat(med, 40.), 0), cfg.film_min_pitch, cfg.film_max_pitch)
    for _ in range(2):
        if pitch is None:
            break
        p2, s2 = acf_pitch(np.maximum(tophat(med, P['se_ratio'] * pitch), 0), cfg.film_min_pitch, cfg.film_max_pitch)
        if not p2:
            break
        converged = p2 == pitch
        pitch, strength = p2, s2
        if converged:      # same structuring element next time -> same answer
            break
    return pitch, strength


def evaluate_cut(pos, tq, tracks, pk, m, pitch, cache=None) -> dict[str, Any] | None:
    """Candidate lines of one cut -> evidence -> most plausible film sequence."""
    cr = crossings(tracks, pos)
    if len(cr) < 2:
        return None
    sel = np.arange(len(cr))
    thin = width_factor(cr, tracks, pos, m, pitch, cache=cache)
    evidence = CutEvidence(cr, tracks, pos, P['K'], pk, pitch)
    for _ in range(2):  # neighbours = the currently selected films
        co = evidence.scores(sel) * thin
        sel, _, irr, _, _ = select_sequence([c[0] for c in cr], co, pitch)
    films = [cr[k] for k in sel]
    if not films:
        return None
    a, b = int(films[0][0]), int(films[-1][0]) + 1
    q, qmin = float(tq[a:b].mean()), float(np.percentile(tq[a:b], 10))
    return dict(count=len(films), films=films, irr=irr, co=co[sel], cand=cr, coall=co, q=q, qmin=qmin, pos=pos, tq=tq,
                span=films[-1][0] - films[0][0],
                w0=(q * max(qmin, .05) ** .5) ** 2 * math.exp(-P['beta'] * irr))


def _result(count, pitch, status, confidence, debug, art, positions=(), peaks=()) -> PaperCountResult:
    debug.update(count=count, status=status, confidence=confidence, period=pitch,
                 mean_peak_spacing=float(np.mean(np.diff(positions))) if len(positions) > 1 else None,
                 count_breakdown=dict(confirmed=count if status == 'ok' else 0, uncertain=0 if status == 'ok' else count,
                                      thickness_inferred=0, estimated_total=count))
    return PaperCountResult(count, list(positions), list(peaks), [], [], pitch, 'bright_line', confidence, debug, art)


def process_films(image: np.ndarray, cfg) -> PaperCountResult:
    gray = to_gray(image)
    raw = gray.astype(np.float32) * (255. / np.iinfo(gray.dtype).max)
    if min(raw.shape) < 64:
        raise ValueError('Image too small for film counting')
    transpose, orientation = detect_orientation(raw, cfg)
    full = np.ascontiguousarray(raw.T) if transpose else raw
    h, w = full.shape
    # Columns holding anything at all (saves time only; tracks decide membership).
    occ = np.flatnonzero((full[::4] > max(12., .08 * np.percentile(full[::4, ::4], 99))).mean(0) > .05)
    x0, x1 = (int(max(0, occ.min() - 20)), int(min(w, occ.max() + 20))) if len(occ) else (0, w)
    work = full[:, x0:x1]
    # 8-bit input: medians on the original integers are the same numbers, 4x less memory traffic.
    exact = (np.ascontiguousarray(gray.T) if transpose else gray)[:, x0:x1] if gray.dtype == np.uint8 else work
    warnings: list[str] = []
    debug: dict[str, Any] = dict(
        algorithm='nail_films', image_shape=list(image.shape), image_dtype=str(image.dtype), config=cfg.to_dict(),
        constants=dict(P), orientation=orientation, transposed=bool(transpose), gradient_polarity='bright_line',
        roi=dict(x1=0, x2=h, y1=x0, y2=x1) if transpose else dict(x1=x0, x2=x1, y1=0, y2=h),
        polarity_scores={p: dict(score=0.) for p in ('positive', 'negative')}, raw_candidate_count=0,
        films=[], paths=[], warnings=warnings)
    art: dict[str, Any] = dict(roi=image, full=full, x0=x0, x1=x1, transposed=transpose)
    pitch, strength = measure_pitch(exact, cfg) if work.shape[1] >= 3 * cfg.film_min_pitch else (None, 0.)
    debug.update(pitch=pitch, pitch_strength=strength,
                 polarity_scores={p: dict(score=strength) for p in ('positive', 'negative')})
    if pitch is None:
        warnings.append('No repeating film lines found.')
        return _result(0, None, 'no_periodic_signal', 0., debug, art)
    R, m, half = response(exact, pitch)
    if not R.shape[0]:
        warnings.append('No stack of film lines found.')
        return _result(0, pitch, 'no_films', 0., debug, art)
    Q, A, _ = quality(R, m, pitch)
    pk = peaks_of(R, A, pitch)
    tracks = link(pk, pitch)
    paths = dp_paths(uniform_filter1d(Q, 9, axis=0, mode='constant'), pitch, half, cfg.film_paths)
    widths: dict = {}                     # line widths are shared by all cuts
    res = [r for r in (evaluate_cut(pos, tq, tracks, pk, m, pitch, widths) for pos, tq, _ in paths) if r]
    art.update(R=R, m=m, Q=Q, tracks=tracks, half=half, cuts=res)
    if not res or max(r['count'] for r in res) < 3:
        warnings.append('No stack of film lines found.')
        return _result(0, pitch, 'no_films', 0., debug, art)
    wide = max([r['span'] for r in res if r['irr'] < 1.3] or [r['span'] for r in res])
    for r in res:
        r['cover'] = min(1., r['span'] / max(wide, 1.))
        r['w'] = r['w0'] * r['cover'] ** 6 + 1e-12
    top = max(r['w'] for r in res)
    votes: dict[int, float] = {}
    for r in res:
        r['votes'] = r['w'] >= P['vote_ratio'] ** 2 * top
        if r['votes']:
            votes[r['count']] = votes.get(r['count'], 0.) + r['w'] + 1e-9
    vote = max(votes, key=votes.get)
    agree = votes[vote] / sum(votes.values())
    fused = fuse(res, pitch)
    use_fusion = bool(fused and agree < cfg.film_trust and abs(fused['count'] - vote) <= 2)
    count = fused['count'] if use_fusion else vote
    primary = fused['ref'] if use_fusion else max((r for r in res if r['votes'] and r['count'] == vote), key=lambda r: r['w'])
    irr = min(r['irr'] for r in res if r['votes'])
    clean = max(r['q'] * max(r['qmin'], 0) ** .5 for r in res)
    if agree < cfg.film_trust:
        warnings.append(f'Cuts disagree (agreement {agree:.2f}): ' + ', '.join(str(k) for k in sorted(votes)) + '.')
    if fused and fused['count'] != count:
        warnings.append(f"Pooled evidence gives {fused['count']}, cuts give {count}.")
    if irr > cfg.film_irregular_ok:
        warnings.append(f'Film spacing is irregular ({irr:.2f}): loose sheet ends or peeled films in view.')
    if clean < .5:
        warnings.append(f'No clean dark film band across the whole stack (quality {clean:.2f}).')
    status = 'review_required' if warnings else 'ok'
    confidence = float(agree * min(1., clean) * math.exp(-max(0., irr - .5)))
    n = len(primary['pos'])
    xe = list(zip(fused['x'], fused['e'])) if use_fusion else [(f[0], c) for f, c in zip(primary['films'], primary['co'])]
    films = []
    for k, (x, e) in enumerate(xe, 1):
        y = float((primary['pos'][int(min(max(round(x), 0), n - 1))] + 1) * half)
        X = float(x + x0)
        films.append(dict(number=k, source='detected', work_x=X, work_y=y, input_x=y if transpose else X,
                          input_y=X if transpose else y, evidence=float(e)))
    debug.update(
        raw_candidate_count=len(primary['cand']), films=films,
        count_method='pooled_evidence' if use_fusion else 'agreeing_cuts',
        path_vote_count=vote, agreement=float(agree), irregularity=irr, cleanness=clean,
        fusion=None if not fused else dict(count=fused['count'], cuts=fused['cuts'], irregularity=fused['irr']),
        paths=[dict(index=i, count=r['count'], quality=r['q'], quality_p10=r['qmin'], irregularity=r['irr'], cover=r['cover'],
                    weight=r['w'], votes=bool(r['votes']), primary=r is primary) for i, r in enumerate(res)],
        coordinate_system_films='input_x/input_y: image passed to the detector; work_*: films-vertical frame')
    art.update(primary=primary, final_films=films)
    pos = [int(round(f['work_x'])) for f in films]
    peaks = [PeakCandidate(y=v, prominence=f['evidence'], height=f['evidence'], width=0., source='detected')
             for v, f in zip(pos, films)]
    return _result(count, pitch, status, confidence, debug, art, pos, peaks)
