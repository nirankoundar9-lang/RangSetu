import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.color import rgb2lab
from rangsetu_score import simulate, de

# Okabe-Ito palette (without black), designed for colour-blind readers.
OKABE_ITO = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66],
                      [0, 114, 178], [213, 94, 0], [204, 121, 167]]) / 255.0


def min_gap(cols):
    """Smallest CIEDE2000 gap between any two colours, in normal, protan and deutan views."""
    if len(cols) < 2:
        return 100.0
    views = [cols] + [simulate(cols, t) for t in ("protanomaly", "deuteranomaly")]
    return min(de(v[i], v[j]) for v in views for i, j in itertools.combinations(range(len(cols)), 2))


def new_palette(cols, tau=10):
    """Closest safe colour for each key colour; tries cheaper matches first. None if impossible."""
    if len(cols) == 0 or len(cols) > len(OKABE_ITO):
        return None
    cost = np.array([[de(c, p) for p in OKABE_ITO] for c in cols])
    _, best = linear_sum_assignment(cost)
    if min_gap(OKABE_ITO[best]) >= tau:
        return OKABE_ITO[best]
    perms = sorted(itertools.permutations(range(len(OKABE_ITO)), len(cols)),
                   key=lambda p: cost[range(len(cols)), list(p)].sum())
    for perm in perms[:2000]:
        if min_gap(OKABE_ITO[list(perm)]) >= tau:
            return OKABE_ITO[list(perm)]
    return None


def recolour(img, cols, newcols):
    """Repaint coloured pixels with their key colour's replacement; keep greys, black and white."""
    px = img.reshape(-1, 3).astype(float) / 255.0
    lab = rgb2lab(px)
    coloured = np.hypot(lab[:, 1], lab[:, 2]) > 15
    near = ((px[:, None, :] - cols[None]) ** 2).sum(-1).argmin(1)
    out = px.copy()
    out[coloured] = newcols[near[coloured]]
    return (out.reshape(img.shape) * 255).round().astype(np.uint8)


# ---------- Gentle fix: change only clashing colours, as little as possible ----------
from skimage.color import lab2rgb


def _views(cols):
    return [cols] + [simulate(cols, t) for t in ("protanomaly", "deuteranomaly")]


def _bad_pairs(cols, tau, distinct):
    """Pairs that look different normally but collapse in a colour-blind view."""
    out = []
    sims = _views(cols)[1:]
    for i, j in itertools.combinations(range(len(cols)), 2):
        if de(cols[i], cols[j]) >= distinct and min(de(s[i], s[j]) for s in sims) < tau:
            out.append((i, j))
    return out


def _ok_with(cols, k, cand, tau, distinct, orig):
    """Would colour k = cand keep every pair involving k readable in all views?"""
    trial = cols.copy()
    trial[k] = cand
    views = _views(trial)
    for j in range(len(cols)):
        if j == k:
            continue
        if de(orig[k], orig[j]) < distinct:      # pair was alike to begin with; leave it
            continue
        if min(de(v[k], v[j]) for v in views) < tau:
            return False
    return True


def _in_gamut(lab):
    rgb = lab2rgb(lab[None])[0]
    return rgb, de(rgb, rgb) == 0 and float(np.abs(rgb2lab(np.clip(rgb, 0, 1)) - lab).max()) < 2.0


def gentle_palette(cols, shares, tau=10, distinct=15, max_rounds=10):
    """Change the fewest colours, keeping them bright: turn the hue (towards blue or yellow,
    which colour-blind readers still see) before touching lightness, never dull or blacken."""
    cols = cols.copy()
    orig = cols.copy()
    lab0 = rgb2lab(orig)
    for _ in range(max_rounds):
        bad = _bad_pairs(cols, tau, distinct)
        if not bad:
            return cols
        involved = sorted({k for p in bad for k in p}, key=lambda k: shares[k])
        best = None                                  # (cost, k, rgb)
        for k in involved:
            L, a, b = lab0[k]
            C, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
            for dh in range(-120, 121, 10):
                for dL in (0, 6, -6, 12, -12, 18, -18):
                    for cs in (1.0, 1.15, 0.9, 1.3):
                        Ln, Cn, hn = L + dL, max(C * cs, 25), np.radians(h + dh)
                        if not 25 <= Ln <= 90:
                            continue
                        lab = np.array([Ln, Cn * np.cos(hn), Cn * np.sin(hn)])
                        rgb, ok = _in_gamut(lab)
                        if not ok:
                            continue
                        # cost: how far it moved, lightness and dulling count extra
                        cost = de(orig[k], rgb) + 1.5 * abs(dL) + 20 * max(0, 0.95 - cs)
                        if best is not None and cost >= best[0]:
                            continue
                        if _ok_with(cols, k, rgb, tau, distinct, orig):
                            best = (cost, k, rgb)
        if best is None:
            return None
        cols[best[1]] = best[2]
    return cols if not _bad_pairs(cols, tau, distinct) else None


def recolour_soft(img, cols, newcols):
    """Shift each coloured pixel by its key colour's change, so shading and texture survive."""
    px = img.reshape(-1, 3).astype(float) / 255.0
    lab = rgb2lab(px)
    coloured = np.hypot(lab[:, 1], lab[:, 2]) > 15
    near = ((px[:, None, :] - cols[None]) ** 2).sum(-1).argmin(1)
    shift = rgb2lab(newcols) - rgb2lab(cols)
    out_lab = lab.copy()
    out_lab[coloured] += shift[near[coloured]]
    out = lab2rgb(out_lab[:, None, :])[:, 0, :]
    out[~coloured] = px[~coloured]
    return (np.clip(out, 0, 1).reshape(img.shape) * 255).round().astype(np.uint8)
