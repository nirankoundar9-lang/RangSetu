import numpy as np
from colorspacious import cspace_convert
from skimage.color import deltaE_ciede2000, rgb2lab
from sklearn.cluster import KMeans


def key_colours(img, k=8, min_share=0.02, sample=20000, seed=0):
    """Main non-grey colours of a figure and the share of coloured pixels each covers."""
    px = img.reshape(-1, 3).astype(float) / 255.0
    lab = rgb2lab(px)
    px = px[np.hypot(lab[:, 1], lab[:, 2]) > 15]          # drop white, black and greys
    if len(px) == 0:
        return np.empty((0, 3)), np.empty(0)
    rng = np.random.default_rng(seed)
    px = px[rng.choice(len(px), min(sample, len(px)), replace=False)]
    km = KMeans(min(k, len(px)), n_init=4, random_state=seed).fit(px)
    share = np.bincount(km.labels_, minlength=km.n_clusters) / len(px)
    keep = share >= min_share
    return km.cluster_centers_[keep], share[keep]


def simulate(rgb, kind, severity=100):
    """How a protan or deutan reader sees these colours (Machado et al. 2009 model)."""
    space = {"name": "sRGB1+CVD", "cvd_type": kind, "severity": severity}
    return np.clip(cspace_convert(rgb, space, "sRGB1"), 0, 1)


def de(a, b):
    return float(deltaE_ciede2000(rgb2lab(a), rgb2lab(b)))


def rangsetu_score(img, tau=10, distinct=15):
    """0-100: share of meaningful colour pairs (area-weighted) that stay distinguishable."""
    cols, w = key_colours(img)
    sims = [simulate(cols, t) for t in ("protanomaly", "deuteranomaly")]
    total = lost = 0.0
    failing = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if de(cols[i], cols[j]) < distinct:           # already alike for everyone
                continue
            pw = w[i] * w[j]
            total += pw
            worst = min(de(s[i], s[j]) for s in sims)
            if worst < tau:
                lost += pw
                failing.append((i, j, round(worst, 1)))
    score = 100 * (1 - lost / total) if total else 100.0
    return score, cols, failing


if __name__ == "__main__":
    # Toy "map": red, green, blue and orange regions on white, with a black label bar.
    img = np.full((200, 300, 3), 255, np.uint8)
    img[:100, :150] = (220, 50, 47)     # red
    img[:100, 150:] = (60, 170, 60)     # green
    img[100:, :150] = (40, 90, 200)     # blue
    img[100:, 150:] = (240, 160, 30)    # orange
    img[90:110, 20:120] = 0             # label bar
    s, cols, bad = rangsetu_score(img)
    print("score", round(s, 1))
    for i, j, d in bad:
        print("fails:", np.round(cols[i] * 255), "vs", np.round(cols[j] * 255), "sim dE", d)
