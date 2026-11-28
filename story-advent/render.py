"""Advent story: white 'V prítomnosti Kráľa' cover -> iridescent sermon card. 7 s, 1080x1920.
python3 render.py [out.mp4]   |   python3 render.py --stills
"""
import subprocess, sys, math
import numpy as np
from PIL import Image

W, H, FPS, DUR = 1080, 1920, 30, 7.0
OUT = next((a for a in sys.argv[1:] if a.endswith('.mp4')), 'story_advent.mp4')
rng = np.random.default_rng(7)

white = np.asarray(Image.open('white.png').convert('RGB')).astype(np.float32)
iri = np.asarray(Image.open('iri.png').convert('RGB')).astype(np.float32)
lum = lambda a: a.mean(axis=2)
sat = lambda a: a.max(axis=2) - a.min(axis=2)


# ---------------- helpers ----------------
def box1(a, r, axis):
    pad = [(0, 0)] * a.ndim; pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode='edge'), axis=axis)
    n = a.shape[axis]
    return (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis) - np.take(c, np.arange(n), axis=axis)) / (2 * r + 1)

def gblur(a, r):
    r = max(1, int(r / 1.7))
    for _ in range(3):
        a = box1(box1(a, r, 0), r, 1)
    return a

def dilate(m, k):
    from PIL import ImageFilter
    return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(k))) / 255.0

def fill_holes(img, mask, radius=16, iters=4):
    out, keep = img.copy(), 1.0 - mask
    for _ in range(iters):
        den = gblur(keep, radius)
        est = gblur(out * keep[..., None], radius) / np.maximum(den, 1e-4)[..., None]
        out = np.where(mask[..., None] > 0, est, out)
        keep = np.maximum(keep, (den > 0.1) * mask * 0.999)
        radius *= 2
    return out

def clamp01(x): return max(0.0, min(1.0, x))
def seg(t, a, b): return clamp01((t - a) / (b - a))
def io_cubic(x): return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2
def o_cubic(x): return 1 - (1 - x) ** 3
def o_quint(x): return 1 - (1 - x) ** 5

def over(base, color, alpha, x0, y0):
    h, w = alpha.shape
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if X1 <= X0 or Y1 <= Y0: return
    a = alpha[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None]
    col = color if np.ndim(color) == 1 else color[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    base[Y0:Y1, X0:X1] = base[Y0:Y1, X0:X1] * (1 - a) + col * a


# ---------------- white card: gold group + clean paper ----------------
gold_w = np.clip((sat(white) - 10) / 55, 0, 1)
white_clean = fill_holes(white, dilate((gold_w > 0.03).astype(np.float32), 11))
BG = (104, 688, 980, 1176)                      # crown + title on the cover
gx0, gy0, gx1, gy1 = BG
ga = gold_w[gy0:gy1, gx0:gx1]
bgc = white_clean[gy0:gy1, gx0:gx1]
gcol = np.clip((white[gy0:gy1, gx0:gx1] - (1 - ga[..., None]) * bgc) / np.maximum(ga[..., None], 0.2), 0, 255)
group_rgba = np.dstack([gcol, ga * 255]).astype(np.uint8)
group_img = Image.fromarray(group_rgba, 'RGBA')
extras_a = gold_w.copy(); extras_a[gy0:gy1, gx0:gx1] = 0   # everything else on the cover

BIG_TITLE_C = ((104 + 977) / 2, (941 + 1172) / 2)
SMALL_TITLE_C = ((312 + 767) / 2, (251 + 366) / 2)
S_END = (767 - 312) / (977 - 104)
GROUP_C0 = ((gx0 + gx1) / 2, (gy0 + gy1) / 2)   # group centre at scale 1

# ---------------- iridescent card: clean + element layers ----------------
Li = lum(iri)
goldm = (Li < 178).astype(np.float32)
hole = dilate(dilate(goldm, 21), 21)
iri_clean = fill_holes(iri, hole)
Lc = lum(iri_clean)

soft = gblur(dilate(dilate(goldm, 19), 17), 6)

def layer(x0, y0, x1, y1):
    a = np.clip(soft[y0:y1, x0:x1] * 1.15, 0, 1).astype(np.float32)
    gm = np.clip((Lc[y0:y1, x0:x1] - Li[y0:y1, x0:x1]) / 60, 0, 1)
    return [x0, y0, iri[y0:y1, x0:x1].copy(), a, gm]

L = {
    'top':     layer(300, 98, 782, 380),
    'candle':  layer(104, 252, 182, 690),
    'badge':   layer(874, 244, 988, 338),
    'starA':   layer(508, 512, 576, 578),
    'nadej':   layer(88, 752, 992, 915),
    'prich':   layer(88, 915, 992, 1080),
    'name':    layer(300, 1163, 778, 1218),
    'starB':   layer(504, 1324, 576, 1396),
    'date':    layer(88, 1498, 418, 1660),
    'div':     layer(528, 1490, 552, 1676),
    'icon':    layer(846, 1550, 946, 1670),
}
rule_full = layer(95, 186, 985, 220)
rule_full[3][:, 300 - 95:782 - 95] = 0          # middle part travels with 'top'

# ---------------- snow ----------------
N = 170
fx = rng.uniform(0, W, N); fy0 = rng.uniform(-200, H + 200, N)
depth = rng.uniform(0, 1, N) ** 1.6                 # 0 far, 1 near
fr = 1.4 + depth * 5.5
fspd = 55 + depth * 170
fsw = rng.uniform(8, 34, N); fph = rng.uniform(0, 2 * np.pi, N); ffq = rng.uniform(0.25, 0.7, N)
fop = 0.45 + 0.5 * rng.uniform(0, 1, N)
bokeh = rng.uniform(0, 1, N) > 0.93               # a few big soft foreground flakes
fr[bokeh] *= 2.6; fop[bokeh] *= 0.35
sprites = {}
def sprite(r):
    k = round(r * 2) / 2
    if k not in sprites:
        R = int(math.ceil(k * 2.2)) + 1
        y, x = np.mgrid[-R:R + 1, -R:R + 1]
        sprites[k] = np.exp(-(x * x + y * y) / (2 * (k * 0.75) ** 2)).astype(np.float32)
    return sprites[k]

def snow_alpha(t):
    acc = np.zeros((H, W), np.float32)
    ys = (fy0 + fspd * t) % (H + 400) - 200
    xs = (fx + fsw * np.sin(2 * np.pi * ffq * t + fph)) % W
    for i in range(N):
        s = sprite(fr[i]); R = s.shape[0] // 2
        x0, y0 = int(xs[i]) - R, int(ys[i]) - R
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + s.shape[1], W), min(y0 + s.shape[0], H)
        if X1 <= X0 or Y1 <= Y0: continue
        acc[Y0:Y1, X0:X1] += s[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * fop[i]
    return np.clip(acc, 0, 1)

# ---------------- sparkle flare ----------------
def flare(img, cx, cy, size, k, color):
    """4-point glint + soft glow, k in 0..1."""
    if k <= 0.01: return
    R = int(size * 2.2)
    y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    d2 = x * x + y * y
    glow = np.exp(-d2 / (2 * (size * 0.45) ** 2)) * 0.55
    ray = (np.exp(-(y * y) / 2.2) * np.exp(-np.abs(x) / (size * 0.55)) +
           np.exp(-(x * x) / 2.2) * np.exp(-np.abs(y) / (size * 0.55)))
    a = np.clip((glow + ray * 0.9) * k, 0, 0.95).astype(np.float32)
    over(img, np.array(color, np.float32), a, int(cx) - R, int(cy) - R)

def twinkle(t, seed, speed=1.0):
    return 0.5 + 0.5 * math.sin(t * 2 * math.pi * 0.55 * speed + seed * 2.1) ** 3

WHITE_STARS = [(539, 540, 46, 0.0), (225, 1210, 20, 1.3), (540, 1391, 52, 2.4), (401, 1494, 22, 3.7), (526, 1042, 18, 5.1)]
IRI_STARS = [(542, 545, 40, 0.7), (540, 1360, 42, 2.9)]
GOLD_GLINT = (214, 168, 82)
WARM_WHITE = (255, 247, 228)

def shine(col, a, t, t0, t1, x0, w):
    """diagonal light sweep inside a gold layer"""
    p = seg(t, t0, t1)
    if p <= 0 or p >= 1: return col
    h = col.shape[0]
    yy, xx = np.mgrid[0:h, 0:col.shape[1]].astype(np.float32)
    pos = -300 + (w + 600) * io_cubic(p)
    band = np.exp(-((xx + yy * 0.45 - pos) ** 2) / (2 * 55 ** 2))[..., None] * 0.75
    return col + (255 - col) * band * a[..., None]

# ---------------- timeline ----------------
T_EXTRA = (1.85, 2.3)
T_FLY = (2.05, 3.25)
T_REVEAL = (2.25, 3.4)
REVEAL_C = (540, 930)
REVEAL_R1 = math.hypot(1080, 1920) * 0.85
T_HAND = (3.1, 3.5)          # flying group -> real 'top' layer
T_RULE = (3.15, 3.75)
STAGGER = [('candle', 3.3), ('badge', 3.4), ('starA', 3.5), ('nadej', 3.6), ('prich', 3.75),
           ('name', 3.95), ('starB', 4.05), ('date', 4.15), ('icon', 4.3)]
ELEM_D, RISE = 0.65, 34
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
dist = np.hypot(xx - REVEAL_C[0], yy - REVEAL_C[1])


def frame(t):
    # --- background reveal (circle of light from the crown) ---
    p = io_cubic(seg(t, *T_REVEAL))
    r = REVEAL_R1 * p
    if p <= 0:
        m = np.zeros((H, W), np.float32)
    else:
        m = np.clip((r - dist) / 40 + 0.5, 0, 1)
    fe = 1 - o_cubic(seg(t, *T_EXTRA))
    wbg = white_clean + (white - white_clean) * (extras_a * fe)[..., None]
    img = wbg * (1 - m[..., None]) + iri_clean * m[..., None]
    if 0 < p < 1:   # golden light ring on the reveal edge
        ring = np.exp(-((dist - r) ** 2) / (2 * 26 ** 2)) * 0.85 * math.sin(math.pi * p) ** 0.5
        img = img + (np.array([255, 226, 160], np.float32) - img) * ring[..., None]
        halo = np.exp(-((dist - r + 70) ** 2) / (2 * 90 ** 2)) * 0.25 * math.sin(math.pi * p)
        img = img + (255 - img) * halo[..., None]

    # --- cover stars twinkle (fade with extras) ---
    for i, (cx, cy, s, sd) in enumerate(WHITE_STARS):
        k = (0.25 + 0.75 * twinkle(t, sd)) * fe * min(1, t / 0.3 + 0.4)
        flare(img, cx, cy, s, k * 0.8, GOLD_GLINT)

    # --- flying crown + title ---
    f = io_cubic(seg(t, *T_FLY))
    hand = o_cubic(seg(t, *T_HAND))
    if hand < 1:
        sc = 1 + (S_END - 1) * f
        tcx = BIG_TITLE_C[0] + (SMALL_TITLE_C[0] - BIG_TITLE_C[0]) * f
        tcy = BIG_TITLE_C[1] + (SMALL_TITLE_C[1] - BIG_TITLE_C[1]) * f
        gw, gh = max(2, round(group_img.width * sc)), max(2, round(group_img.height * sc))
        g = group_img if sc == 1 else group_img.resize((gw, gh), Image.LANCZOS)
        g = np.asarray(g).astype(np.float32)
        col, a = g[..., :3], g[..., 3] / 255 * (1 - hand)
        col = shine(col, a, t, 0.35, 1.55, 0, g.shape[1])
        # position: keep title centre on the path
        ox = tcx - (BIG_TITLE_C[0] - gx0) * sc
        oy = tcy - (BIG_TITLE_C[1] - gy0) * sc
        over(img, col, a, int(round(ox)), int(round(oy)))

    # --- landing: real header layers ---
    if hand > 0:
        x0, y0, col, a, gm = L['top']
        col = shine(col, gm, t, 5.0, 6.1, 0, col.shape[1])
        over(img, col, a * hand, x0, y0)
    pr = o_quint(seg(t, *T_RULE))
    if pr > 0:
        x0, y0, col, a, _ = rule_full
        half = (985 - 95) / 2 * pr
        cxr = 540 - x0
        mask = (np.abs(np.arange(a.shape[1]) - cxr) <= half).astype(np.float32)[None]
        over(img, col, a * mask, x0, y0)

    # --- staggered card elements ---
    for k, t0 in STAGGER:
        q = seg(t, t0, t0 + ELEM_D)
        if q <= 0: continue
        x0, y0, col, a, gm = L[k]
        if k in ('nadej', 'prich'):
            col = shine(col, gm, t, 4.9 + (0.12 if k == 'prich' else 0), 6.0, 0, col.shape[1])
        dy = int(round(RISE * (1 - o_cubic(q))))
        over(img, col, a * o_cubic(q), x0, y0 + dy)
    qd = o_quint(seg(t, 4.2, 4.8))           # divider grows
    if qd > 0:
        x0, y0, col, a, _ = L['div']
        hh = a.shape[0]
        mask = (np.abs(np.arange(hh) - hh / 2) <= hh / 2 * qd).astype(np.float32)[:, None]
        over(img, col, a * mask, x0, y0)

    # --- candle flame glow ---
    qc = o_cubic(seg(t, 3.3, 3.9))
    if qc > 0:
        fl = 0.55 + 0.25 * math.sin(t * 17) * math.sin(t * 7.3 + 1) + 0.1 * math.sin(t * 31)
        flare(img, 142, 272, 26, qc * fl * 0.55, (255, 214, 140))

    # --- card stars twinkle ---
    for (cx, cy, s, sd) in IRI_STARS:
        qs = o_cubic(seg(t, 3.6, 4.4))
        flare(img, cx, cy, s, qs * (0.2 + 0.8 * twinkle(t, sd, 1.2)) * 0.85, WARM_WHITE)

    # --- snow (gold dust on the cover, white snow on the card) ---
    sa = snow_alpha(t)[..., None]
    snow_col = np.array(GOLD_GLINT, np.float32) * (1 - m[..., None]) + np.array([255, 255, 255], np.float32) * m[..., None]
    img = img * (1 - sa) + snow_col * sa

    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    if '--stills' in sys.argv:
        ts = [0.0, 1.0, 2.2, 2.7, 3.1, 3.6, 4.2, 5.4, 6.9]
        ims = [Image.fromarray(frame(t)) for t in ts]
        sheet = Image.new('RGB', (300 * len(ims), 533))
        for i, im in enumerate(ims):
            sheet.paste(im.resize((300, 533)), (i * 300, 0))
        sheet.save('contact.png')
        ims[-1].save('last.png'); ims[3].save('mid.png'); ims[0].save('first.png')
        sys.exit()
    n = int(DUR * FPS)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-shortest',
                           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                           '-profile:v', 'high', '-movflags', '+faststart', '-c:a', 'aac', OUT],
                          stdin=subprocess.PIPE)
    for i in range(n):
        ff.stdin.write(frame(i / FPS).tobytes())
    ff.stdin.close(); ff.wait()
    print('done', OUT)
