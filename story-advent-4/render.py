"""Advent 4/4 story (20. 12.): candles light one by one -> 'Láska ako dar' -> 'Slávnostné bohoslužby so speváckym zborom'.
15 s, 1080x1920, 30 fps. Slow push-in, drifting candle-light on paper, flickering flames, twinkling stars.
python3 render.py [out.mp4]   |   python3 render.py --stills
"""
import subprocess, sys, math
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as nd

OW, OH, FPS, DUR = 1080, 1920, 30, 15.0
S = 0.625                                   # working scale of the 2160x3840 sources
W, H = int(2160 * S), int(3840 * S)         # 1350x2400 (push-in never upsamples)
OUT = next((a for a in sys.argv[1:] if a.endswith('.mp4')), 'story_advent4_20-12.mp4')
rng = np.random.default_rng(20)

def load(p): return np.asarray(Image.open(p).convert('RGB').resize((W, H), Image.LANCZOS)).astype(np.float32)
A, B = load('choir.png'), load('laska.png')

# ---------------- helpers ----------------
def clamp01(x): return max(0.0, min(1.0, x))
def seg(t, a, b): return clamp01((t - a) / (b - a))
def io_cubic(x): return 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2
def o_cubic(x): return 1 - (1 - x) ** 3
def o_back(x, k=1.6): return 1 + (k + 1) * (x - 1) ** 3 + k * (x - 1) ** 2

def gold_alpha(img):
    sat = img.max(2) - img.min(2)
    return np.clip((sat - 10) / 55, 0, 1)

def fill_holes(img, mask, radius=10, iters=4):
    out, keep = img.copy(), 1.0 - mask
    for _ in range(iters):
        den = nd.uniform_filter(keep, radius * 2 + 1)
        est = np.stack([nd.uniform_filter(out[..., c] * keep, radius * 2 + 1) for c in range(3)], -1) / np.maximum(den, 1e-4)[..., None]
        out = np.where(mask[..., None] > 0, est, out)
        keep = np.maximum(keep, (den > 0.1) * mask * 0.999)
        radius *= 2
    return out

def over(base, col, a, x0, y0):
    h, w = a.shape
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None]
    c = col if np.ndim(col) == 1 else col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    base[Y0:Y1, X0:X1] = base[Y0:Y1, X0:X1] * (1 - aa) + c * aa

def tint(base, color, a, x0, y0):
    over(base, np.array(color, np.float32), a, x0, y0)

# ---------------- separate gold from paper ----------------
gA, gB = gold_alpha(A), gold_alpha(B)
holeA = nd.binary_dilation(gA > 0.03, iterations=5).astype(np.float32)
PAPER = fill_holes(A, holeA)

def unpremul(img, g, paper):
    return np.clip((img - (1 - g[..., None]) * paper) / np.maximum(g[..., None], 0.2), 0, 255)
colA, colB = unpremul(A, gA, PAPER), unpremul(B, gB, PAPER)

def layer(src, g, x0, y0, x1, y1):
    x0, y0, x1, y1 = [int(round(v * S)) for v in (x0, y0, x1, y1)]
    return dict(x=x0, y=y0, col=src[y0:y1, x0:x1].copy(), a=g[y0:y1, x0:x1].copy())

LA = lambda *r: layer(colA, gA, *r)
LB = lambda *r: layer(colB, gB, *r)
crown = LA(190, 215, 1975, 468)
badge = LA(1750, 490, 1980, 712)
header = LA(515, 468, 1650, 800)
cand_body = [LA(205, 581 + 232 * i, 362, 745 + 232 * i) for i in range(4)]
cand_flame = [LA(240, 500 + 232 * i, 330, 581 + 232 * i) for i in range(4)]
starA, starB = LA(1005, 1075, 1170, 1235), LA(1000, 2665, 1162, 2828)
choir = [LA(140, 1570, 2020, 1848), LA(140, 1848, 2020, 2112), LA(140, 2125, 2020, 2305), LA(140, 2320, 2020, 2475)]
laska = [LB(140, 1500, 2020, 1830), LB(140, 1850, 2020, 2110), LB(140, 2282, 2020, 2371), LB(140, 2371, 2020, 2480)]
date = LA(180, 3000, 865, 3340)
divider = LA(1058, 2985, 1102, 3352)
logo = LA(1690, 3100, 1895, 3345)

def soft(a, r):
    return nd.gaussian_filter(np.pad(a, r * 2), r)

# glow sprite behind the choir line (emphasis)
CH_GLOW = [soft(c['a'], 14) for c in choir[2:]]

# ---------------- background: drifting candle-light on paper ----------------
LW, LH = 54, 96
ly, lx = np.mgrid[0:LH, 0:LW].astype(np.float32) / LH
WAVES = [(rng.uniform(1.5, 3.5), rng.uniform(0, 2 * np.pi), rng.uniform(0.04, 0.09), rng.uniform(0, 2 * np.pi)) for _ in range(6)]

def light_field(t):
    f = np.zeros((LH, LW), np.float32)
    for k, ang, spd, ph in WAVES:
        d = lx * math.cos(ang) + ly * math.sin(ang)
        f += np.sin(2 * np.pi * (k * d - spd * t) + ph)
    f /= len(WAVES) ** 0.5
    return np.asarray(Image.fromarray(f).resize((W, H), Image.BICUBIC))

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
CAND_C = [(283 * S, (545 + 232 * i) * S) for i in range(4)]
CAND_D = [np.hypot(xx - cx, yy - cy) for cx, cy in CAND_C]

# ---------------- light motes (warm dust rising in candle-light) ----------------
NM = 46
mx = rng.uniform(0, W, NM); my0 = rng.uniform(0, H, NM)
mspd = rng.uniform(14, 38, NM); msw = rng.uniform(6, 22, NM); mph = rng.uniform(0, 6.3, NM)
mr = rng.uniform(1.2, 3.2, NM); mop = rng.uniform(0.18, 0.5, NM)

def blob(r):
    R = int(r * 3) + 1
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    return np.exp(-(x * x + y * y) / (2 * r * r)).astype(np.float32)
MBLOB = [blob(r) for r in mr]

# ---------------- glints ----------------
def flare(img, cx, cy, size, k, color, rays=True):
    if k <= 0.01: return
    R = int(size * 2.4)
    y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
    a = np.exp(-(x * x + y * y) / (2 * (size * 0.5) ** 2)) * 0.6
    if rays:
        a = a + (np.exp(-(y * y) / 2.5) * np.exp(-np.abs(x) / (size * 0.6)) +
                 np.exp(-(x * x) / 2.5) * np.exp(-np.abs(y) / (size * 0.6))) * 0.85
    tint(img, color, np.clip(a * k, 0, 0.95).astype(np.float32), int(cx) - R, int(cy) - R)

def twinkle(t, seed, sp=1.0):
    return 0.5 + 0.5 * math.sin(t * 2 * math.pi * 0.42 * sp + seed) ** 3

WARM = (255, 238, 196)
GLOW = (255, 214, 140)

def shine(col, a, t, t0, t1):
    p = seg(t, t0, t1)
    if p <= 0 or p >= 1: return col
    h, w = a.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    pos = -300 + (w + 600) * io_cubic(p)
    band = np.exp(-((x + y * 0.5 - pos) ** 2) / (2 * 60 ** 2))[..., None] * 0.7
    return col + (255 - col) * band * np.minimum(a, 1)[..., None]

def put(img, L, k, rise=0.0, col=None, alpha_mul=None):
    if k <= 0: return
    a = L['a'] * k if alpha_mul is None else L['a'] * k * alpha_mul
    over(img, L['col'] if col is None else col, a, L['x'], L['y'] + int(round(rise)))

def wipe(L, p, feather=0.22):
    """soft left->right reveal mask"""
    w = L['a'].shape[1]
    x = np.arange(w, dtype=np.float32) / w
    edge = -feather + (1 + 2 * feather) * p
    return np.clip((edge - x) / feather + 0.5, 0, 1)[None, :]

# ---------------- flames ----------------
FL_SEED = [rng.uniform(0, 50, 6) for _ in range(4)]
T_LIGHT = [1.9, 2.65, 3.4, 4.15]

def noise(t, s, i):
    return (math.sin(t * 9.1 + s[i]) * 0.5 + math.sin(t * 15.7 + s[i + 1]) * 0.3 + math.sin(t * 23.3 + s[i + 2]) * 0.2)

def flame(img, i, t):
    q = seg(t, T_LIGHT[i], T_LIGHT[i] + 0.7)
    if q <= 0: return 0.0
    L = cand_flame[i]
    g = o_back(q, 1.2)
    s = FL_SEED[i]
    n1, n2, n3 = noise(t, s, 0), noise(t * 1.3, s, 3), noise(t * 0.8, s, 1)
    sy = max(0.02, g * (1 + 0.11 * n1))
    sx = max(0.02, min(1.0, g * 1.2) * (1 - 0.06 * n1))
    shear = 0.16 * n2 + 0.05 * n3
    h, w = L['a'].shape
    pad = 14
    a = np.pad(L['a'], pad); col = np.pad(L['col'], ((pad, pad), (pad, pad), (0, 0)), mode='edge')
    by, bx = h + pad - 2, w / 2 + pad + 2          # wick: bottom centre of the flame drop
    Y, X = np.mgrid[0:a.shape[0], 0:a.shape[1]].astype(np.float32)
    up = (by - Y)
    sy_ = by - up / sy
    sx_ = bx + ((X - bx) - shear * np.clip(up, 0, None) * (up / (h + 1))) / sx
    aw = nd.map_coordinates(a, [sy_, sx_], order=1, cval=0)
    # flame body: brighter, warmer core
    core = np.clip(aw * 1.3 - 0.3, 0, 1)
    cw = np.stack([nd.map_coordinates(col[..., c], [sy_, sx_], order=1, mode='nearest') for c in range(3)], -1)
    hh = h * sy
    core = np.exp(-((X - bx) / (w * 0.2 * sx + 1)) ** 2 - ((Y - (by - hh * 0.32)) / (hh * 0.24 + 1)) ** 2)
    cw = cw + (np.array([222, 138, 34], np.float32) - cw) * 0.45
    cw = cw + (np.array([255, 228, 150], np.float32) - cw) * (core[..., None] * 0.85)
    over(img, cw, aw, L['x'] - pad, L['y'] - pad)
    return min(1.0, q * 1.5) * (0.85 + 0.15 * n1)

# ---------------- timeline ----------------
T_LASKA = (4.7, 5.0)        # line starts
T_LASKA_OUT = (8.9, 9.6)
T_CH = (9.7, 9.95, 11.0, 11.25)


def frame(t):
    # background
    lit = [seg(t, tl, tl + 0.7) for tl in T_LIGHT]
    warmth = sum(lit) / 4
    f = light_field(t)
    img = PAPER * (1 + 0.022 * f[..., None])
    img += (np.array([255, 236, 205], np.float32) - img) * (0.04 + 0.05 * warmth) * ((f[..., None] + 1.5) / 3)

    # candle-light on the paper (left column), flickering
    for i, d in enumerate(CAND_D):
        if lit[i] <= 0: continue
        fl = 0.85 + 0.15 * noise(t * 1.1, FL_SEED[i], 2)
        g = np.exp(-(d / (170 * S)) ** 2) * 0.2 * lit[i] * fl
        img += (np.array(GLOW, np.float32) - img) * g[..., None]

    # motes
    for k in range(NM):
        a = MBLOB[k] * mop[k] * (0.3 + 0.7 * twinkle(t, mph[k], 1.6)) * (0.35 + 0.65 * warmth) * min(1, t / 1.5)
        x = (mx[k] + msw[k] * math.sin(t * 0.5 + mph[k])) % W
        y = (my0[k] - mspd[k] * t) % H
        R = a.shape[0] // 2
        tint(img, (214, 170, 92), a, int(x) - R, int(y) - R)

    # crown + rule: rule grows from the centre, crown settles
    p = o_cubic(seg(t, 0.3, 1.5))
    if p > 0:
        w = crown['a'].shape[1]
        m = (np.abs(np.arange(w) - w / 2) <= w / 2 * p).astype(np.float32)[None]
        cm = np.ones_like(crown['a']); cm[int(150 * S):, :] = m   # only the rule rows are wiped
        col = shine(crown['col'], crown['a'], t, 4.6, 5.6)
        put(img, crown, o_cubic(seg(t, 0.4, 1.4)), rise=20 * (1 - p), col=col, alpha_mul=cm)
    put(img, header, o_cubic(seg(t, 0.8, 1.8)), rise=26 * (1 - o_cubic(seg(t, 0.8, 1.8))))
    qb = o_cubic(seg(t, 1.2, 1.9))
    put(img, badge, qb, col=shine(badge['col'], badge['a'], t, 4.35, 5.1))

    # candles
    for i in range(4):
        q = o_cubic(seg(t, 1.0 + 0.12 * i, 1.7 + 0.12 * i))
        put(img, cand_body[i], q, rise=18 * (1 - q))
    for i in range(4):
        k = flame(img, i, t)
        sp = seg(t, T_LIGHT[i] - 0.1, T_LIGHT[i] + 0.35)
        if 0 < sp < 1:   # ignition spark
            cx, cy = CAND_C[i]
            flare(img, cx, cy + 12 * S, 34 * S, math.sin(math.pi * sp) * 0.9, WARM)
        if k > 0:
            cx, cy = CAND_C[i]
            flare(img, cx, cy - 4 * S, 46 * S, k * 0.32, GLOW, rays=False)

    # stars: twinkle like a night sky
    for L, sd, t0 in ((starA, 0.0, 0.2), (starB, 2.2, 0.5)):
        q = o_cubic(seg(t, t0, t0 + 1.2))
        tw = twinkle(t, sd)
        boost = 0.5 * seg(t, 11.0, 11.8) * (1 - 0.6 * seg(t, 13.5, 15))   # choir moment
        col = L['col'] + (np.array([255, 228, 160], np.float32) - L['col']) * (0.15 + 0.45 * tw)
        put(img, L, q, col=col)
        cx = L['x'] + L['a'].shape[1] / 2; cy = L['y'] + L['a'].shape[0] / 2
        flare(img, cx, cy, 52 * S * (1 + boost * 0.6), q * (0.15 + 0.6 * tw + boost), WARM)

    # 'Láska ako dar' + name
    out = o_cubic(seg(t, *T_LASKA_OUT))
    for j, L in enumerate(laska):
        t0 = (T_LASKA[0], T_LASKA[1], 5.9, 6.05)[j]
        p = io_cubic(seg(t, t0, t0 + (1.3 if j < 2 else 0.7)))
        if p <= 0 or out >= 1: continue
        m = wipe(L, p) if j < 2 else 1.0
        col = shine(L['col'], L['a'], t, 7.0 + 0.12 * j, 8.1) if j < 2 else L['col']
        put(img, L, (1 - out) * (1 if j < 2 else o_cubic(p)), rise=-30 * out + (16 * (1 - o_cubic(p)) if j >= 2 else 0), col=col, alpha_mul=m)

    # footer
    put(img, date, o_cubic(seg(t, 6.3, 7.0)), rise=20 * (1 - o_cubic(seg(t, 6.3, 7.0))))
    qd = o_cubic(seg(t, 6.5, 7.3))
    if qd > 0:
        h = divider['a'].shape[0]
        m = (np.abs(np.arange(h) - h / 2) <= h / 2 * qd).astype(np.float32)[:, None]
        put(img, divider, 1, alpha_mul=m)
    put(img, logo, o_cubic(seg(t, 6.7, 7.4)), rise=20 * (1 - o_cubic(seg(t, 6.7, 7.4))))

    # 'Slávnostné bohoslužby' ... pause ... 'so speváckym zborom' (with its own light)
    gq = seg(t, T_CH[2] - 0.2, T_CH[2] + 1.4)
    if gq > 0:
        pulse = 0.85 + 0.15 * math.sin(t * 1.6)
        for G, L in zip(CH_GLOW, choir[2:]):
            r = (G.shape[0] - L['a'].shape[0]) // 2
            tint(img, (238, 196, 112), np.clip(G * 0.55 * o_cubic(gq) * pulse, 0, 1), L['x'] - r, L['y'] - r)
        # a soft bloom of light behind the line
        cy = (choir[2]['y'] + choir[3]['y'] + choir[3]['a'].shape[0]) / 2
        bl = np.exp(-(((xx - W / 2) / (520 * S)) ** 2 + ((yy - cy) / (260 * S)) ** 2))
        img += (np.array([255, 246, 225], np.float32) - img) * (bl * 0.35 * o_cubic(gq) * pulse)[..., None]
    for j, L in enumerate(choir):
        t0 = T_CH[j]
        p = io_cubic(seg(t, t0, t0 + (1.3 if j < 2 else 1.1)))
        if p <= 0: continue
        col = shine(L['col'], L['a'], t, 12.4 + 0.15 * j, 13.6)
        put(img, L, 1.0 if j < 2 else o_cubic(p), rise=(0 if j < 2 else 22 * (1 - o_cubic(p))),
            col=col, alpha_mul=wipe(L, p) if j < 2 else None)

    # gentle vignette of warmth at the edges
    return np.clip(img, 0, 255).astype(np.uint8)


def finish(rgb, t):
    """slow push-in + downsample to 1080x1920"""
    z = 1 + 0.075 * io_cubic(seg(t, 0, DUR))
    k = (W / OW) / z
    cx, cy = W / 2, H * 0.47
    data = (k, 0, cx - k * OW / 2, 0, k, cy - k * OH / 2)
    return np.asarray(Image.fromarray(rgb).transform((OW, OH), Image.AFFINE, data, Image.BICUBIC))


def render(i):
    t = i / FPS
    return finish(frame(t), t).tobytes()


if __name__ == '__main__':
    if '--stills' in sys.argv:
        ts = [float(x) for x in sys.argv[sys.argv.index('--stills') + 1:]] or [0.5, 2.2, 4.4, 6.0, 8.0, 9.4, 10.6, 11.8, 14.9]
        ims = [Image.fromarray(finish(frame(t), t)) for t in ts]
        sheet = Image.new('RGB', (360 * len(ims), 640))
        for i, im in enumerate(ims):
            sheet.paste(im.resize((360, 640)), (i * 360, 0))
        sheet.save('contact.png')
        for t, im in zip(ts, ims): im.save(f'still_{t:05.2f}.png')
        sys.exit()
    from multiprocessing import Pool
    n = int(DUR * FPS)
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{OW}x{OH}', '-r', str(FPS), '-i', '-',
                           '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-shortest',
                           '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                           '-profile:v', 'high', '-movflags', '+faststart', '-c:a', 'aac', OUT],
                          stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for b in pool.imap(render, range(n), chunksize=4):
            ff.stdin.write(b)
    ff.stdin.close(); ff.wait()
    print('done', OUT)
