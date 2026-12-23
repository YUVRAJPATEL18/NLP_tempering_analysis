"""Rank native-resolution regions for an explicitly partial U-Net scan."""
from functools import lru_cache
from pathlib import Path
import numpy as np

BLOCK = 16
WEIGHTS = Path(__file__).resolve().parents[2] / "private-model" / "region.npz"

def features(image):
    # One sample per 2x2 cell. Keep temporary arrays bounded for large scans.
    h, w = image.height // BLOCK, image.width // BLOCK
    rows = []
    for start in range(0, h, 32):
        strip = image.crop((0, start * BLOCK, w * BLOCK, min(h, start + 32) * BLOCK))
        rgb = np.asarray(strip.convert("RGB"), dtype=np.int16)
        gray = (rgb[..., 0] + 2*rgb[..., 1] + rgb[..., 2]) // 4
        chroma = rgb[..., 0] - rgb[..., 2]
        stats = []
        def blocks(a):
            return a.reshape(-1, 8, w, 8).transpose(0, 2, 1, 3).reshape(-1, w, 64)
        g = blocks(gray[::2, ::2])
        stats.extend([g.mean(2), g.std(2), (g == 255).mean(2), (g == 0).mean(2)])
        for channel in (gray, chroma):
            a, b = channel[::2, ::2], channel[::2, 1::2]
            c, d = channel[1::2, ::2], channel[1::2, 1::2]
            for values in (a-b, a-b-c+d):
                z = blocks(np.abs(values))
                stats.extend([z.mean(2), z.std(2), z.max(2), (z == 0).mean(2),
                              (z <= 2).mean(2), (z <= 8).mean(2)])
        rows.append(np.stack(stats, axis=2).astype(np.float32))
    x = np.concatenate(rows)
    # Contrast each block against its surrounding 9x9 neighborhood.
    integral = np.pad(x, ((4,4),(4,4),(0,0)), mode="edge").cumsum(0,dtype=np.float64).cumsum(1)
    integral = np.pad(integral, ((1,0),(1,0),(0,0)))
    avg = (integral[9:,9:] - integral[:-9,9:] - integral[9:,:-9] + integral[:-9,:-9])/81
    return np.concatenate([x, x-avg, (x+0.01)/(avg+0.01)],axis=2).astype(np.float32)

@lru_cache(maxsize=1)
def forest():
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return tuple(f[k] for k in ("feature","threshold","left","right","value"))

def center(image):
    if min(image.size) < BLOCK:
        return image.width//2, image.height//2
    f = features(image)
    x = f.reshape(-1, f.shape[-1])
    feature, threshold, left, right, value = forest()
    scores = np.zeros(len(x))
    rows = np.arange(len(x))
    for i in range(len(feature)):
        n = np.zeros(len(x), dtype=np.int32)
        for _ in range(4):
            n = np.where(x[rows,feature[i,n]] <= threshold[i,n], left[i,n], right[i,n])
        scores += value[i,n]
    y, x0 = np.unravel_index(scores.argmax(), f.shape[:2])
    return int(x0*BLOCK+BLOCK//2), int(y*BLOCK+BLOCK//2)
