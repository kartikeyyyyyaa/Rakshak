import glob, os
import numpy as np
from PIL import Image, ImageFilter
SRC = "/home/claude/chen-yu-zheng/fn"
FLOOD = ["10169", "6287", "6598", "6629", "6630", "6279", "10165", "6344", "6333"]

def path(i):
    return glob.glob(f"{SRC}/*/Images/*/{i}.JPG")[0]

def masks(im, s=8):
    """Coarse water / tree / dry masks at 1/s resolution from colour + texture."""
    sm = im.resize((im.width // s, im.height // s), Image.BILINEAR)
    a = np.asarray(sm, np.float32) / 255
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / (mx + 1e-6)
    gray = np.asarray(sm.convert("L").filter(ImageFilter.FIND_EDGES), np.float32) / 255
    tex = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).filter(ImageFilter.BoxBlur(3)), np.float32) / 255
    brown = (r > g) & (g > b) & (r - b > 0.12) & (tex < 0.06) & (sat > 0.25)   # muddy flood water
    dark = (mx < 0.33) & (tex < 0.05) & (sat < 0.35)                            # dark still water
    tree = (g > r) & (g > b) & (mx < 0.45) & (tex > 0.07)
    water = brown | dark
    def clean(m, k=5):
        im_ = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MedianFilter(k))
        return np.asarray(im_) > 127
    return clean(water), clean(tree), sm
