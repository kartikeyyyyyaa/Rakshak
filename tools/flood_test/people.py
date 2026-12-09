"""Cut real people out of held-out VisDrone test frames with an instance-segmentation model."""
import json, os, sys
import numpy as np
from PIL import Image, ImageFilter

def cutouts(frames_dir, seg_weights="yolo26l-seg.pt", min_h=24, up=4):
    from ultralytics import YOLO
    seg = YOLO(seg_weights)
    idx = json.load(open(os.path.join(frames_dir, "index.json")))
    out = []
    for e in idx:
        im = Image.open(os.path.join(os.path.dirname(frames_dir), e["image"])).convert("RGB")
        W, H = im.size
        bx = e["boxes"]
        for i, b in enumerate(bx):
            x0, y0, x1, y1 = b[:4]
            w, h = x1 - x0, y1 - y0
            if h < min_h or w / h > 0.8:            # riders on bikes are wide: skip
                continue
            px, py = w * 0.35, h * 0.15
            cx0, cy0, cx1, cy1 = int(x0 - px), int(y0 - py), int(x1 + px), int(y1 + py)
            if cx0 < 0 or cy0 < 0 or cx1 > W or cy1 > H:
                continue
            # heavy overlap with another person = cut-out would carry part of them
            if any(j != i and (min(x1, o[2]) - max(x0, o[0])) * (min(y1, o[3]) - max(y0, o[1])) > 0.15 * w * h
                   and min(x1, o[2]) > max(x0, o[0]) and min(y1, o[3]) > max(y0, o[1]) for j, o in enumerate(bx)):
                continue
            crop = im.crop((cx0, cy0, cx1, cy1))
            big = crop.resize((crop.width * up, crop.height * up), Image.LANCZOS)
            r = seg.predict(big, imgsz=640, conf=0.25, classes=[0], retina_masks=True, verbose=False)[0]
            if r.masks is None or len(r.masks) == 0:
                continue
            # the instance whose box centre is nearest the crop centre
            cs = r.boxes.xyxy.cpu().numpy()
            cc = np.array([big.width / 2, big.height / 2])
            k = int(np.argmin([np.hypot((c[0] + c[2]) / 2 - cc[0], (c[1] + c[3]) / 2 - cc[1]) for c in cs]))
            m = r.masks.data[k].cpu().numpy()
            m = Image.fromarray((m * 255).astype(np.uint8)).resize(big.size)
            m = m.resize(crop.size, Image.LANCZOS)
            a = np.asarray(m, np.float32) / 255
            if a.sum() < 0.25 * w * h or a.sum() > 1.2 * w * h:     # implausible mask
                continue
            ys, xs = np.where(a > 0.5)
            bb = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            rgba = crop.convert("RGBA")
            rgba.putalpha(m.filter(ImageFilter.GaussianBlur(0.6)))
            out.append(dict(img=rgba.crop(bb), src=e["image"], box=b[:4], conf=float(r.boxes.conf[k])))
    return out

if __name__ == "__main__":
    bank = cutouts(sys.argv[1])
    os.makedirs("cutouts", exist_ok=True)
    meta = []
    for i, c in enumerate(bank):
        c["img"].save(f"cutouts/p{i:03d}.png")
        meta.append(dict(file=f"p{i:03d}.png", src=c["src"], box=c["box"], seg_conf=c["conf"], size=c["img"].size))
    json.dump(meta, open("cutouts/meta.json", "w"), indent=1)
    print(len(bank), "cutouts")
