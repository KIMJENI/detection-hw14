import json, glob, os, numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics.data.converter import coco80_to_coco91_class
D = "datasets/coco8"
m91 = coco80_to_coco91_class()
imgs, anns = [], []
aid = 1
sizes = []
for p in sorted(glob.glob(f"{D}/images/val/*.jpg")):
    stem = os.path.splitext(os.path.basename(p))[0]; iid = int(stem)
    W, H = Image.open(p).size
    imgs.append(dict(id=iid, file_name=os.path.basename(p), width=W, height=H))
    for line in open(f"{D}/labels/val/{stem}.txt"):
        c, cx, cy, w, h = map(float, line.split())
        bw, bh = w*W, h*H
        anns.append(dict(id=aid, image_id=iid, category_id=int(c)+1, bbox=[cx*W-bw/2, cy*H-bh/2, bw, bh],
                         area=bw*bh, iscrowd=0)); aid += 1
        sizes.append((stem, int(c), bw*bh))
cats = [dict(id=i) for i in range(1,81)]
gt = dict(images=imgs, annotations=anns, categories=cats)
json.dump(gt, open("gt_val.json", "w"))
a = np.array([s[2] for s in sizes])
print("GT instances", len(a), "small(<32^2)", (a < 32**2).sum(), "medium", ((a >= 32**2) & (a < 96**2)).sum(), "large", (a >= 96**2).sum())
for s in sizes: print(s, round(s[2]**0.5,1))
out = {}
for name in ["YOLO26s", "RT-DETR-l"]:
    cg = COCO("gt_val.json"); cd = cg.loadRes(f"val/{name}/predictions.json")
    E = COCOeval(cg, cd, "bbox"); E.evaluate(); E.accumulate(); E.summarize()
    out[name] = dict(zip(["AP","AP50","AP75","AP_S","AP_M","AP_L","AR1","AR10","AR100","AR_S","AR_M","AR_L"], map(float, E.stats)))
json.dump(out, open("coco_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
