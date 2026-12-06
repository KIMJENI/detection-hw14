import os, glob, json, shutil, numpy as np, yaml
from ultralytics import YOLOE
from ultralytics.utils.metrics import box_iou
import torch
D = "datasets/coco8"
names = yaml.safe_load(open(os.path.join(os.path.dirname(__import__('ultralytics').__file__), "cfg/datasets/coco8.yaml")))["names"]
names = [names[i] for i in range(80)]
ye = YOLOE("yoloe-26s-seg.pt"); ye.set_classes(names, ye.get_text_pe(names))
CONF = 0.25
def read(p):
    if not os.path.exists(p): return np.zeros((0,5))
    a = np.loadtxt(p, ndmin=2); return a
def xywhn2xyxy(a):
    return np.stack([a[:,1]-a[:,3]/2, a[:,2]-a[:,4]/2, a[:,1]+a[:,3]/2, a[:,2]+a[:,4]/2],1)
stats = dict(gt=0, pred=0, accept=0, adjust=0, relabel=0, delete=0, add=0); per = []
for split in ["train", "val"]:
    for ds in ["ds_gt", "ds_pre"]:
        os.makedirs(f"{ds}/images/{split}", exist_ok=True); os.makedirs(f"{ds}/labels/{split}", exist_ok=True)
    for p in sorted(glob.glob(f"{D}/images/{split}/*.jpg")):
        stem = os.path.basename(p)[:-4]
        for ds in ["ds_gt", "ds_pre"]:
            dst = f"{ds}/images/{split}/{stem}.jpg"
            if not os.path.exists(dst): os.symlink(p, dst)
        shutil.copy(f"{D}/labels/{split}/{stem}.txt", f"ds_gt/labels/{split}/{stem}.txt")
        r = ye.predict(p, conf=CONF, imgsz=640, device="cpu", verbose=False)[0]
        pr = np.concatenate([r.boxes.cls.numpy()[:,None], r.boxes.xywhn.numpy()], 1) if len(r.boxes) else np.zeros((0,5))
        conf = r.boxes.conf.numpy()
        # 학습셋만 사전 라벨로 교체, 검증셋은 항상 정답 라벨
        lab = pr if split == "train" else read(f"{D}/labels/{split}/{stem}.txt")
        with open(f"ds_pre/labels/{split}/{stem}.txt", "w") as f:
            for row in lab: f.write(f"{int(row[0])} {row[1]:.6f} {row[2]:.6f} {row[3]:.6f} {row[4]:.6f}\n")
        if split != "train": continue
        gt = read(f"{D}/labels/{split}/{stem}.txt")
        iou = box_iou(torch.tensor(xywhn2xyxy(pr)), torch.tensor(xywhn2xyxy(gt))).numpy() if len(pr) and len(gt) else np.zeros((len(pr), len(gt)))
        used_g = set(); acts = []
        for i in np.argsort(-conf):
            cand = [(iou[i,j], j) for j in range(len(gt)) if j not in used_g]
            if not cand or max(cand)[0] < 0.5: acts.append(("delete", names[int(pr[i,0])], float(conf[i]))); continue
            v, j = max(cand); used_g.add(j)
            same = int(pr[i,0]) == int(gt[j,0])
            k = "accept" if same and v >= 0.75 else ("adjust" if same else "relabel")
            acts.append((k, names[int(pr[i,0])] + ("" if same else "->" + names[int(gt[j,0])]), round(float(v),3)))
        for j in range(len(gt)):
            if j not in used_g: acts.append(("add", names[int(gt[j,0])], None))
        stats["gt"] += len(gt); stats["pred"] += len(pr)
        for a in acts: stats[a[0]] += 1
        per.append(dict(image=stem, n_gt=len(gt), n_pred=len(pr), actions=acts))
for ds in ["ds_gt", "ds_pre"]:
    yaml.safe_dump(dict(path=os.path.abspath(ds), train="images/train", val="images/val", names={i:n for i,n in enumerate(names)}), open(f"{ds}.yaml","w"), allow_unicode=True)
touched = stats["adjust"] + stats["relabel"] + stats["delete"] + stats["add"]
stats["touched"] = touched; stats["review_ratio_vs_final"] = touched / stats["gt"]
stats["accept_rate_of_pred"] = stats["accept"] / max(stats["pred"],1)
json.dump(dict(stats=stats, per_image=per, conf=CONF), open("prelabel_stats.json","w"), indent=1, ensure_ascii=False)
print(json.dumps(stats, indent=1)); [print(x) for x in per]
