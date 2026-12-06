# C: "가벼운 검수" — 오검출 삭제 + 매칭된 박스만 정답 좌표로 보정, 누락 객체는 추가하지 않음
import os, glob, json, time, numpy as np, torch, shutil, yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
D="datasets/coco8"
def rd(p): return np.loadtxt(p, ndmin=2) if os.path.exists(p) and os.path.getsize(p) else np.zeros((0,5))
def xyxy(a): return np.stack([a[:,1]-a[:,3]/2,a[:,2]-a[:,4]/2,a[:,1]+a[:,3]/2,a[:,2]+a[:,4]/2],1)
shutil.copytree("ds_pre","ds_light",symlinks=True,dirs_exist_ok=True)
n=0
for p in glob.glob("ds_pre/labels/train/*.txt"):
    s=os.path.basename(p); pr=rd(p); gt=rd(f"{D}/labels/train/{s}")
    keep=[]
    if len(pr) and len(gt):
        iou=box_iou(torch.tensor(xyxy(pr)),torch.tensor(xyxy(gt))).numpy(); used=set()
        for i in range(len(pr)):
            c=[(iou[i,j],j) for j in range(len(gt)) if j not in used]
            if c and max(c)[0]>=0.5: used.add(max(c)[1]); keep.append(max(c)[1])
    with open(f"ds_light/labels/train/{s}","w") as f:
        for j in keep: r=gt[j]; f.write(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n")
    n+=len(keep)
print("light-review boxes", n)
y=yaml.safe_load(open("ds_pre.yaml")); y["path"]=os.path.abspath("ds_light"); yaml.safe_dump(y,open("ds_light.yaml","w"),allow_unicode=True)
res=json.load(open("prelabel_train.json")); t0=time.time()
YOLO("yolo26s.pt").train(data="ds_light.yaml",epochs=20,imgsz=640,batch=16,device="cpu",seed=0,close_mosaic=5,patience=30,
    project="runs_pre",name="C_light",exist_ok=True,workers=0,plots=False,verbose=False)
tt=time.time()-t0; d={"train_s":tt,"n_boxes":n}
for w,k in [("best",""),("last","last_")]:
    r=YOLO(f"runs_pre/C_light/weights/{w}.pt").val(data="ds_gt.yaml",imgsz=640,device="cpu",verbose=False,plots=False)
    d[k+"map50"]=float(r.box.map50); d[k+"map"]=float(r.box.map); d[k+"P"]=float(r.box.mp); d[k+"R"]=float(r.box.mr)
res["C_light"]=d; json.dump(res,open("prelabel_train.json","w"),indent=1); print("C_light",d)
