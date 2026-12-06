import json, time
from ultralytics import YOLO, YOLOE
res = {}
for tag, data in [("A_gt", "ds_gt.yaml"), ("B_prelabel", "ds_pre.yaml")]:
    m = YOLO("yolo26s.pt"); t0 = time.time()
    m.train(data=data, epochs=20, imgsz=640, batch=16, device="cpu", seed=0, close_mosaic=5, patience=30,
            project="runs_pre", name=tag, exist_ok=True, workers=0, plots=False, verbose=False)
    tt = time.time() - t0
    b = YOLO(f"runs_pre/{tag}/weights/best.pt")
    r = b.val(data="ds_gt.yaml", imgsz=640, device="cpu", verbose=False, plots=False)
    res[tag] = dict(map50=float(r.box.map50), map=float(r.box.map), P=float(r.box.mp), R=float(r.box.mr), train_s=tt)
    print(tag, res[tag], flush=True)
# 참고 기준선: 파인튜닝 없는 COCO 사전학습 yolo26s, 제로샷 YOLOE-26s(80개 클래스 텍스트 프롬프트)
r = YOLO("yolo26s.pt").val(data="ds_gt.yaml", imgsz=640, device="cpu", verbose=False, plots=False)
res["ref_yolo26s_pretrained"] = dict(map50=float(r.box.map50), map=float(r.box.map), P=float(r.box.mp), R=float(r.box.mr))
json.dump(res, open("prelabel_train.json","w"), indent=1); print(res)
