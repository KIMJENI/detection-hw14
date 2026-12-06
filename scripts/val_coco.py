import sys, json
from ultralytics import YOLO, RTDETR
W = "runs/detect/runs"
for name, cls, path in [("YOLO26s", YOLO, f"{W}/y26s_exp1/weights/best.pt"),
                        ("RT-DETR-l", RTDETR, f"{W}/rtdetr_l_exp1/weights/best.pt")]:
    m = cls(path)
    n = sum(p.numel() for p in m.model.parameters())
    r = m.val(data="coco8.yaml", imgsz=640, batch=4, device="cpu", save_json=True, plots=True,
              project="val", name=name, exist_ok=True, conf=0.001)
    print("RESULT", name, n, r.box.map50, r.box.map, r.save_dir)
