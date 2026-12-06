import time, json, numpy as np, torch
from ultralytics import YOLO, RTDETR
W = "runs/detect/runs"
from ultralytics.utils.downloads import safe_download
pass
src = '/usr/local/lib/python3.13/site-packages/ultralytics/assets/bus.jpg'
torch.set_num_threads(2)
def latency(model, source, n=50, **kw):
    for _ in range(5): model.predict(source, verbose=False, device="cpu", imgsz=640, **kw)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); model.predict(source, verbose=False, device="cpu", imgsz=640, **kw); ts.append(time.perf_counter()-t0)
    ts = np.array(ts)*1e3
    return float(np.median(ts)), float(np.percentile(ts, 95))
out = {}
for name, mk, kw in [("YOLO26s ft (NMS)", lambda: YOLO(f"{W}/y26s_exp1/weights/best.pt"), {}),
                     ("YOLO26s ft (nms=False)", lambda: YOLO(f"{W}/y26s_exp1/weights/best.pt"), dict(nms=False)),
                     ("YOLO26s ft ONNX FP16", lambda: YOLO(f"{W}/y26s_exp1/weights/best.onnx", task="detect"), {}),
                     ("RT-DETR-l ft", lambda: RTDETR(f"{W}/rtdetr_l_exp1/weights/best.pt"), {})]:
    try:
        med, p95 = latency(mk(), src, **kw); out[name] = (med, p95); print(name, round(med,1), round(p95,1), flush=True)
    except Exception as e:
        print(name, "ERR", e)
json.dump(out, open("latency_cpu.json","w"), indent=1)
