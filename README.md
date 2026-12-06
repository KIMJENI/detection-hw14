# 14주차 객체 검출 과제 — 재현 저장소

YOLO26s 와 RT-DETR-l 을 `coco8` 에서 같은 조건(분할·imgsz 640·seed 0·20 에폭)으로 파인튜닝해 비교하고,
YOLOE-26s 사전 라벨링 실험과 오류 분석을 한 결과물이다. 보고서의 모든 수치는 `results/` 의 파일에서 나온다.

## 구성

```
notebooks/   14주차_객체검출_실습_2026.ipynb   Colab T4 실행본 (출력 포함, TODO 1~15)
scripts/     val_coco.py      best.pt 재검증 + COCO JSON 저장
             coco_eval.py     pycocotools 로 AP·AP_S/M/L 계산 (GT JSON 생성 포함)
             bench.py         지연 벤치마크 (워밍업 5 → 50회, 중앙값·p95)
             prelabel.py      YOLOE-26s 사전 라벨링 + 검수 작업 집계 (ds_gt / ds_pre 생성)
             train_pre.py     A(정답)·B(사전 라벨) 학습·평가
             light_review.py  C(가벼운 검수) 라벨 생성·학습·평가
             errs.py          혼동 행렬 집계 + 실패 사례 목록
weights/     yolo26s_coco8_best.pt / _fp16.onnx, rtdetr_l_coco8_best.pt   (과제 1, Colab T4)
             prelabel_{A_gt,B_prelabel,C_light}_last.pt                  (과제 2, CPU)
results/     table1_comparison.csv, table2_prelabel.csv                   보고서 표
             coco_stats.json, latency_cpu.json, prelabel_*.json, errors.json
             logs/  학습 results.csv · args.yaml        figures/  혼동 행렬 · 실패 사례
```

가중치는 Git LFS 로 관리한다(`.gitattributes`). `git lfs install` 후 push 한다.

## 재현 순서

```bash
pip install -r requirements.txt
yolo settings datasets_dir=$(pwd)/datasets       # coco8 이 ./datasets/coco8 에 받아지도록

# 과제 1 — 학습은 노트북 ④·⑤-1 셀 (Colab T4). 학습된 가중치를 runs/ 에 두고:
mkdir -p runs/detect/runs/{y26s_exp1,rtdetr_l_exp1}/weights
cp weights/yolo26s_coco8_best.pt   runs/detect/runs/y26s_exp1/weights/best.pt
cp weights/yolo26s_coco8_best_fp16.onnx runs/detect/runs/y26s_exp1/weights/best.onnx
cp weights/rtdetr_l_coco8_best.pt  runs/detect/runs/rtdetr_l_exp1/weights/best.pt
python scripts/val_coco.py && python scripts/coco_eval.py && python scripts/bench.py

# 과제 2
python scripts/prelabel.py && python scripts/train_pre.py && python scripts/light_review.py

# 과제 3
python scripts/errs.py
```

## 통제 변수와 알려진 차이

| 항목 | YOLO26s | RT-DETR-l |
| --- | --- | --- |
| data / split | coco8 train 4 · val 4 | 같음 |
| imgsz · seed · epochs | 640 · 0 · 20 | 같음 |
| optimizer | auto → AdamW lr 1.19e-4 | 같음 |
| batch | 16 | 8 |
| 실제 옵티마이저 업데이트 (nbs=64 누적) | 5 회 | 2 회 |
| close_mosaic | 5 | 10 |

## 측정 환경

- 학습·T4 추론 시간: Colab Tesla T4, ultralytics 8.4.228, torch 2.14.1+cu130
- 재검증·CPU 지연·과제 2 학습: Intel Xeon 2 코어 CPU, ultralytics 8.4.228, torch 2.15.0
- CPU 학습은 GPU 학습과 비트 단위로 같지 않다. 과제 2 의 A/B/C 는 같은 CPU 에서 돌려 서로만 비교한다.

## 알려진 문제

- 노트북 ⑥ 의 `prelabels/bus.txt` 는 모든 클래스가 0 으로 저장된다. Grounding DINO 라벨이 "a person" 형태라
  `name2id` 조회가 실패하기 때문이다. `str(l).removeprefix("a ").strip()` 으로 정규화하고 미등록 이름은 건너뛴다.
- 노트북 ⑦ 의 지연표는 사전학습 가중치(yolo26s.pt, yolo11s.pt)를 측정했다. 파인튜닝 가중치 측정은 `scripts/bench.py`.
