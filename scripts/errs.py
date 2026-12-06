import json, numpy as np, collections
gt=json.load(open("gt_val.json")); names=__import__("yaml").safe_load(open("ds_gt.yaml"))["names"]
nm=lambda c: names[c-1]
def iou(a,b):
    ax2,ay2,bx2,by2=a[0]+a[2],a[1]+a[3],b[0]+b[2],b[1]+b[3]
    iw=max(0,min(ax2,bx2)-max(a[0],b[0])); ih=max(0,min(ay2,by2)-max(a[1],b[1])); i=iw*ih
    return i/(a[2]*a[3]+b[2]*b[3]-i)
out={}
for name in ["YOLO26s","RT-DETR-l"]:
    P=[d for d in json.load(open(f"val/{name}/predictions.json")) if d["score"]>=0.25]
    cm=collections.Counter(); rows=[]
    for img in gt["images"]:
        G=[a for a in gt["annotations"] if a["image_id"]==img["id"]]; D=sorted([d for d in P if d["image_id"]==img["id"]],key=lambda d:-d["score"])
        used=set(); gm={}
        for d in D:
            c=[(iou(d["bbox"],g["bbox"]),k) for k,g in enumerate(G) if k not in used]
            if c and max(c)[0]>=0.45:
                v,k=max(c); used.add(k); gm[k]=(d,v); cm[(nm(G[k]["category_id"]),nm(d["category_id"]))]+=1
            else:
                cm[("background",nm(d["category_id"]))]+=1; rows.append(("FP",img["id"],nm(d["category_id"]),round(d["score"],2),[round(x) for x in d["bbox"]]))
        for k,g in enumerate(G):
            sz=round(g["area"]**.5,1)
            if k not in gm: cm[(nm(g["category_id"]),"background")]+=1; rows.append(("FN",img["id"],nm(g["category_id"]),sz,[round(x) for x in g["bbox"]]))
            else:
                d,v=gm[k]
                if d["category_id"]!=g["category_id"]: rows.append(("CLS",img["id"],nm(g["category_id"])+"->"+nm(d["category_id"]),round(d["score"],2),round(v,2)))
                elif v<0.75: rows.append(("LOC",img["id"],nm(g["category_id"]),sz,round(v,2)))
    out[name]=dict(cm={f"{a}|{b}":n for (a,b),n in cm.items()},errors=rows)
    print("==",name); [print(" ",k,v) for k,v in sorted(cm.items())]; [print(" ",r) for r in rows]
json.dump(out,open("errors.json","w"),indent=1)
