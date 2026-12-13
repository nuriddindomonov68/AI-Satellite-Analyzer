"""Metrics helpers without a pandas dependency."""
from __future__ import annotations
import csv, io
from typing import Optional, Sequence
import numpy as np

def detection_dataframe(records: Sequence[dict]) -> list[dict]:
    rows=[]
    for r in records:
        x0,y0,x1,y1=r.get("bbox_px",(float("nan"),)*4)
        rows.append({"label":r["label"],"confidence":r.get("confidence",float("nan")),
                     "x_min":x0,"y_min":y0,"x_max":x1,"y_max":y1})
    return rows

def rows_to_csv(rows: Sequence[dict], columns: Sequence[str] | None=None) -> str:
    if columns is None:
        columns=list(rows[0].keys()) if rows else ["label","confidence","x_min","y_min","x_max","y_max"]
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(columns),extrasaction="ignore")
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue()

def detection_summary(records: Sequence[dict]) -> list[dict]:
    groups={}
    for r in records: groups.setdefault(r["label"],[]).append(float(r.get("confidence",0.0)))
    out=[]
    for label,vals in groups.items():
        out.append({"label":label,"count":len(vals),"mean_confidence":sum(vals)/len(vals),
                    "min_confidence":min(vals),"max_confidence":max(vals)})
    return sorted(out,key=lambda x:x["count"],reverse=True)

def class_area_table(mask: np.ndarray, class_names: Sequence[str],
                     pixel_area_m2: Optional[float]=None) -> list[dict]:
    counts=np.bincount(mask.ravel(),minlength=len(class_names))[:len(class_names)]
    total=max(int(mask.size),1); rows=[]
    for name,count in zip(class_names,counts):
        row={"class":name,"pixels":int(count),"percent":float(count)/total*100.0}
        if pixel_area_m2 is not None: row["area_m2"]=int(count)*pixel_area_m2
        rows.append(row)
    return rows

def confusion_matrix(pred: np.ndarray,target: np.ndarray,n_classes: int)->np.ndarray:
    if pred.shape!=target.shape: raise ValueError("pred and target must have the same shape.")
    idx=target.astype(np.int64).ravel()*n_classes+pred.astype(np.int64).ravel()
    return np.bincount(idx,minlength=n_classes**2).reshape(n_classes,n_classes)
def pixel_accuracy(pred: np.ndarray,target: np.ndarray)->float:
    if pred.shape!=target.shape: raise ValueError("pred and target must have the same shape.")
    return float((pred==target).mean())
def iou_per_class(cm: np.ndarray)->np.ndarray:
    inter=np.diag(cm).astype(float); union=cm.sum(0)+cm.sum(1)-np.diag(cm)
    return np.where(union>0,inter/np.maximum(union,1),np.nan)
def mean_iou(cm: np.ndarray)->float: return float(np.nanmean(iou_per_class(cm)))
def dice_per_class(cm: np.ndarray)->np.ndarray:
    inter=np.diag(cm).astype(float); denom=cm.sum(0)+cm.sum(1)
    return np.where(denom>0,2*inter/np.maximum(denom,1),np.nan)
def format_duration(seconds: float)->str:
    return f"{seconds*1000:.0f} ms" if seconds<1 else f"{seconds:.2f} s"
