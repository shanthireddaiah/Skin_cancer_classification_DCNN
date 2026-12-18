import csv
import io
import json
import threading
from functools import lru_cache
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import settings
from .model_registry import models_summary
from ml.dataset import audit_dataset

plot_lock=threading.Lock()

def active_data_dir():
    prepared = settings.runtime / "dataset_prepared"
    if settings.data_dir == settings.root / "data" and (prepared / "split_manifest.json").is_file():
        return prepared
    return settings.data_dir

@lru_cache(maxsize=1)
def dataset_report():
    return audit_dataset(active_data_dir())

def historical_results():
    with (settings.root/"skin1.csv").open(newline="",encoding="utf-8-sig") as f:
        return [{"model":row["Model"],"accuracy_percent":float(row["Accuracy"])} for row in csv.DictReader(f)]

def experiments():
    out=[]
    for p in sorted((settings.runtime/"experiments").glob("*/metrics.json")):
        try:
            row=json.loads(p.read_text())
            if isinstance(row,dict) and "model_id" in row: out.append(row)
        except (ValueError,OSError): pass
    return out

def chart(kind):
    with plot_lock:
        fig, ax=plt.subplots(figsize=(8,3.5),layout="constrained")
        fig.patch.set_facecolor("#fff")
        ax.set_facecolor("#fff")
        for spine in ("top","right"): ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#c5d1da"); ax.spines["bottom"].set_color("#c5d1da")
        ax.grid(axis="y",color="#e6edf1",linewidth=.7); ax.set_axisbelow(True)
        if kind=="dataset":
            counts=dataset_report()["counts"]
            keys=list(counts)
            x=range(len(keys))
            ax.bar([i-.18 for i in x],[counts[k]["benign"] for k in keys],.36,label="Benign",color="#137f7b")
            ax.bar([i+.18 for i in x],[counts[k]["malignant"] for k in keys],.36,label="Malignant",color="#cb784b")
            ax.set_xticks(list(x),[k.title() for k in keys]); ax.set_ylabel("Images"); ax.legend(frameon=False)
        elif kind=="historical":
            rows=sorted(historical_results(),key=lambda r:r["accuracy_percent"])
            ax.grid(False); ax.barh([r["model"] for r in rows],[r["accuracy_percent"] for r in rows],color="#518b9e")
            ax.set_xlim(0,100); ax.set_xlabel("Recorded accuracy (%)")
            for i,r in enumerate(rows): ax.text(r["accuracy_percent"]+1,i,f'{r["accuracy_percent"]:.2f}%',va="center",fontsize=8)
        else:
            raise ValueError("Unknown chart.")
        buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=130,bbox_inches="tight"); plt.close(fig)
        return buf.getvalue()
