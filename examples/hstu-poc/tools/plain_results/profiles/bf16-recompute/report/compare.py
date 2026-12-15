"""Compare actual released graph-node timings with the published full-recompute request SoL."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


CASES=[(m,h) for m in "SM" for h in (512,1024,2048)]
GROUPS={"attention":("attention",),"projections":("pre_attention_projection","post_attention_projection"),
        "embedding_head":("embedding","gather","head")}
COLORS={"attention":"#176983","projections":"#8566a3","embedding_head":"#849a68"}


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def key(r):return r["model"],int(r["H"])


def main(out):
    native={key(r):r for r in read(out/"request/summary.csv")}
    model={key(r):r for r in read(out/"model/cases.csv")}
    release={key(r):r for r in read(out/"release-check.csv")}
    ideal=read(out/"model/operations.csv")
    assert set(model)==set(native)==set(release)==set(CASES)
    rows=[]
    for k in CASES:
        m,h=k;g=native[k];s=model[k];r=release[k]
        assert r["binary_sha256"]==s["binary_sha256"] and abs(float(r["released_sol_us"])-float(s["sol_us"]))<1e-6
        stages=[a for a in ideal if key(a)==k]
        measured=float(g["fresh_plain_mean_us"])
        result=dict(model=m,H=h,layers=s["layers"],released_us=r["released_mean_us"],fresh_plain_us=measured,
                    sol_us=s["sol_us"],published_gap_us=s["gap_us"],measured_TFLOPs=r["measured_TFLOPs"],
                    sol_TFLOPs=r["sol_TFLOPs"],fresh_gap_us=measured-float(s["sol_us"]))
        for name,ph in GROUPS.items():
            ideal_us=sum(float(a["duration_us"]) for a in stages if a["phase"] in ph)
            native_us=sum(float(g[p+"_us"]) for p in ph)
            result[name+"_sol_us"]=ideal_us
            result[name+"_stock_us"]=native_us
            result[name+"_extra_us"]=native_us-ideal_us
        result["io_sol_us"]=sum(float(a["duration_us"]) for a in stages if a["phase"]=="io")
        assert abs(sum(result[n+"_sol_us"] for n in GROUPS)+result["io_sol_us"]-float(s["sol_us"]))<1e-6
        result["unassigned_wall_minus_model_us"]=result["fresh_gap_us"]-sum(result[n+"_extra_us"] for n in GROUPS)
        result["native_attention_mean_per_layer_us"]=result["attention_stock_us"]/int(s["layers"])
        result["sol_attention_mean_per_layer_us"]=result["attention_sol_us"]/int(s["layers"])
        result["attention_nominal_floor_us"]=s["owner_compute_floor_us"]
        result["owner_ctas"]=s["owner_ctas"];result["launched_ctas"]=s["launched_ctas"]
        result["profiled_request_host_us"]=g["profile_host_us"]
        rows.append(result)
    write(out/"breakdown.csv",rows)
    fig,axes=plt.subplots(2,2,figsize=(12.2,7.6),gridspec_kw={"height_ratios":[1.15,1]})
    fig.subplots_adjust(top=.81,bottom=.15,left=.09,right=.97,wspace=.20,hspace=.52)
    fig.suptitle("Full recompute at batch 1",x=.046,y=.977,ha="left",fontsize=19,fontweight="bold")
    fig.text(.046,.911,"1,024 candidates · released BF16 CUDA Graph on H100 · history and candidates both enter the projections and attention.",fontsize=10)
    for col,m in enumerate("SM"):
        rr=[r for r in rows if r["model"]==m];ax=axes[0,col]
        for metric,off,alpha in [("stock",-.17,1),("sol",.17,.42)]:
            pos=[i+off for i in range(3)];base=[0.]*3
            for name in GROUPS:
                val=[r[name+"_"+metric+"_us"] for r in rr]
                ax.bar(pos,val,width=.29,bottom=base,color=COLORS[name],alpha=alpha)
                base=[x+y for x,y in zip(base,val)]
            wall=[float(r["fresh_plain_us"] if metric=="stock" else r["sol_us"]) for r in rr]
            for x,y in zip(pos,wall):
                ax.plot([x-.14,x+.14],[y,y],lw=2,color="#293844")
        ax.set_title(f"Model {m}   ·   full request",loc="left",fontsize=12,fontweight="bold")
        ax.set_ylabel("Latency (µs)")
        ax.set_xticks(range(3),["H512","H1,024","H2,048"])
        ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
        a=axes[1,col]
        for name,label,c,mk,ls in [("sol_attention_mean_per_layer_us","Modeled SoL","#a06327","o","--"),
                ("attention_nominal_floor_us","Longest owner · Tensor-only floor","#6a6892","D","--"),
                ("native_attention_mean_per_layer_us","Stock attention","#14617d","o","-")]:
            a.plot(range(3),[float(r[name]) for r in rr],lw=1.8,ms=5,marker=mk,ls=ls,color=c,label=label)
        a.set_xticks(range(3),["H512","H1,024","H2,048"]);a.set_ylim(bottom=0)
        a.set_ylabel("Average time per layer (µs)");a.grid(axis="y",alpha=.16);a.set_axisbelow(True)
        a.set_title(f"Model {m}   ·   fused attention",loc="left",fontsize=12,fontweight="bold")
        for axis in (ax,a):
            for s in ("right","top"):axis.spines[s].set_visible(False)
    fig.legend(handles=[Line2D([],[],lw=7,color=COLORS[k],label=l) for k,l in zip(GROUPS,("Fused attention","Both projections","Embedding, gather, head"))]+
               [Line2D([],[],lw=2,color="#293844",label="End-to-end")],loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(.5,.904),fontsize=8)
    fig.legend(*axes[1,0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.055),fontsize=8)
    fig.text(.045,.035,"Upper pairs: stock graph-node times on the left; SoL on the right. Stock request cap uses a separate unprofiled run. The owner floor uses the roofline’s reference clock.",fontsize=8)
    for ext in ("pdf","png"):fig.savefig(out/f"figures/request-attention-breakdown.{ext}",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    main(p.parse_args().root)
