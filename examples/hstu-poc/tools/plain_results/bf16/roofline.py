"""Render the dense, modeled-HBM-byte roofline using isolated host-clock measurements."""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from grid_spec import BATCHES, MODEL_HISTORIES, TILE, test_histories


ARMS = ("fetch", "recompute")
ARM_NAMES = {"fetch": "KV RDMA fetch", "recompute": "Full recompute"}
COLORS = {"fetch": ("#71a9ca", "#4996bd", "#2379a7", "#355c9b", "#674da3", "#382a77"),
          "recompute": ("#eaa66b", "#de894b", "#c5672d", "#b14132", "#9a3358", "#661e41")}
INK = "#263c48"
MOVE = "#267762"
BAND_COLORS = ("#2976ad", "#9a6b21", "#735599")
BAND_STYLES = ("--", ":", "-.")
RATE_TICKS = [3, 10, 30, 100, 300, 1000]
WORK_TICKS = [.03, .1, .3, 1, 3, 10, 30, 100, 300]
RATE_LIMITS = (1.5, 3.3e6)
REFERENCE_SEC = .0001
WORK_STYLE = (0, (5, 2, 1.3, 2))


def model_rows(config, sol, obs, key_rows, candidates):
    rows = []
    layers = sol.CFG[config][0]
    for b in BATCHES:
        for h in MODEL_HISTORIES:
            payload = sol.kv_bytes(config, b, h)
            # Production RemoteKV._tile_setup, default 128 rows and 2048 work requests.
            publication = 64 * math.ceil(max(128, math.ceil(layers*2*b*h/2048)) / 64)
            scheduling = dict(rows=publication, attention_tile_rows=key_rows, share_ingress_hbm=True)
            for arm in ARMS:
                fetch = arm=="fetch"
                ops = (sol.ops_fetch if fetch else sol.ops_recompute)(config, b, h, candidates)
                f = int(sum(o["flops"] for o in ops))
                d = sum(o["hbm"] for o in ops) + (payload if fetch else 0)
                t = sol.sol_fetch(config,b,h,C=candidates,**scheduling)[0] if fetch else sol.sol_recompute(config,b,h,C=candidates)
                mv = sol.sol_fetch(config,b,h,C=candidates,movement_only=True,**scheduling)[0] if fetch else None
                ms,n,sd,observed_rows = obs.get((b,h,arm),(None,None,None,None))
                if fetch and observed_rows is not None and publication != observed_rows:
                    raise ValueError(f"Measured publication group differs at {b}, {h}")
                rows.append(dict(model=config,candidates=candidates,batch=b,history=h,workflow=arm,tensor_FLOPs=f,modeled_HBM_bytes=d,
                                 logical_KV_bytes=payload,wire_payload_bytes=payload if fetch else 0,
                                 intensity=f/d,work_TFLOP=f/1e12,sol_ms=t*1000,sol_rate=f/(t*1e12),
                                 measured_ms=ms,samples=n,measured_sd_ms=sd,measured_rate=f/(ms*1e9) if ms else None,
                                 movement_sol_ms=mv*1000 if mv else None,movement_rate=f/(mv*1e12) if mv else None,
                                 publication_rows=publication if fetch else None,key_rows=key_rows if fetch else None))
    return rows


def bandwidth_rows(config, rows, sol, candidates):
    recompute = {r["history"]:r for r in rows if r["batch"]==4 and r["workflow"]=="recompute"}
    res=[]
    for bw in (sol.HW["nic"], sol.HW["pcie"], 2*sol.HW["nic"]):
        for f in (r for r in rows if r["batch"]==4 and r["workflow"]=="fetch"):
            h = f["history"]
            r = recompute[h]
            sec = sol.sol_fetch(config,4,h,C=candidates,rows=f["publication_rows"],attention_tile_rows=f["key_rows"],
                                share_ingress_hbm=True,payload_bw=bw)[0]
            ms = f["measured_ms"] + (1000*sec-f["sol_ms"]) if f["measured_ms"] is not None else None
            wire = f["logical_KV_bytes"]/bw
            res.append(dict(model=config,bandwidth_GBs=bw/1e9,history=h,wire_ms=1000*wire,
                            fetch_intensity=f["intensity"],recompute_intensity=r["intensity"],
                            fetch_wire_rate=min(sol.HW["tensor"],f["tensor_FLOPs"]/wire)/1e12,
                            recompute_wire_rate=min(sol.HW["tensor"],r["tensor_FLOPs"]/wire)/1e12,
                            fetch_sol_ms=sec*1000,fetch_request_ms=ms,recompute_measured_ms=r["measured_ms"],
                            delta_ms=ms-r["measured_ms"] if ms is not None else None))
    return res


def upper_cross(group):
    measured = [r for r in group if r["delta_ms"] is not None]
    if not measured or measured[-1]["delta_ms"]>0:
        return None,None,None,"No sustained upper crossing"
    crossings=[(a,b) for a,b in zip(measured,measured[1:]) if a["delta_ms"]>0>=b["delta_ms"]]
    if not crossings:
        label="Fetch faster throughout" if all(r["delta_ms"]<=0 for r in measured) else "No upper crossing"
        return None,None,None,label
    a,b=crossings[-1]
    interp=a["history"] + (b["history"]-a["history"])*a["delta_ms"]/(a["delta_ms"]-b["delta_ms"])
    return a,b,interp,f"{interp:,.0f}"


def table(path, rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace(ax, rows, field, color, style="-", width=1.4, alpha=1, zorder=3):
    pairs=[(r["intensity"],r[field]) for r in rows if r[field] is not None]
    if not pairs: raise ValueError(f"Missing series {field}")
    x,y=zip(*pairs)
    return ax.plot(x,y,color=color,ls=style,lw=width,alpha=alpha,zorder=zorder,solid_capstyle="round")[0]


def axes(fig, spec, *, speed=False, workload=False):
    ax=fig.add_subplot(spec)
    box=spec.get_position(fig)
    ax.set_position([box.x0,box.y0,.936*box.width,box.height])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(135,4300)
    xticks=[150,300,500,1000,2000,4000]
    ax.set_xticks(xticks,[f"{x:,}" for x in xticks])
    ax.set_xlabel("Required tensor FLOPs per modeled HBM byte",fontsize=9)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y",color="#e4e9ec",lw=.65)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    if workload:
        ax.set_ylim(.002,2000)
        ax.set_ylabel("Total tensor work (TFLOP per batch)",fontsize=9)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(True)
        wt=[.003,.01,.03,.1,.3,1,3,10,30,100,300,1000]
        ax.set_yticks(wt,[f"{x:g}" for x in wt])
        return ax,None
    ax.set_ylabel("End-to-end tensor rate (TFLOP/s)",fontsize=9)
    ax.set_ylim((3,2400) if speed else RATE_LIMITS)
    ticks=RATE_TICKS
    ax.set_yticks(ticks,[f"{x:,}" for x in ticks])
    if speed: return ax,None
    right=ax.twinx()
    right.set_position(ax.get_position().frozen())
    right.set_yscale("log")
    right.set_ylim([v*REFERENCE_SEC for v in RATE_LIMITS])
    right.set_yticks(WORK_TICKS,[f"{v:g}" for v in WORK_TICKS])
    right.set_ylabel("Total tensor work (TFLOP per batch)",fontsize=9)
    right.tick_params(labelsize=8)
    right.spines[["top","left","bottom"]].set_visible(False)
    for v in (1e4,1e5,1e6): ax.axhline(v,color="#e4e9ec",lw=.65,zorder=0)
    return ax,right


def arrow(ax, group, arm):
    # The arrow uses the actual endpoints as history increases (both axes are log).
    x0,x1=group[0]["intensity"],group[-1]["intensity"]
    y=1.015 if arm=="fetch" else 1.063
    color=COLORS[arm][2]
    ax.annotate("",(x1,y),(x0,y),xycoords=ax.get_xaxis_transform(),annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>",color=color,lw=1.0,shrinkA=0,shrinkB=0))
    ax.text(math.sqrt(x0*x1),y+.005,ARM_NAMES[arm],transform=ax.get_xaxis_transform(),
            color=color,fontsize=7.3,weight="bold",ha="center",va="bottom")


def guide_labels(ax, group, arm, field, *, offset=0):
    # Sparing history annotations tie the two workflow curves back to the same requests.
    lookup={r["history"]:r for r in group}
    for h,tag in ((512,"512"),(4096,"4k"),(32768,"32k")):
        r=lookup[h]
        places=([(5,2),(3,5),(-4,-8)] if arm=="fetch" else [(-4,-9),(4,-9),(5,1)])
        dx,dy=places[(512,4096,32768).index(h)]
        if field=="work_TFLOP" and arm=="fetch" and h==512:
            dx,dy=-5,3
        if field=="work_TFLOP" and arm=="recompute" and h==512:
            dx,dy=4,3
        ax.annotate(tag,(r["intensity"],r[field]),xytext=(dx,dy+offset),textcoords="offset points",
                    ha="right" if dx<0 else "left",fontsize=7.1,color=COLORS[arm][2],zorder=8)


def latency_scale(ax, baseline):
    # Same physical decade height as the rate/work axes. Only reference ticks are drawn.
    transform=ax.get_yaxis_transform()
    x=1.137
    top=baseline*300/(1000*REFERENCE_SEC)
    ax.annotate("Gap scale",(x,top),xycoords=transform,xytext=(0,7),textcoords="offset points",
                annotation_clip=False,ha="left",va="bottom",fontsize=7.4,color="#586d78")
    for ms in (.1,.3,1,3,10,30,100,300):
        y=baseline*ms/(1000*REFERENCE_SEC)
        ax.plot([x,x+.012],[y,y],transform=transform,clip_on=False,color="#80919a",lw=.65)
        ax.text(x+.018,y,f"{ms:g} ms",transform=transform,va="center",fontsize=6.8,color="#586d78")


def bandwidth_curve(ax, group, arm, color, style, alpha=1):
    ax.plot([r[arm+"_intensity"] for r in group],[r[arm+"_wire_rate"] for r in group],
            color=color,ls=style,lw=.85,alpha=alpha,zorder=2)


def legend_key(fig, x, y, label, color=INK, style="-", width=1.6):
    fig.add_artist(Line2D([x,x+.019],[y,y],transform=fig.transFigure,color=color,ls=style,lw=width))
    fig.text(x+.023,y,label,va="center",fontsize=8.8,color=INK)


def batch_key(fig,x,y):
    fig.text(x,y,"Batch",va="center",fontsize=9,weight="bold",color=INK)
    for i,b in enumerate(BATCHES):
        xx=x+.034+i*.045
        for arm,dy in (("fetch",.002),("recompute",-.002)):
            fig.add_artist(Line2D([xx,xx+.012],[y+dy,y+dy],transform=fig.transFigure,
                                  color=COLORS[arm][i],lw=2))
        fig.text(xx+.014,y,str(b),va="center",fontsize=8.7,color=INK)


def render(out, config, stem, rows, sensitivity, sol, theme, provenance, key_rows, candidates):
    fig=plt.figure(figsize=(19.5,18.6),facecolor="white")
    grid=fig.add_gridspec(3,2,left=.066,right=.943,top=.86,bottom=.154,hspace=.73,wspace=.36)
    groups={(b,a):[r for r in rows if r["batch"]==b and r["workflow"]==a] for b in BATCHES for a in ARMS}
    bands=[[r for r in sensitivity if r["bandwidth_GBs"]==w] for w in dict.fromkeys(r["bandwidth_GBs"] for r in sensitivity)]
    lo,hi,_,_=upper_cross(bands[0])
    fig.text(.066,.969,"Request roofline per modeled HBM byte",fontsize=23,weight="bold",color=INK)
    fig.text(.067,.949,f"Model {config}   ·   {candidates:,} candidates per user   ·   512–32,768 history tokens per user   ·   B=4 in A, C, D and F   ·   B=1–32 in B and E",color=INK,fontsize=11)
    fig.text(.067,.930,provenance,color="#536b79",fontsize=9.5)
    for xx,label,st in ((.067,"Measured request rate","-"),(.208,"Modeled request SoL","--"),(.354,"Total tensor work",WORK_STYLE)):
        legend_key(fig,xx,.908,label,style=st)
    legend_key(fig,.49,.908,"Fetch data-movement SoL",MOVE,(0,(1,2)))
    batch_key(fig,.68,.909)
    titles=["A   Request rate and tensor workload","B   Request rate by batch size","C   Tensor workload",
            "D   Measured upper crossover","E   Tensor workload by batch size","F   RDMA bandwidth and the upper crossover"]
    for i,title in enumerate(titles):
        speed = i == 1
        workload = i == 4
        ax,right=axes(fig,grid[i],speed=speed,workload=workload)
        pos=grid[i].get_position(fig)
        fig.text(pos.x0,pos.y1+.030,title,fontsize=14,weight="bold",color=INK)
        for arm in ARMS:
            arrow(ax,groups[4,arm],arm)
        if right is not None:
            baseline=next(r["measured_rate"] for r in groups[4,"fetch"] if r["history"]==4096)
            latency_scale(ax,baseline)
        if not workload:
            theme.plot_hardware_roofs(ax,sol,split_labels=True,strength=.45 if i in (2,3,5) else .82)
        if speed or workload:
            for j,b in enumerate(BATCHES):
                for arm in ARMS:
                    g = groups[b,arm]
                    color = COLORS[arm][j]
                    if workload:
                        trace(ax,g,"work_TFLOP",color,WORK_STYLE,1.45)
                    else:
                        trace(ax,g,"sol_rate",color,"--",1.1,.9)
                        trace(ax,g,"measured_rate",color,"-",1.15)
                        if arm=="fetch":
                            trace(ax,g,"movement_rate",MOVE if b==4 else color,(0,(1,2)),1.1,zorder=5)
            for arm in ARMS:
                guide_labels(ax,groups[4,arm],arm,"measured_rate" if speed else "work_TFLOP")
            if speed:
                bandwidth_curve(ax,bands[0],"fetch",BAND_COLORS[0],"--",.65)
            continue
        for arm in ARMS:
            g = groups[4,arm]
            color = COLORS[arm][2]
            trace(ax,g,"sol_rate",color,"--",1.25,.26 if i in (2,3,5) else .9)
            trace(ax,g,"measured_rate",color,"-",1.7,.24 if i==2 else .96)
            trace(right,g,"work_TFLOP",color,WORK_STYLE,1.65,.72 if i in (3,5) else 1)
            field="work_TFLOP" if i==2 else "measured_rate"
            guide_labels(right if i==2 else ax,g,arm,field)
            if i==3 and lo and hi:
                inside=[r for r in g if lo["history"]<=r["history"]<=hi["history"]]
                trace(ax,inside,"measured_rate",color,"-",3)
                trace(right,inside,"work_TFLOP",color,WORK_STYLE,2.6)
            if i!=5:
                if arm=="fetch" or i==3:
                    bandwidth_curve(ax,bands[0],arm,BAND_COLORS[0],"--",.56 if i==2 else .85)
            else:
                for k,band in reversed(list(enumerate(bands))):
                    bandwidth_curve(ax,band,arm,BAND_COLORS[k],BAND_STYLES[k])
    pos=grid[0].get_position(fig)
    fig.text(pos.x0,pos.y0-.051,"Intensities include each workflow’s modeled HBM reads and writes. The blue dashed wire limit uses the B=4 KV payload.",
             fontsize=8.6,color=INK)
    pos=grid[1].get_position(fig)
    fig.text(pos.x0,pos.y0-.051,"Solid curves join tested histories in order. Dashed curves use the operator critical path. History labels and arrows identify B=4.",
             fontsize=8.6,color=INK)

    # Text below panels keeps the curves clear. The time calibration still uses the aligned log decades.
    pos=grid[2].get_position(fig)
    fig.text(pos.x0,pos.y0-.047,"Latency from the paired curves",fontsize=10.5,weight="bold",color=INK)
    fig.text(pos.x0,pos.y0-.065,"At the same history and workflow, latency = tensor work / tensor rate. One vertical decade is 10× time.\nAligned left and right ordinates correspond to 0.1 ms. Arrows indicate increasing history.",
             fontsize=8.8,color=INK,linespacing=1.4)
    pos=grid[3].get_position(fig)
    fig.text(pos.x0,pos.y0-.047,"Tested history            RDMA fetch             Full recompute           Fetch − recompute",fontsize=9.3,weight="bold",color=INK)
    if lo and hi:
        selected=(lo,hi)
    else:
        tested=[r for r in bands[0] if r["delta_ms"] is not None]
        closest=min(tested,key=lambda r:abs(r["delta_ms"]))
        selected=(closest,)
        fig.text(pos.x0,pos.y0-.074,upper_cross(bands[0])[3]+". Row shows the smallest absolute latency gap.",fontsize=8.6,color=INK)
    for k,r in enumerate(selected):
        for xx,val in zip((0,.092,.183,.288),(f"{r['history']:,}",f"{r['fetch_request_ms']:.3f} ms",f"{r['recompute_measured_ms']:.3f} ms",f"{r['delta_ms']:+.3f} ms")):
            fig.text(pos.x0+xx,pos.y0-.060-k*.013,val,fontsize=9,color=INK)
    pos=grid[4].get_position(fig)
    fig.text(pos.x0,.106,"Tensor work at 4,096 tokens (TFLOP per batch)",fontsize=10.4,weight="bold",color=INK)
    for j,b in enumerate(BATCHES):
        xx=pos.x0+.083+j*.047
        fig.text(xx,.092,f"B={b}",fontsize=8.5,weight="bold",color=INK)
        for k,arm in enumerate(ARMS):
            y=.078-k*.014
            if j==0: fig.text(pos.x0,y,ARM_NAMES[arm],fontsize=8.6,color=COLORS[arm][2])
            v=next(r["work_TFLOP"] for r in groups[b,arm] if r["history"]==4096)
            fig.text(xx,y,f"{v:.3f}",fontsize=8.5,color=COLORS[arm][2])
    fig.text(pos.x0,.041,f"HBM bytes include operator reads and writes. Fetch includes the NIC deposit and the\nattention read. Each {key_rows}-row key tile waits for its publication group.",
             fontsize=8.7,color=INK,linespacing=1.4)
    pos=grid[5].get_position(fig)
    xx=[pos.x0+x for x in (0,.126,.215,.285)]
    for x,s in zip(xx,("Ingress (GB/s)","Wire at 4k","Red below roof","Upper tie (tokens)")):
        fig.text(x,.106,s,fontsize=9,weight="bold",color=INK)
    for k,(name,g) in enumerate(zip(("Current","PCIe","Wider"),bands)):
        y=.091-k*.014
        tested=[r for r in g if r["delta_ms"] is not None]
        rec_rates={r["history"]:r["measured_rate"] for r in groups[4,"recompute"]}
        below=sum(r["recompute_wire_rate"]>rec_rates[r["history"]] for r in tested)
        wire=next(r["wire_ms"] for r in g if r["history"]==4096)
        tie=upper_cross(g)[3]
        for x,s in zip(xx,(f"{name} · {g[0]['bandwidth_GBs']:.3f}",f"{wire:.3f} ms",f"{below} / {len(tested)}",tie)):
            fig.text(x,y,s,fontsize=8.4,color=BAND_COLORS[k])
    fig.text(pos.x0,.041,"Thin curves express KV wire time in each workflow’s tensor-rate units. Faster links are\nprojections with fixed measured residuals. Wider ingress also requires a higher PCIe ceiling.",
             fontsize=8.7,color=INK,linespacing=1.4)
    for ext in ("pdf","png"):
        fig.savefig(out/(stem+"."+ext),dpi=180,facecolor="white")
    plt.close(fig)


def main():
    from records import read_model
    ap=argparse.ArgumentParser()
    ap.add_argument("candidates", type=int, choices=(1024,2048))
    ap.add_argument("campaign",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("model",choices=["S","M","L"])
    ap.add_argument("project",type=Path)
    a=ap.parse_args()
    sys.path.insert(0,str(a.project/"tools"))
    import sol
    sys.path.insert(0, str(a.project / "tools" / "roofline"))
    import batch4 as theme
    config=a.model
    candidates = a.candidates
    data=read_model(a.campaign/"data",config,candidates)
    obs={}
    for b in BATCHES:
        for h in test_histories(config):
            for arm,mode in (("fetch",TILE),("recompute","recompute")):
                r=data[b,h,mode]
                obs[b,h,arm]=(r["host_mean_ms"],r["n"],r["host_std_ms"],r["publication_rows"])
    geo=128 if config=="S" else 64
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    jobs=",".join(sorted({r["job"] for r in data.values()}))
    stem=f"{config.lower()}-c{candidates}-roofline"
    results=model_rows(config,sol,obs,geo,candidates)
    bands=bandwidth_rows(config,results,sol,candidates)
    table(out/(stem+".csv"),results)
    table(out/(stem+"-bandwidth.csv"),bands)
    render(out,config,stem,results,bands,sol,theme,f"{len(test_histories(config))} measured histories per batch   ·   {len(MODEL_HISTORIES)} modeled histories per batch   ·   H100 SXM + CX-7   ·   Slurm {jobs}",geo,candidates)

if __name__=="__main__":main()
