"""Timeline of CPU verbs publications versus attention dispatch brackets in each layer."""
import argparse
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from extract import read_jsonl,save


def analyze(raw,out):
    rows=[];layers=[];cases=[];all_data={}
    for m in "SM":
        samples=read_jsonl(raw/f"{m}-wire.worker.jsonl")
        for h in (512,1024,2048):
            group=[s for s in samples if s["H"]==h]
            assert len(group)==16
            center=median(s["host_us"] for s in group)
            chosen=min(group,key=lambda s:abs(s["host_us"]-center))
            for s in group:
                key=dict(model=m,B=1,C=1024,H=h,replay=s["replay"],medoid=s is chosen)
                ts=defaultdict(list)
                for l,step,t in s["publication_layer_rows_us"]:ts[l].append((step,t))
                n=ceil(h/s["token_rows_per_publication"])
                assert len(ts)=={"S":3,"M":8}[m] and all(v[-1][0]==n for v in ts.values())
                for l,lo,hi in s["attention_gpu_us"]:
                    prev=0
                    for step,t in ts[l]:
                        row_lo=max(0,h-step*s["token_rows_per_publication"])
                        row_hi=h-prev*s["token_rows_per_publication"]-1
                        rows.append(dict(**key,layer=l,done_publication_chunks=step,
                            coalesced_chunks=step-prev,first_history_row=row_lo,last_history_row=row_hi,time_us=t))
                        prev=step
                    layers.append(dict(**key,layer=l,clock_uncertainty_us=s["clock_uncertainty_us"],
                        first_pub_us=ts[l][0][1],last_pub_us=ts[l][-1][1],attention_begin_us=lo,attention_end_us=hi,
                        last_pub_before_attention_us=lo-ts[l][-1][1],last_pub_before_attention_end_us=hi-ts[l][-1][1]))
                first=s["worker"]["first_successful_poll"]
                last=max(v[-1][1] for v in ts.values())
                cases.append(dict(**key,packed_bytes=s["packed_request_bytes"],**s["worker"],clock_uncertainty_us=s["clock_uncertainty_us"],
                    host_us=s["host_us"],last_publication_us=last,post_to_final_pub_us=last-s["worker"]["first_post_begin"],
                    first_cqe_to_final_pub_us=last-first,gpu_event_end_us=s["output_event_us"],
                    apparent_GBps_post_to_final_pub=s["packed_request_bytes"]/(last-s["worker"]["first_post_begin"])/1000))
            all_data[m,h]=chosen
    save(out/"worker-publications.csv.gz",rows)
    save(out/"worker-layers.csv",layers)
    save(out/"worker-requests.csv",cases)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axs=plt.subplots(3,2,figsize=(12,10),constrained_layout=True)
    for col,m in enumerate("SM"):
        for row,h in enumerate((512,1024,2048)):
            ax=axs[row,col];s=all_data[m,h]
            ticks=[]
            for l,lo,hi in s["attention_gpu_us"]:
                ticks.append(l)
                ts=[t for layer,step,t in s["publication_layer_rows_us"] if layer==l]
                ax.plot([ts[0],ts[-1]],[l-.13,l-.13],color="#347083",lw=1.2)
                ax.plot(ts,[l-.13]*len(ts),"|",color="#347083",ms=7,mew=1)
                ax.plot([lo,hi],[l+.13,l+.13],color="#a54331",lw=4.0,solid_capstyle="butt")
            ax.axvline(s["host_us"],color="#6e7275",lw=1.05,ls="--")
            ax.set_xlim(0,s["host_us"]*1.025)
            ax.set_ylim(len(ticks)-0.55,-.55)
            ax.set_yticks(ticks)
            ax.grid(axis="x",color="#dedede",lw=.5)
            ax.set_xlabel("Time since host issued request (µs)")
            ax.set_ylabel("HSTU layer")
            ax.set_title(f"Model {m} · H{h:,} · request {s['host_us']:.0f} µs",loc="left",fontsize=11)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle("When history KV becomes ready relative to attention\nB1 · 1,024 candidates · FP8 · CPU verbs · publication in 128-row chunks",
                fontsize=14)
    fig.legend(handles=[Line2D([],[],c="#347083",marker="|",label="CPU publishes completed KV chunks"),
                        Line2D([],[],c="#a54331",lw=4,label="Attention dispatch on GPU"),Line2D([],[],c="#6e7275",ls="--",label="Output observed by host")],
               loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(out/"publication-attention.pdf",bbox_inches="tight")
    fig.savefig(out/"publication-attention.png",bbox_inches="tight",dpi=165)
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();analyze(a.raw,a.out)
