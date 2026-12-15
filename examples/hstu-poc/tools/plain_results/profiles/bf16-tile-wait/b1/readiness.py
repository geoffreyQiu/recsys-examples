"""Plot CPU progress writes as issued. One write can release several KV chunks."""
import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def tile_label(high, low):
    if high == low:
        return f"K{high}"
    if high == low + 1:
        return f"K{high}/K{low}"
    return f"K{high}…K{low}"


def publication_rows(records, replays, pubs):
    geometry = records["layer"]["geometry"]
    if geometry != records["tile"]["geometry"]:
        raise ValueError("Gate policies have different geometry")
    history = records["layer"]["history"]
    delivery, tile = geometry["delivery_rows"], geometry["kv_rows_per_block"]
    if history != geometry["delivery_steps"] * delivery or delivery % tile:
        raise ValueError("Expected complete, aligned history transfers")
    rows = []
    for arm, updates in pubs.items():
        previous = 0
        last_stamp = None
        for update, (step, stamp) in enumerate(updates, 1):
            if not previous < step <= geometry["delivery_steps"] or (last_stamp is not None and stamp < last_stamp):
                raise ValueError(f"Invalid {arm} update {step} at {stamp}")
            low = history - step * delivery
            high = history - previous * delivery - 1
            rows.append(dict(arm=arm,update=update,first_chunk=previous+1,last_chunk=step,
                             first_kv_tile_in_consumption_order=high//tile,last_kv_tile_in_consumption_order=low//tile,
                             first_history_row=low,last_history_row=high,publication_ns_since_issue=stamp,
                             publication_us_since_dispatch=(stamp-replays[arm]["dispatch"][0])/1000))
            previous,last_stamp = step,stamp
        if previous != geometry["delivery_steps"]:
            raise ValueError(f"Incomplete publications in {arm}")
    return rows


def draw_publications(records, replays, pubs, output):
    rows=publication_rows(records,replays,pubs)
    with (output/"kv-publications.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    arms=("layer","tile")
    titles={"layer":"Whole-layer wait","tile":"Per-tile wait"}
    colors={"layer":"#375e91","tile":"#08766a"}
    ink,muted,grid="#183440","#506570","#d9e1e4"
    model=records["tile"]["model"]
    tile=records["tile"]["geometry"]["kv_rows_per_block"]
    fig=plt.figure(figsize=(13.2,10.6),facecolor="white")
    fig.text(.04,.973,f"Which KV tiles each CPU update releases · Model {model}",fontsize=20,weight="bold",color=ink,va="top")
    fig.text(.041,.928,f"Batch 1  /  4,096 history tokens  /  128 rows per RDMA chunk  /  {tile} rows per attention KV tile  /  layer 1",fontsize=11,color=muted)
    fig.text(.041,.899,"Each dot marks an actual CPU progress write. A jump releases all completed contiguous chunks through the new counter value.",fontsize=10,color=ink)
    both=[r["publication_us_since_dispatch"] for r in rows]
    xmin,xmax=min(both+[0]),max(both)
    span=xmax-xmin
    for i,arm in enumerate(arms):
        left=.050+.490*i
        arm_rows=[r for r in rows if r["arm"]==arm]
        fig.text(left,.858,f"{titles[arm]}   ·   {len(arm_rows)} updates",fontsize=13,weight="bold",color=ink)
        ax=fig.add_axes([left+.035,.708,.383,.129])
        t=[r["publication_us_since_dispatch"] for r in arm_rows]
        steps=[r["last_chunk"] for r in arm_rows]
        ax.step([xmin-.02*span]+t+[xmax+.025*span],[0]+steps+[32],where="post",color=colors[arm],lw=1.0)
        ax.plot(t,steps,"o",color=colors[arm],ms=2.5)
        ax.set(xlim=(xmin-.025*span,xmax+.03*span),ylim=(-2,34),yticks=[0,8,16,24,32])
        ax.set_xlabel("Time from layer dispatch (µs)",size=8)
        ax.set_ylabel("Chunks ready",size=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.tick_params(labelsize=8,length=2)
        ax.grid(color=grid,lw=.55)
        ax.spines[["right","top"]].set_visible(False)
        x=[left+.003,left+.058,left+.147,left+.258,left+.396]
        for pos,name in zip(x,("Write","Chunks","KV tile IDs","Token rows","Time (µs)")):
            fig.text(pos,.640,name,size=9,color=ink,weight="bold",ha="right" if name=="Time (µs)" else "left")
        row_height=min(.025,.531/max(len([r for r in rows if r["arm"]==a]) for a in arms))
        for j,r in enumerate(arm_rows):
            a,b=r["first_chunk"],r["last_chunk"]
            vals=(str(j+1),str(b) if a==b else f"{a}–{b}",
                  tile_label(r["first_kv_tile_in_consumption_order"],r["last_kv_tile_in_consumption_order"]),
                  f"{r['first_history_row']:,}–{r['last_history_row']:,}",f"{r['publication_us_since_dispatch']:,.2f}")
            for col,(pos,value) in enumerate(zip(x,vals)):
                fig.text(pos,.617-j*row_height,value,size=8.2,color=colors[arm] if col==2 else ink,
                         ha="right" if col==4 else "left")
    fig.text(.04,.053,"KV IDs descend in consumption order. K prefixes label history KV tiles that contain both K and V. Negative times precede the layer dispatch.",size=9,color=muted)
    fig.text(.04,.029,f"Job {records['layer']['slurm_job']}. Block 1, replay 1 of each policy. Each timeline has its own dispatch origin.",size=9,color=muted)
    return fig
