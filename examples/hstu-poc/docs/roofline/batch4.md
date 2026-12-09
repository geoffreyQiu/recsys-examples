# Reading the Model M, batch-four rooflines

The paired campaign measured 12 history lengths between 512 and 32,768 tokens per user. Both workflows score the same 256 candidates per user, but their tensor work differs. The numerator $F$ counts the GEMMs and both attention matrix products. Non-tensor operations contribute to modeled elapsed time through their own resource ceilings. [Overview figure](figures/m-b4-roofline.pdf) · [Paired times and operation counts](figures/m-b4-roofline.csv)

## One logical KV pass

Panel A places each workflow at $I=F/V$, where $V=4\times32{,}768L$ is the common history KV payload in bytes and $L$ is history tokens per user. At peak dense BF16 rate $P$ and bandwidth $W$, the roof is $R=\min(P,IW)$. The corresponding floor is $T=\max(F/P,V/W)$. This bound assumes perfect overlap and counts one logical KV pass. The open request points use the operator model, and the filled points use host-measured request time. [Panel A data](figures/m-b4-roofline-points.csv)

For cached inference, candidate-to-history attention contributes 256 FLOPs per KV byte. The fixed candidate projections, head and self-attention contribute $665{,}920/L$. Recompute adds 2,568 FLOPs per KV byte for history-token projections and $(L+1)/2$ for causal history attention. Thus

$$
I_{\rm fetch}(L)=256+665{,}920/L,\qquad
I_{\rm recompute}(L)=L/2+2{,}824.5+665{,}920/L.
$$

**Reading the crossover.** For a recompute point the slope $R/I$ gives $V/T_{\rm recompute}$, the remote payload bandwidth required for fetch to tie it. For a fetch point the same slope gives achieved payload bandwidth. At 4,096 history tokens recompute requires **73.01 GB/s**, while the link supplies at most **49.685 GB/s**. At 16,384 tokens the requirement falls to **46.61 GB/s** and fetch achieves **49.45 GB/s** end to end. [Bandwidth and latency measurements](figures/m-b4-roofline.csv)

![Logical KV roof, work and latency gaps for four users](figures/m-b4-roofline-workload-grid.png)

In the [logical-KV grid](figures/m-b4-roofline-workload-grid.pdf), a diamond at workload $F$ and its aligned rate marker at $R$ encode $T=F/R$. The axes have equal physical spacing per decade. With the figure’s 0.1 ms reference, an upward gap of one decade gives 1 ms and two decades give 10 ms. Panel D aligns the measured gaps for the two workflows. The coarse campaign brackets the upper crossover at 12,288–16,384 tokens. The finer study narrows it to 13,568–13,824. [Dense Model M study](figures/m-roofline-hbm-dense-grid.md)

## Modeled operator traffic and tile dependencies

The [HBM grid](figures/m-b4-roofline-hbm-workload-grid.pdf) changes the denominator to modeled request HBM bytes $D$. It retains each workflow’s own work and request time. Recompute sums dependent fused operators, each taking its largest tensor, HBM, SFU or FP32 service time. Fetch overlaps the NIC with the GPU, shares HBM bandwidth with NIC writes and releases each attention key tile only after its publication group arrives and preceding GPU work completes. The green movement-only curve keeps these dependencies and sets arithmetic and fixed notification times to zero. [Tile-aware request points](figures/m-b4-roofline-hbm-grid-points.csv)

At 4,096 tokens fetch transfers **512 MiB over RDMA** and accounts for **1.384 GB at HBM**. On this grid, a diagonal through a point parallel to the HBM roof represents $R/I=D/T$. The effective bandwidth is **126.76 GB/s** for the measured request, **127.94 GB/s** for the modeled request and **128.00 GB/s** for movement-only SoL. All three use the HBM-byte numerator. The link’s payload bandwidth uses the smaller wire-byte numerator. In the same paired campaign, recompute took **7.354 ms** against a **2.804 ms** critical-path SoL. Fetch took **10.916 ms**, just above its **10.806 ms** wire floor. [Model and measurements](figures/m-b4-roofline.csv)

![Modeled HBM traffic and dependency-aware request rooflines for four users](figures/m-b4-roofline-hbm-workload-grid.png)
