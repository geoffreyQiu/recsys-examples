# Modeling an isolated request

Each workflow scores the same candidates and uses its own arithmetic and data movement. Full recompute rebuilds the history activations and K/V at every layer. Fetch reads previously computed history K/V from remote host memory and runs the candidate forward. Both workflows use dense BF16 Tensor Core math.

## Two intensity axes

The logical-KV roof uses the required Tensor Core FLOPs divided by one logical history payload. With perfect overlap the latency bound is the larger of payload transfer time and Tensor Core service time. On this axis the slope through a measured recompute point gives the remote payload bandwidth that would be needed to tie its latency. [Logical-KV derivation and paired measurements](../results/bf16/c256/roofline/batch4.md)

The modeled-HBM roof uses the same useful FLOPs divided by all modeled request HBM bytes. The denominator includes reads and writes of weights, inputs, materialized intermediates and outputs. For fetch it includes the NIC deposit in GPU memory and the attention read. Model variants specify the traffic of the selected decoder. A line through the origin and a point on this roof has slope equal to modeled HBM bytes divided by request time. HBM traffic here is an operator estimate. [Dense BF16 grids](../results/bf16/c256/roofline/README.md) · [FP8 speed curves](../results/fp8/c1024/README.md)

## Elapsed time and the crossover

Within a modeled fused operation, compute, HBM, SFU and FP32 work overlap up to their resource limits. The request follows the graph dependencies. A fetch attention tile can start when the necessary K/V publication and its predecessor operations have completed. The NIC and GPU can run concurrently. Shared register policy and unchanged attention output assignment define the comparison in the final FP8 study.

Request latency is useful FLOPs divided by achieved FLOP/s. Compare that ratio between workflows at the same model, batch size, history and candidate count. A fetch workflow may finish first while sustaining a lower tensor rate because it executes fewer FLOPs. Measured request times include host submission and observing GPU completion. The roofline and the timed kernel profiles use distinct boundaries. [Measurement report](results.md)

At Model M, four users, 4,096 history tokens and 256 candidates, the BF16 payload is 512 MiB. At 49.685 GB/s payload bandwidth its wire floor alone is 10.806 ms. Full recompute took 7.354 ms in the paired study. No change to transfer scheduling can reverse the ordering at that payload and bandwidth. A wire floor below recompute instead leaves the outcome dependent on GPU work and when the transferred data become usable. [Measured pairs and wire floors](../results/bf16/c256/paired/cells.csv)
