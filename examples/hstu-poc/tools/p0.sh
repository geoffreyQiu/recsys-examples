#!/bin/bash
# P0 micro-benchmarks (study doc §10), on an existing 2-node allocation.
#   tools/p0.sh -j JOBID [a b c d e g h]      (default: all of these)
# Node A (first) is the inference side (GPU k + NIC k); node B (second) is the store side (host memory).
# Logs: logs/p0/<test>_*.log; one-line results appended to logs/p0/RESULTS.txt.
# Tests f (cross-kernel tickets) and i (green contexts) are separate programs: tools/p0f, tools/p0i.
set -u
D=/lustre/fsw/coreai_devtech_all/junyiq
TASK=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)
IMG=${IMG:-$D/images/pytorch-26.07.sqsh}
J=
while getopts j: o; do case $o in j) J=$OPTARG ;; *) exit 2 ;; esac; done
shift $((OPTIND - 1))
[ -n "$J" ] || { echo "need -j JOBID"; exit 2; }
TESTS=${*:-a b c d e g h}
read -r A B < <(scontrol show hostnames "$(squeue -j "$J" -h -o %N)" | xargs)
L=$TASK/logs/p0; mkdir -p "$L"
RUN="--jobid=$J --overlap --container-image=$IMG --container-mounts=$D:$D"
PERF=$D/opt/perftest/bin; GT=$D/src/nccl-tests/build/device_api/gin
NICS=(mlx5_0 mlx5_3 mlx5_4 mlx5_5 mlx5_6 mlx5_9 mlx5_10 mlx5_11)
CPUS=(0-55 0-55 0-55 0-55 56-111 56-111 56-111 56-111)   # socket of NIC/GPU k on DGX H100
TO="timeout -k 30 900"
R=$L/RESULTS.txt
res() { echo "$(date +%H:%M:%S) $*" | tee -a "$R"; }
pt_bw() { awk '/^ *[0-9]+ +[0-9]+ +[0-9.]+ +[0-9.]+/ {v = $4} END {print v + 0}' "$1"; }   # Gb/s average
echo "P0 on job $J: A=$A (inference) B=$B (store); tests: $TESTS" | tee -a "$R"

# gin <log> <ranks> <env...> -- <binary> <args...>: GIN perf test, ranks alternate A/B so rank^1 pairs cross nodes
gin() {
  local log=$1 n=$2; shift 2
  local envs=(); while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  $TO srun $RUN -N2 -n"$n" --ntasks-per-node=$((n / 2)) --distribution=cyclic --mpi=pmix \
    "$D/run.sh" env NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT "${envs[@]}" "$@" > "$log" 2>&1
}
gin_tab() { awk 'NF == 4 && $1 ~ /^[0-9]+$/ {printf "%s:%s ", $1, $3}' "$1"; }   # size:MiB/s pairs

# ginsweep <tag> <binary> <T> <c> <t> [flags...]: small sizes with many iterations, large sizes with few
ginsweep() {
  local tag=$1 bin=$2 T=$3 c=$4 t=$5; shift 5
  gin "$L/${tag}_s.log" 2 NCCL_GIN_TYPE=$T -- "$GT/throughput/$bin" -b 4K -e 1M -f 4 -c $c -t $t -n 200 -w 20 "$@" --remote_mem_type host
  gin "$L/${tag}_l.log" 2 NCCL_GIN_TYPE=$T -- "$GT/throughput/$bin" -b 4M -e 64M -f 4 -c $c -t $t -n 5 -w 1 "$@" --remote_mem_type host
  res "$tag (T=$T c=$c t=$t $*): $(gin_tab "$L/${tag}_s.log")$(gin_tab "$L/${tag}_l.log")"
}

t_a() {  # GIN get from remote host memory: backends x CTAs x flags
  local T c
  for T in 3 2; do
    for c in 1 2 4; do ginsweep a_get_T${T}_c$c ginGetBW_perf $T $c 32; done
    ginsweep a_get_T${T}_c1t1 ginGetBW_perf $T 1 1
    ginsweep a_get_T${T}_c4_skipcredit ginGetBW_perf $T 4 32 --gin_skip_credit_check
    ginsweep a_get_T${T}_c4_ag ginGetBW_perf $T 4 32 --gin_ag
    ginsweep a_get_T${T}_c4_rsmcta ginGetBW_perf $T 4 32 --gin_rsm cta
  done
}

t_b() {  # GIN put into remote host memory
  local T c
  for T in 3 2; do for c in 1 4; do ginsweep b_put_T${T}_c$c ginPutBW_perf $T $c 32; done; done
}

# perftest pair k: server on B (host memory, NIC k's socket), client on A (GPU k), port 18515+k+off
pt_servers() {  # pt_servers <tool> <log-prefix> <dur> <k...>
  local tool=$1 pre=$2 dur=$3; shift 3
  local cmd="" k
  for k in "$@"; do
    cmd+="taskset -c ${CPUS[$k]} $PERF/$tool -d ${NICS[$k]} -p $((18515 + k + ${OFF:-0})) -F --report_gbits -q 2 -s 8388608 -D $dur > ${pre}_srv$k.log 2>&1 & "
  done
  $TO srun $RUN -w "$B" -N1 -n1 -c 224 bash -c "$cmd wait" &
}
pt_clients() {  # pt_clients <tool> <log-prefix> <dur> <k...>
  local tool=$1 pre=$2 dur=$3; shift 3
  local cmd="" k
  for k in "$@"; do
    cmd+="taskset -c ${CPUS[$k]} $PERF/$tool -d ${NICS[$k]} -p $((18515 + k + ${OFF:-0})) -F --report_gbits -q 2 -s 8388608 -D $dur --use_cuda=$k --cuda_mem_type=0 $B > ${pre}_cli$k.log 2>&1 & "
  done
  $TO srun $RUN -w "$A" -N1 -n1 -c 224 bash -c "$cmd wait"
}
sum_bw() { local s=0 f; for f in "$@"; do s=$(echo "$s + $(pt_bw "$f")" | bc); done; echo "$s"; }

t_c() {  # perftest host<->GPU: one pair, then all 8 GPUs of A against B's host memory at once
  local tool k ks
  for tool in ib_read_bw ib_write_bw; do
    pt_servers $tool "$L/c_${tool}_1" 15 0; sleep 15; pt_clients $tool "$L/c_${tool}_1" 15 0; wait
    res "c $tool 1 pair (GPU0, mlx5_0): $(pt_bw "$L/c_${tool}_1_cli0.log") Gb/s"
    ks="0 1 2 3 4 5 6 7"
    pt_servers $tool "$L/c_${tool}_8" 15 $ks; sleep 15; pt_clients $tool "$L/c_${tool}_8" 15 $ks; wait
    res "c $tool 8 pairs: total $(sum_bw "$L"/c_${tool}_8_cli?.log) Gb/s; per pair: $(for k in $ks; do echo -n "$(pt_bw "$L/c_${tool}_8_cli$k.log") "; done)"
  done
  gin "$L/c_gin16_get.log" 16 NCCL_GIN_TYPE=3 -- "$GT/throughput/ginGetBW_perf" -b 64M -e 64M -c 1 -t 1 -n 200 -w 5 --remote_mem_type host
  res "c GIN-GDAKI get, 8 cross-node pairs (both directions at once): $(gin_tab "$L/c_gin16_get.log")"
}

t_d() {  # read and write at once on GPU0 / mlx5_0
  pt_servers ib_read_bw "$L/d_read" 15 0; OFF=100 pt_servers ib_write_bw "$L/d_write" 15 0; sleep 15
  pt_clients ib_read_bw "$L/d_read" 15 0 & OFF=100 pt_clients ib_write_bw "$L/d_write" 15 0; wait
  res "d read+write at once on GPU0: read $(pt_bw "$L/d_read_cli0.log") Gb/s, write $(pt_bw "$L/d_write_cli0.log") Gb/s"
}

t_e() {  # latency
  $TO srun $RUN -w "$B" -N1 -n1 -c 224 taskset -c 0-55 $PERF/ib_read_lat -d mlx5_0 -F -s 64 -n 20000 > "$L/e_readlat_srv.log" 2>&1 &
  sleep 15
  $TO srun $RUN -w "$A" -N1 -n1 -c 224 taskset -c 0-55 $PERF/ib_read_lat -d mlx5_0 -F -s 64 -n 20000 --use_cuda=0 --cuda_mem_type=0 "$B" > "$L/e_readlat_cli.log" 2>&1
  wait
  res "e ib_read_lat 64 B into GPU0: $(awk '/^ *64 +[0-9]+/ {print "min " $3 " typical " $5 " avg " $6 " p99 " $8 " us"}' "$L/e_readlat_cli.log")"
  local T
  for T in 3 2; do
    gin "$L/e_ginlat_T$T.log" 2 NCCL_GIN_TYPE=$T -- "$GT/latency/ginGetLatency_ping_perf" -b 8 -e 1M -f 8 --remote_mem_type host
    if grep -q 'only supported in a limited set' "$L/e_ginlat_T$T.log"; then
      gin "$L/e_ginlat_T$T.log" 2 NCCL_GIN_TYPE=$T -- "$GT/latency/ginGetLatency_ping_perf" -b 8 -e 1M -f 8
      res "e GIN get latency T=$T (remote DEVICE memory; host not supported by the test): $(awk 'NF >= 3 && $1 ~ /^[0-9]+$/ {printf "%s:%s ", $1, $2}' "$L/e_ginlat_T$T.log")"
    else
      res "e GIN get latency T=$T remote host: $(awk 'NF >= 3 && $1 ~ /^[0-9]+$/ {printf "%s:%s ", $1, $2}' "$L/e_ginlat_T$T.log")"
    fi
  done
}

t_g() {  # GDAKI doorbell mode: logs, forced GPU doorbell, CPU threads during a ~60 s run
  gin "$L/g_default.log" 2 NCCL_GIN_TYPE=3 DOCA_GPUNETIO_LOG=4 -- "$GT/throughput/ginGetBW_perf" -b 64M -e 64M -c 1 -t 1 -n 40000 -w 1 --remote_mem_type host &
  local i; for i in 1 2 3; do
    sleep 15
    $TO srun --jobid="$J" --overlap -w "$A" -N1 -n1 bash -c 'top -H -b -n 1 -o %CPU | head -16' > "$L/g_top_default_$i.txt" 2>&1
  done
  wait
  gin "$L/g_force_gpudb.log" 2 NCCL_GIN_TYPE=3 NCCL_GIN_GDAKI_NIC_HANDLER=2 DOCA_GPUNETIO_LOG=4 -- "$GT/throughput/ginGetBW_perf" -b 64M -e 64M -c 1 -t 1 -n 200 -w 5 --remote_mem_type host
  res "g default: $(grep -a -o -i -E 'cpu proxy[^,]*|GPU_SM_DB|nic handler[^,]*|GDAKI CQ type[^,]*' "$L/g_default.log" | sort | uniq -c | head -5 | xargs); BW $(gin_tab "$L/g_default.log")"
  for i in 1 2 3; do res "g top threads on A, sample $i: $(awk 'NR > 7 && $9 + 0 > 20 {printf "%s(%s%%) ", $12, $9}' "$L/g_top_default_$i.txt")"; done
  res "g forced NIC_HANDLER=2: $(grep -a -c -i -E 'error|fail' "$L/g_force_gpudb.log") error lines; BW $(gin_tab "$L/g_force_gpudb.log")"
}

t_g2() {  # which CPU threads are busy during GIN gets, with NCCL's thread names, GDAKI (3) vs Proxy (2)
  local T i
  for T in 3 2; do
    gin "$L/g2_T$T.log" 2 NCCL_GIN_TYPE=$T NCCL_SET_THREAD_NAME=1 -- "$GT/throughput/ginGetBW_perf" -b 64M -e 64M -c 1 -t 1 -n 30000 -w 1 --remote_mem_type host &
    sleep 22
    $TO srun --jobid="$J" --overlap -w "$A" -N1 -n1 bash -c 'top -H -b -n 2 -d 2 -o %CPU | awk "/^top -/ {n++} n == 2" | head -16' > "$L/g2_top_T$T.txt" 2>&1
    wait
    res "g2 T=$T busy threads on A (name:%CPU): $(awk '$1 ~ /^[0-9]+$/ && $9 + 0 > 10 {printf "%s:%s ", $12 ($13 ? "_" $13 : ""), $9}' "$L/g2_top_T$T.txt")"
  done
}

t_h() {  # shared PCIe ingress: RDMA read into GPU0 while H2D copies into GPU0
  cat > "$L/h2d_loop.py" << 'EOF'
import torch, time, sys
dur = float(sys.argv[1]); n = 256 << 20
h = torch.empty(n, dtype=torch.uint8, pin_memory=True); g = torch.empty(n, dtype=torch.uint8, device="cuda:0")
t0 = time.perf_counter(); t = t0; k = 0
while t - t0 < dur:
    for _ in range(8): g.copy_(h, non_blocking=True)
    torch.cuda.synchronize(); k += 8; now = time.perf_counter()
    if now - t >= 1.0: print(f"t={now - t0:5.1f}s H2D {k * n / (now - t) / 1e9:6.1f} GB/s", flush=True); t = now; k = 0
EOF
  pt_servers ib_read_bw "$L/h_read" 15 0; sleep 8
  $TO srun $RUN -w "$A" -N1 -n1 -c 32 taskset -c 0-15 python "$L/h2d_loop.py" 34 > "$L/h_h2d.log" 2>&1 &
  sleep 12
  pt_clients ib_read_bw "$L/h_read" 15 0; wait
  res "h RDMA read into GPU0 during H2D: $(pt_bw "$L/h_read_cli0.log") Gb/s; H2D per second: $(awk '{printf "%s ", $3}' "$L/h_h2d.log")"
}

for t in $TESTS; do echo "== P0-$t $(date +%T)"; "t_$t"; done
echo "P0 done $(date +%T)" | tee -a "$R"
