"""In-place conversion of private remainders and compile-time whole-set threshold variants."""
from pathlib import Path


def once(s,a,b):
    if s.count(a)!=1: raise ValueError('Unrecognized follow-up kernel anchor '+a[:110])
    return s.replace(a,b)


def fixed(root, unit, rule):
    expr={
        'prefix':'tile < (tiles & ~(group-1u))',
        'suffix':'tile >= (tiles & (group-1u))',
        'tail':'tile >= (tiles & ~(group-1u))',
        'head':'tile < (tiles & (group-1u))',
        'headkeep':'tile >= group',
        'tailkeep':'tile + group < tiles',
        'all':'true','none':'false',
    }[rule]
    wire=root/'fp8_sm90.cuh'
    s=wire.read_text()
    a=s.index('__device__ __forceinline__ bool boundary_shared(')
    b=s.index('struct QueueHeader {',a)
    s=s[:a]+f'''template<int Rows>
__device__ __forceinline__ bool boundary_fixed(unsigned tile,unsigned tiles){{
  constexpr unsigned group={unit}u/Rows;
  return {expr};
}}
'''+s[b:]
    s=once(s,'return boundary_shared(n, w.shared_eighths);','return boundary_fixed<Rows>(n, tiles);')
    wire.write_text(s)
    owner=root/'mainloop_fwd_sm90_tma_gmma_ws.hpp'
    owner.write_text(once(owner.read_text(),'hpoc_wire::boundary_shared(nb,cw.shared_eighths)',
                          'hpoc_wire::boundary_fixed<tile_rows>(nb, native_tiles)'))


def math_private(root):
    header=root/'fp8_sm90.cuh'
    source=header.read_text();anchor='struct QueueHeader {'
    convert=Path(__file__).with_name('convert.inc').read_text()
    # The transaction credits the native stage in the calling CTA's physical rank.
    convert=once(convert,'complete_transaction(barrier,0,','complete_transaction(barrier,cute::block_rank_in_cluster(),')
    source=once(source,anchor,convert+'\n'+anchor);header.write_text(source)
    main=root/'mainloop_fwd_sm90_tma_gmma_ws.hpp'
    s=main.read_text()
    for flag,p,actor in [('true','k','sK'),('false','v','sVt')]:
        mark=f'      if (decode) {{\n        hpoc_wire::producer_sync();\n        if (shared_plane) {{\n          if (5==4) hpoc_wire::ring_consumer<{flag}'
        s=once(s,mark,f'''      if (has_history && !shared_plane) {{
        hpoc_wire::producer_sync();
        hpoc_wire::supply<{flag}, false, kHeadDim, tile_rows>(mainloop_params,{actor},smem_pipe_write_{p}.index(),
            nb,bidb,bidh_kv,shared_storage.smem_fp8_scratch,pipeline_{p}.producer_get_barrier(smem_pipe_write_{p}));
      }} else '''+mark.lstrip())
    a=s.index('      auto fwd_step = [&](int n_block_valid, int masking_step) {\n        int n_block = !Is_arbitrary ? n_block_valid')
    e=s.index('    for (int i = 0; i < size(tOrO);',a)
    consume=s[a:e]
    for flag,p,actor in [('true','k','sK'),('false','v','sVt')]:
        wait=f'        consumer_wait(pipeline_{p}, smem_pipe_read_{p});'
        consume=once(consume,wait,wait+f'''
        if ((n_block+1)*kBlockN<=actual_seqlen_h &&
                !hpoc_wire::boundary_shared(n_block,mainloop_params.wire.shared_eighths)) {{
          static_assert(NumMmaThreads==256 && !IntraWGOverlap);
          hpoc_wire::expand<{flag},false,Ktraits::kHeadDim,kBlockN>({actor},smem_pipe_read_{p}.index(),
              shared_storage.smem_fp8_scratch,thread_idx);
        }}''')
    main.write_text(s[:a]+consume+s[e:])
