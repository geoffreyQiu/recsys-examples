"""Patch the two active tile decisions after freezing the original queue/geometry."""
def bounds(root):
    wire=root/'fp8_sm90.cuh'
    source=wire.read_text()
    start=source.index('  auto selected=[&](unsigned n,unsigned age){')
    end=source.index('  };',start)+4
    source=source[:start]+'''  auto selected=[&](unsigned n,unsigned){
    return boundary_shared(n, w.shared_eighths);
  };'''+source[end:]
    anchor='struct QueueHeader {'
    if source.count(anchor)!=1:raise ValueError('Cannot locate queue')
    source=source.replace(anchor,'''__device__ __forceinline__ bool boundary_shared(unsigned tile,unsigned meta){
  unsigned index=tile & ((meta>>20)&1023u);
  return ((meta&1023u)<=index && index<((meta>>10)&1023u)) != bool(meta&(1u<<30));
}
'''+anchor)
    wire.write_text(source)
    owner=root/'mainloop_fwd_sm90_tma_gmma_ws.hpp'
    source=owner.read_text()
    start=source.index('      const int window_width=',source.index('const int native_tiles='))
    end=source.index('      if (shared_plane',start)
    if 'const bool shared_plane' not in source[start:end]:raise ValueError('Cannot locate query CTA tile decision')
    owner.write_text(source[:start]+'''      const bool shared_plane = has_history && hpoc_wire::boundary_shared(nb,cw.shared_eighths);
'''+source[end:])
