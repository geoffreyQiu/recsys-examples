  if (w.cluster_method==2) {
    // Each rank fills one contiguous stripe in the exact, swizzled native tile.
    // It fans that stripe out to each peer using remote shared-memory bulk DMA.
    constexpr unsigned bytes=Rows*Dim*2;
    const unsigned chunk=bytes/peers;
    auto base_for=[&](unsigned s) {return cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(smem.data())+s*Rows*Dim);};
    const unsigned base=base_for(slot);
    const auto* packed=IsK?w.packed_k:w.packed_v;
    for(unsigned f=tid; f<Rows*Dim/8; f+=128) {
      const unsigned row=f/(Dim/8), col=(f%(Dim/8))*8;
      unsigned dest;
      if constexpr(IsK) dest=cute::cast_smem_ptr_to_uint(&smem(row,col,slot));
      else dest=cute::cast_smem_ptr_to_uint(&smem(col,row,slot));
      if (dest-base-rank*chunk>=chunk) continue;
      const unsigned history_row=nb*Rows+row;
      auto* rec=packed+(int64_t(user)*w.blocks+history_row/64)*w.record_bytes;
      auto* codes=rec+(head*64+(history_row&63))*Dim+col;
      auto* sp=reinterpret_cast<float const*>(rec+w.heads*64*Dim)+head*64+(history_row&63);
      unsigned lo,hi; float scale;
      asm volatile("ld.global.cg.v2.u32 {%0,%1},[%2];":"=r"(lo),"=r"(hi):"l"(codes):"memory");
      asm volatile("ld.global.cg.f32 %0,[%1];":"=f"(scale):"l"(sp):"memory");
      const uint4 v=make_uint4(decode_pair(lo,scale),decode_pair(lo>>16,scale),
                               decode_pair(hi,scale),decode_pair(hi>>16,scale));
      asm volatile("st.shared.v4.u32 [%0],{%1,%2,%3,%4};"::"r"(dest),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    producer_sync();
    const unsigned done=cute::cast_smem_ptr_to_uint(&exchange.dma_done[IsK?0:1]);
    const unsigned ack=cute::cast_smem_ptr_to_uint(&exchange.dma_ack[IsK?0:1]);
    if (tid==0) {
      for(unsigned i=1;i<peers;++i) {
        unsigned peer=(rank+i)&(peers-1);
        unsigned target=dsm_map(base_for(exchange.slots[peer])+rank*chunk,peer);
        unsigned barrier=dsm_map(done,peer);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
                     ::"r"(target),"r"(base+rank*chunk),"r"(chunk),"r"(barrier):"memory");
      }
      // Our own slice was written in place. Peer slices credit this barrier by DMA.
      unsigned self=dsm_map(done,rank);
      asm volatile("mbarrier.complete_tx.shared::cluster.relaxed.cluster.b64 [%0],%1;"::"r"(self),"r"(chunk):"memory");
      unsigned arrived=0;
      do {
        asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],0; selp.u32 %0,1,0,p;}"
                     :"=r"(arrived):"r"(done):"memory");
      } while(!arrived);
      asm volatile("st.release.cluster.shared::cta.u32 [%0],%1;"::"r"(ack),"r"(token):"memory");
    }
    if(tid<peers) {
      unsigned remote_ack=dsm_map(ack,tid), got=0;
      do {
        asm volatile("ld.acquire.cluster.shared::cluster.u32 %0,[%1];":"=r"(got):"r"(remote_ack):"memory");
      } while(got!=token);
    }
    producer_sync();
    if(tid==0) {
      asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(done):"memory");
      // No peer can still be fetching our source tile. Release the native
      // consumer and permit ordinary pipeline slot reuse.
      cutlass::arch::ClusterTransactionBarrier::complete_transaction(local_barrier,rank,bytes);
    }
    return;
  }
