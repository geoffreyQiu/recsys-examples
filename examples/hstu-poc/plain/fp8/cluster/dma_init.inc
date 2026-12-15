  if (w.cluster_method==2 && tid==0) {
    const unsigned bar=cute::cast_smem_ptr_to_uint(&exchange.dma_done[IsK?0:1]);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar):"memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(Rows*Dim*2):"memory");
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  }
