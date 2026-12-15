"""FP8 ingress with the stock consumer, masks, query geometry and output ownership."""
import os
# Generic fallback for nonuniform diagnostic inputs and scale-group tests.
from template_loader import load
matched_attention = load("asyncstage").matched_attention

def address(x):
    return 0 if x is None else x if isinstance(x,int) else x.data_ptr()

def attention_full(q,k,v,pk,pv,batch,group,wait=0,ready=None,seq=None,pubrows=128,norm=32768):
    mode=(0,4,5,6)[wait]
    if mode:
        mode |= pubrows << 8
    return matched_attention(q,k,v,pk,pv,batch.cu_q,batch.cu_k,batch.num_targets,
                             batch.hist[0],group,batch.max_q,batch.max_k,norm,
                             wait_mode=mode,ready_ptr=address(ready),seq_ptr=address(seq),
                             threads=int(os.getenv('FP8_DECODE_THREADS','128')))

def attention(q,ck,cv,pk,pv,hist,group,wait=0,ready=None,seq=None,pubrows=128,norm=32768):
    from hstu_poc.model import Batch
    users=pk.shape[0]
    candidates=q.shape[0]//users
    b=Batch([hist]*users,[candidates]*users)
    k=q.new_full((b.total_k,*q.shape[1:]),float('nan'))
    v=q.new_full(k.shape,float('nan'))
    k.index_copy_(0,b.q_dst,ck)
    v.index_copy_(0,b.q_dst,cv)
    return attention_full(q,k,v,pk,pv,b,group,wait,ready,seq,pubrows,norm)
