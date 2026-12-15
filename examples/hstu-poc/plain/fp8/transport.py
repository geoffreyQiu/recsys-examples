"""FP8 wire format on the existing basic verbs / no-relay verbs / raw GDAKI engines."""
import functools
import hashlib
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
from codec import ROWS,block_bytes,pack
from fused import attention_full
from carriers import candidate_carriers
from policy import selected,publication_rows
from hstu_poc.kvsource import VerbsKVSource,RawGdakiSource

@functools.lru_cache(maxsize=4)
def bank(heads,d,g):
    # Offline quantization of finite BF16 values; the timed graph never creates the wire input.
    rng=torch.Generator(device='cpu').manual_seed(5509+heads+d)
    x=F.silu(torch.randn(257,ROWS,heads,d,generator=rng))*torch.exp(torch.randn(257,1,heads,1,generator=rng)*.35)
    return pack(x.bfloat16(),g).reshape(257,-1)

@functools.lru_cache(maxsize=8)
def bank_hash(heads,d,g):
    return hashlib.sha256(bank(heads,d,g).contiguous().numpy()).hexdigest()

def fill_host(buf,heads,d,g):
    data=bank(heads,d,g).flatten()
    dest=buf.view(torch.uint8);n=min(dest.numel(),data.numel())
    dest[:n].copy_(data[:n])
    while n<dest.numel():
        size=min(n,dest.numel()-n)
        dest[n:n+size].copy_(dest[:size]);n+=size

@functools.lru_cache(maxsize=8)
def dev_bank(heads,d,g,device):
    return bank(heads,d,g).to(device)

class Packed:
    def setup_layout(self,b):
        if any(b.new) or len(set(b.hist))!=1 or len(set(b.cand))!=1:
            raise ValueError("this benchmark path expects uniform candidate-only cached batches")
        self.b=b
        self.h=b.hist[0];self.group=int(os.getenv('FP8_GROUP','1'))
        self.nt=(self.h+ROWS-1)//ROWS
        self.width=block_bytes(self.cfg.heads,self.cfg.head_dim,self.group)
        self.segment=self.nt*self.width
        self.size=self.cfg.layers*2*b.B*self.segment
        self.buf=self.alloc(self.size).view(torch.uint8).view(self.cfg.layers,2,b.B,self.nt,self.width)
        # Large registered regions stay persistent. Each user owns a contiguous per-layer K or V record range.
        self.views=[(self.buf[l,0],self.buf[l,1]) for l in range(self.cfg.layers)]
        users=self.pool_bytes//(self.cfg.layers*2*self.segment)
        if users<b.B:raise ValueError("registered host pool too small")
        assert users>=32
        users=32
        self.carriers=candidate_carriers(b,self.cfg,self.dev)
        self.attn_fn=self.matched
        self.tables=[];self.checks=[]
        for variant in range(self.variants):
            picked=self.rng.choice(users,size=b.B,replace=False)
            rows=[]
            for l in range(self.cfg.layers):
                for u,key in enumerate(picked):
                    for v in (0,1):
                        dst=self.base+((l*2+v)*b.B+u)*self.segment
                        src=(int(key)*self.cfg.layers*2+l*2+v)*self.segment
                        rows.append((src,dst,self.segment,int(key)))
            self.tables.append(torch.tensor(rows,dtype=torch.int64))
        self.user_hash=hashlib.sha256(torch.stack([t[:2*b.B:2,3] for t in self.tables]).contiguous().numpy()).hexdigest()
        self.layer_ptr_cpu=torch.arange(self.cfg.layers+1,dtype=torch.int32)*(b.B*2)
        self.cur=0
        self.kernel_config=selected(self.cfg.name,b.B,self.h,self.name)
        self._expected=dev_bank(self.cfg.heads,self.cfg.head_dim,self.group,str(self.dev))

    def _tile_setup(self,b):
        self.tile_rows=publication_rows(self.cfg.layers,b.B,self.h)
        self.tile_bytes=(self.tile_rows//ROWS)*self.width
        self.tile_steps=math.ceil(self.nt*ROWS/self.tile_rows)

    def bytes_moved(self):
        return self.size

    def check(self,ext,seed):
        # Sample every segment, including the scale bytes, at its beginning, middle and end.
        table=self.tables[self.cur].to(self.dev)
        block=torch.tensor(sorted({0,self.nt//2,self.nt-1}),device=self.dev)
        heads,d,g=self.cfg.heads,self.cfg.head_dim,self.group
        sample=[head*ROWS*d+ix for head in range(heads) for ix in (0,d-1,ROWS*d-1)]
        sample+=list(range(heads*ROWS*d,self.width,4))+[self.width-1]
        cols=torch.tensor(sample,device=self.dev)
        start=table[:,1,None,None]+block[None,:,None]*self.width+cols
        idx=(table[:,0,None]//self.width+block)%self._expected.shape[0]
        expected=self._expected[idx[:,:,None],cols]
        return int((self.local_buf.view(torch.uint8)[start]!=expected).sum().item())

    def release(self):
        super().release()
        self.carriers=None
        self.attn_fn=None

    def expected_layer(self,variant,l):
        table=self.tables[variant][l*2*self.b.B:(l+1)*2*self.b.B]
        idx=table[:,0].to(self.dev).view(self.b.B,2).T[:,:,None]//self.width
        x=self._expected[(idx+torch.arange(self.nt,device=self.dev))%self._expected.shape[0]]
        return x[0].contiguous(),x[1].contiguous()

    def kv(self,l):
        return self.carriers[l]

    def matched(self,l,q,k,v,b,model):
        mode=0;word=None;seq=None
        if self.p4=='5a':
            self.before_attn(l)
        elif self.p4=='tile':
            if isinstance(self,VerbsKVSource):
                assert self.gdr==2
                mode=1;word=self.v.progress_gdr_ptr()+8*l
            else:
                mode=2;word=self.prog[l:l+1]
            seq=self.seq_dev
        return attention_full(q,k,v,*self.views[l],b,self.group,wait=mode,ready=word,seq=seq,
                              pubrows=self.tile_rows if mode else ROWS,norm=model.cfg.max_len)

class FpVerbs(Packed,VerbsKVSource):
    def setup(self,b):
        self.setup_layout(b);self.v.wait_idle()
        if self.p4=='tile':self._tile_setup(b)
        self.seq=VerbsKVSource._engine_seq.get(id(self.v),0);self.seq_dev.fill_(self.seq)

class FpRaw(Packed,RawGdakiSource):
    def setup(self,b):
        self.setup_layout(b)
        self.dev_tables=[t.to(self.dev) for t in self.tables]
        self.segs=self.dev_tables[0].clone();self.lp=self.layer_ptr_cpu.to(self.dev)
        self._zc_setup();self._tile_setup(b)
        self.tickets_t=torch.zeros(self.cfg.layers*self.tile_steps*self.r.nqp(),2,dtype=torch.int64,device=self.dev)
        self.prog=torch.zeros(self.cfg.layers,dtype=torch.int64,device=self.dev)
        self.pseq=int(self.seq_dev.item());self.pseq_dev=self.seq_dev.clone()
        from hstu_poc.kvsource import side_stream
        self.pstream=side_stream(self.dev);self.pgraph=None

class FpLocal(Packed):
    """Valid FP8 already in GPU HBM; same fused compute path, without a publisher."""
    base=0
    name='verbs'
    p4='local'
    tile_rows=0
    variants=1
    def __init__(self,cfg):
        self.cfg=cfg;self.dev=torch.device('cuda');self.pool_bytes=48<<30;self.rng=np.random.default_rng(7)
    def alloc(self,n):return torch.empty(n,device=self.dev,dtype=torch.uint8)
    def setup(self,b):
        self.setup_layout(b)
        # One layer at a time to avoid a second full-size KV allocation.
        src=self.tables[0][:,0].reshape(self.cfg.layers,b.B,2).transpose(1,2).to(self.dev)//self.width
        offs=torch.arange(self.nt,device=self.dev)
        for i in range(self.cfg.layers):
            self.buf[i].copy_(self._expected[(src[i,:,:,None]+offs)%self._expected.shape[0]])
    def before_attn(self,l):pass
    def start(self):pass
    def end(self):pass
    def bytes_moved(self):return 0
    def release(self):self.views=None;self.carriers=None;self.buf=None;self.attn_fn=None
