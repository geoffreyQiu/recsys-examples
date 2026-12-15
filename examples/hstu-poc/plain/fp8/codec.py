"""FP8 E4M3FN KV wire records. K and V each have their own scale."""
import torch
import torch.nn.functional as F

ROWS = 64
FP8 = torch.float8_e4m3fn
GROUPS = (1, 2, 4, 8, 16, 32, 64)

def block_bytes(heads, dim, group):
    if group not in GROUPS:
        raise ValueError("scale group must divide the 64-token storage block")
    return heads * ROWS * dim + 4 * heads * (ROWS // group)

def pack(x, group=1):
    """[B,HISTORY,heads,D] BF16 -> [B,nblocks,bytes]. Padding encodes zero."""
    if x.dtype != torch.bfloat16 or x.ndim != 4:
        raise ValueError("expected a four-dimensional BF16 KV tensor")
    b, h, heads, d = x.shape
    width = block_bytes(heads, d, group)
    if not torch.isfinite(x).all().item():
        raise ValueError("history contains non-finite values")
    if h == 0:
        return torch.empty(b,0,width,dtype=torch.uint8,device=x.device)
    blocks = (h + ROWS - 1) // ROWS
    v = F.pad(x,(0,0,0,0,0,blocks*ROWS-h)).view(b,blocks,ROWS,heads,d).transpose(2,3)
    v = v.reshape(b,blocks,heads,ROWS//group,group,d).float()
    maximum = v.abs().amax(dim=(-2,-1))
    # CUDA scalar division can use a rounded reciprocal. Round the exact BF16 amax/448
    # quotient to FP32 so CPU storage and GPU accuracy fixtures have identical metadata.
    per_scale = (maximum.double()/448.).float() if x.is_cuda else maximum/448.
    scale = torch.where(maximum==0, 1., per_scale.clamp_min(torch.finfo(torch.float32).tiny)).contiguous()
    divisor = scale[...,None,None]
    normalized = (v.double()/divisor.double()).float() if x.is_cuda else v/divisor
    values = normalized.clamp(-448.,448.).to(FP8).contiguous()
    return torch.cat((values.view(torch.uint8).flatten(2),scale.view(torch.uint8).flatten(2)),dim=2)

def unpack(packed, history, heads, dim, group):
    b,blocks,w = packed.shape
    assert w==block_bytes(heads,dim,group) and blocks==(history+ROWS-1)//ROWS
    size=heads*ROWS*dim
    codes=packed[:,:,:size].contiguous().view(FP8).reshape(b,blocks,heads,ROWS//group,group,dim)
    scales=packed[:,:,size:].contiguous().view(torch.float32).reshape(b,blocks,heads,ROWS//group)
    return (codes.float()*scales[...,None,None]).to(torch.bfloat16).reshape(b,blocks,heads,ROWS,dim).transpose(2,3).reshape(b,blocks*ROWS,heads,dim)[:,:history].contiguous()
