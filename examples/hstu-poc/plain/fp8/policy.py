"""Hardware geometry of the matched BF16 kernel and transport-only parameters."""
import math
import os

def selected(model,b,h,mode):
    return (128,128 if model=='S' else 64,12,1)

def knobs():
    return {'qps':4,'rows':128}

def publication_rows(layers,b,h):
    minimum=int(os.getenv('HPOC_TILE_ROWS','128'))
    return 64*math.ceil(max(minimum, math.ceil(layers*2*b*math.ceil(h/64)*64/2048))/64)
