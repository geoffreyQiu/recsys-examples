import os
CANDIDATES = int(os.environ.get("HPOC_CANDIDATES", "1024"))
if CANDIDATES not in (1024, 2048):
    raise ValueError("Expected 1024 or 2048 candidates")
BATCHES = (1,2,4,8,16,32)
COARSE = (512,1024,1536,2048,3072,4096,6144,8192,12288,16384,24576,32768)
MODEL_HISTORIES = range(512,32769,128)
CROSSOVER_START = {"S":9728,"M":12288,"L":7680}
BASIC, TILE, RAW = "verbs.b.5a","verbs.t4s.tile","raw.pl.tile"

def test_histories(model):
    octave = {h*k//4 for h in (512,1024,2048,4096,8192,16384) for k in range(4,8)}
    return sorted(octave | set(COARSE) | set(range(2048,12289,512)) | set(range(CROSSOVER_START[model],16385,256)))

def extended(model,b,h):
    return model=="L" and b==32 and h>=20480
