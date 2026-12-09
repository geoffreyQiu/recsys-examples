"""Batch and history grids shared by the isolated measurements and their rooflines."""

BATCHES = (1, 2, 4, 8, 16, 32)
MODEL_HISTORIES = range(512, 32769, 128)
CROSSOVER_START = {"S": 9728, "M": 12288, "L": 7680}
CANDIDATES = 256


def test_histories(config):
    anchors = {base * k // 4 for base in (512, 1024, 2048, 4096, 8192, 16384) for k in range(4, 8)}
    return sorted(anchors | set(range(CROSSOVER_START[config], 16385, 256)) | {32768})


def fetch_phase(config, batch, history):
    if config == "L" and batch == 32:
        return "extended" if history >= 20480 else "b32"
    return "regular"


def windows(phase):
    # Largest L batch needs 64 GiB history + 0.5 GiB candidate slots in the GPU destination.
    return (80, 65) if phase == "extended" else (40, 40)
