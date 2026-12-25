"""Generation, latency and energy measurement."""
import statistics
import time

import torch

try:
    import pynvml
    pynvml.nvmlInit()
except Exception:  # no NVIDIA driver
    pynvml = None


def _energy_mj(device):
    """Cumulative GPU energy in millijoules, or None when it cannot be read."""
    if pynvml is None or not str(device).startswith("cuda"):
        return None
    try:
        index = torch.device(device).index or 0  # assumes no CUDA_VISIBLE_DEVICES remapping
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(index))
    except pynvml.NVMLError:
        return None


@torch.no_grad()
def generate(model, tok, text, max_new_tokens):
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         num_beams=1, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    n_in = enc["input_ids"].shape[1]
    new = out[0, 1:] if model.config.is_encoder_decoder else out[0, n_in:]
    return n_in, new


def measure(model, tok, text, max_new_tokens, repeats=5, warmup=1):
    device = str(model.device)
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    for _ in range(warmup):
        generate(model, tok, text, max_new_tokens)
    sync()
    e0, times = _energy_mj(device), []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        n_in, new = generate(model, tok, text, max_new_tokens)
        sync()
        times.append(time.perf_counter() - t0)
    e1 = _energy_mj(device)
    return {
        "latency_s": statistics.median(times),
        "energy_j": None if e0 is None or e1 is None else (e1 - e0) / 1000 / repeats,
        "input_tokens": n_in,
        "output_tokens": int(new.numel()),
        "output_text": tok.decode(new, skip_special_tokens=True),
    }
