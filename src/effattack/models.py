"""Model loading and routing capture."""
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer


def load(name, kind, device="cuda", trust_remote_code=False, revision=None):
    cls = AutoModelForSeq2SeqLM if kind == "seq2seq" else AutoModelForCausalLM
    kw = dict(trust_remote_code=trust_remote_code, revision=revision)
    tok = AutoTokenizer.from_pretrained(name, **kw)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    # The whole model goes on one device: CPU/disk offload would dominate latency.
    model = cls.from_pretrained(name, torch_dtype=dtype, **kw).to(device).eval()
    return model, tok


class RoutingRecorder:
    """Counts token-to-expert assignments.

    Supports Switch (router classifier logits) and DeepSeek-MoE (MoEGate indices).
    Other architectures report no routing data rather than a guess.
    """

    def __init__(self, model):
        self.model, self.handles, self.counts = model, [], {}
        for name, mod in model.named_modules():
            if name.endswith("router.classifier"):
                self.handles.append(mod.register_forward_hook(self._switch(name)))
            elif type(mod).__name__ == "MoEGate":
                self.handles.append(mod.register_forward_hook(self._deepseek(name, mod)))

    @property
    def supported(self):
        return bool(self.handles)

    def _add(self, name, idx, n):
        c = torch.bincount(idx.reshape(-1).cpu(), minlength=n)
        self.counts[name] = self.counts.get(name, 0) + c

    def _switch(self, name):
        def hook(_m, _i, logits):
            self._add(name, logits.argmax(-1), logits.shape[-1])
        return hook

    def _deepseek(self, name, gate):
        def hook(_m, _i, out):
            self._add(name, out[0], gate.n_routed_experts)  # out[0] = expert indices
        return hook

    def reset(self):
        self.counts = {}

    def concentration(self):
        """Mean share of assignments going to the busiest expert in each layer."""
        if not self.counts:
            return 0.0
        return sum((c.max() / c.sum()).item() for c in self.counts.values()) / len(self.counts)

    def close(self):
        for h in self.handles:
            h.remove()
