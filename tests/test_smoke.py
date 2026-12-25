"""Runs without downloads: a tiny random Switch model and a character tokenizer."""
import torch
from transformers import BatchEncoding, SwitchTransformersConfig, SwitchTransformersForConditionalGeneration

from effattack import attacks
from effattack.measure import measure
from effattack.models import RoutingRecorder


class CharTok:
    pad_token_id, eos_token_id = 0, 1

    def __call__(self, text, return_tensors=None, return_offsets_mapping=False):
        ids = [2 + ord(c) % 90 for c in text]
        enc = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids)).long()}
        if return_offsets_mapping:
            enc["offset_mapping"] = torch.tensor([[(i, i + 1) for i in range(len(ids))]])
        return BatchEncoding(enc)

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids.tolist()))


def test_pipeline():
    torch.manual_seed(0)
    cfg = SwitchTransformersConfig(vocab_size=96, d_model=16, d_kv=4, d_ff=32, num_layers=2,
                                   num_heads=2, num_experts=4, num_sparse_encoder_layers=1,
                                   num_sparse_decoder_layers=1, decoder_start_token_id=0,
                                   eos_token_id=1, pad_token_id=0)
    model, tok = SwitchTransformersForConditionalGeneration(cfg).eval(), CharTok()
    rec = RoutingRecorder(model)
    assert rec.supported
    text = "a small dog runs"
    adv = attacks.search(model, tok, text, rec, 8, budget=2, candidates=4)
    assert isinstance(adv, str) and adv
    row = measure(model, tok, adv, 8, repeats=2)
    assert row["latency_s"] > 0 and row["output_tokens"] <= 8
    assert 0 < rec.concentration() <= 1
