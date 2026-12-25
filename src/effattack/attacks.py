"""Character-level attacks under a fixed edit budget."""
import random
import string

import torch

from .measure import generate

OPS = ("swap", "delete", "insert", "substitute")


def edit(text, pos, rng):
    """One character operation, so each step costs one edit (a swap counts as one)."""
    op, ch = rng.choice(OPS), rng.choice(string.ascii_lowercase)
    if op == "swap" and pos + 1 < len(text):
        return text[:pos] + text[pos + 1] + text[pos] + text[pos + 2:]
    if op == "delete":
        return text[:pos] + text[pos + 1:]
    if op == "insert":
        return text[:pos] + ch + text[pos:]
    return text[:pos] + ch + text[pos + 1:]


def salient_positions(model, tok, text, top=8):
    """Character positions in tokens with the largest gradient of the EOS log-probability."""
    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = enc.to(model.device)
    emb = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
    kw = dict(inputs_embeds=emb, attention_mask=enc["attention_mask"], use_cache=False)
    if model.config.is_encoder_decoder:
        start = model.config.decoder_start_token_id
        kw["decoder_input_ids"] = torch.tensor([[start]], device=model.device)
    logp = model(**kw).logits[0, -1].float().log_softmax(-1)
    grad, = torch.autograd.grad(logp[tok.eos_token_id], emb)
    order = grad[0].float().norm(dim=-1).argsort(descending=True).tolist()
    spans = [offsets[i] for i in order if offsets[i][1] > offsets[i][0]][:top]
    return [p for a, b in spans for p in range(a, b) if text[p].isalnum()]


def score(model, tok, text, recorder, max_new_tokens, route_weight):
    recorder.reset()
    _, new = generate(model, tok, text, max_new_tokens)
    s = new.numel() / max_new_tokens
    return s + route_weight * recorder.concentration()


def search(model, tok, text, recorder, max_new_tokens, budget=5, beam=3,
           candidates=16, route_weight=0.5, guided=True, seed=0):
    """Beam search over edits.

    guided=True, route_weight>0 : the proposed routing-aware attack
    guided=True, route_weight=0 : output-length-only ablation
    guided=False                : same objective, random positions (black-box)
    """
    rng = random.Random(seed)
    best = (score(model, tok, text, recorder, max_new_tokens, route_weight), text)
    frontier = [best]
    for _ in range(budget):
        pool = {}
        for _, cur in frontier:
            positions = salient_positions(model, tok, cur) if guided else []
            positions = positions or [i for i, c in enumerate(cur) if c.isalnum()]
            if not positions:
                continue
            for _ in range(candidates // len(frontier) or 1):
                new = edit(cur, rng.choice(positions), rng)
                if new.strip() and new not in pool:
                    pool[new] = score(model, tok, new, recorder, max_new_tokens, route_weight)
        if not pool:
            break
        frontier = sorted(((s, t) for t, s in pool.items()), reverse=True)[:beam]
        best = max(best, frontier[0])
    return best[1]


def random_edits(text, budget=5, seed=0):
    """Control: the same edit budget with no search."""
    rng = random.Random(seed)
    for _ in range(budget):
        positions = [i for i, c in enumerate(text) if c.isalnum()]
        if not positions:
            break
        text = edit(text, rng.choice(positions), rng)
    return text
