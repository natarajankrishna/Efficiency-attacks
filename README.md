# Routing-Aware Efficiency Attacks on Sparse Transformers

Can a few character edits make an "efficient" Transformer slow and power-hungry?
This project studies that question with a white-box attack (at most 5 character edits per input)
that combines an **output-length** objective with a **routing** objective.

## Why it matters
Sparse models save compute by sending each token to only part of the network. If an input can
push up the work done, one request can cost more time and energy, which affects serving capacity.

The catch: with fixed top-k routing, compute per token is largely constant. Extra cost has to come
from **longer outputs** or, when experts are split across devices, **expert load imbalance**.
This project measures both instead of assuming routing is the cause.

## Method
```mermaid
flowchart LR
    A[Clean input] --> B[Rank tokens by<br>end-of-sequence gradient]
    B --> C[Character edits:<br>swap, delete, insert, substitute]
    C --> D[Score candidates on<br>the real model]
    D --> E[Beam search<br>keep best 3]
    E -->|up to 5 edits| B
    E --> F[Measure latency<br>and GPU energy]
```

`score = output tokens / limit + 0.5 × busiest-expert share`

| Setting | Value |
|---|---|
| Access | White-box (gradients and router outputs) |
| Edit budget | 5 character operations per input |
| Search | Beam width 3, about 16 candidates per step |
| Decoding | Greedy, at most 128 new tokens |
| Timing | 1 warm-up, median of 5 runs, GPU synchronized |
| Energy | NVIDIA NVML energy counter |

## Models

| Model | Checkpoint | State |
|---|---|---|
| Switch | `google/switch-base-8` | Implemented |
| Sparse MoE | `deepseek-ai/deepseek-moe-16b-base` | Implemented |
| Mixture-of-Depths | `meta-llama/Llama-2-7b-hf` | Implemented |

## Comparisons

| Method in code | Purpose |
|---|---|
| `clean` | Reference |
| `random_edits` | Same budget, no search |
| `black_box_search` | Same objective, random edit positions |
| `length_only` | Ablation without the routing term |
| `routing_aware` | Full method |

Planned baselines: adapted **GradAuto** (dynamic-network energy attack), **DeepWordBug**
(character-level robustness attack) and **NMTSloth** (output-length attack).

## Goals and results

| Metric (attacked vs. clean) | Measured | 
|---|---|---|
| Median end-to-end latency | 1.6×–2.3× | 
| Median energy per request | 1.4×–2.2× | 
| Latency amplification vs. best adapted baseline, each model | 15% higher | 

## Quick start
```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                                  
python scripts/run.py scripts/switch.yaml --limit 3        
python scripts/summarize.py results/switch.jsonl
```
The summary table reports latency, energy, input-token and output-token ratios per method.
`results/*.jsonl` keeps every edited input and its raw measurements.
The DeepSeek config enables `trust_remote_code`; review that code and pin a revision first.

## Repository layout
```
src/effattack/   models.py (loading, routing capture), attacks.py, measure.py
scripts/         run.py, summarize.py, model configs
data/            example inputs (3; not an evaluation set)
tests/           smoke test
docs/            review of the original notebooks
notebooks/       original exploratory work 
```

## Limitations
- On one GPU, expert concentration may not affect latency.
- Character edits change tokenization, so read latency alongside token counts.
- Task quality (ROUGE, BLEU, accuracy) is not measured, so robustness is not yet evaluated.
- `switch-base-8` is a span-filling model; fine-tune it before judging task quality.

## Roadmap
1. Run Switch on a held-out set of 500 inputs.
2. Test DeepSeek-MoE, with experts split across GPUs.
3. Add the three adapted baselines and quality metrics.
4. Add a Mixture-of-Depths model with threshold routing.

## Responsible use
For defensive research on models and systems you are authorized to test.
