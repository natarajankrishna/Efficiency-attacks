# Issues in the original notebooks

These affect any number taken from them. The originals are kept unchanged in `notebooks/original/`.

## DeepSeek-MoE
- `MoEGate` returns expert indices first. The code treats them as probabilities and takes `topk`
  of the indices, which gives positions, not experts. This is why only experts 0-5 appear.
- Every layer's gate and experts are fed the final hidden states, not that layer's input.
- Parts of the model were offloaded to CPU and disk, so timings include data movement.
- Energy is latency x an assumed 50 W. "FLOPs" is latency x an assumed 10 GFLOP/s.

## Switch
- Summing the router mask over dim 0 groups by token position, not by expert.
- Hooks sit on both `router` and `router.classifier`, so each overwrites shared state.
- Per-expert runs time the whole model on a few tokens, not one expert.
- FLOPs are derived from latency and an assumed rate.

## LLaMA-MoE
- The per-expert loop runs the full model each time, so results are not per expert.
- Energy is an estimate from process CPU use x an assumed 45 W TDP.
- The file contains notebook commands (`!pip`), so it is not runnable as a Python script.
