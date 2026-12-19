# Starting prompt for Claude on the cluster

Paste the block below into Claude Code on the cluster, once the repository is cloned.

---

```text
We are working on Mindscape: read what someone sees from their EEG, then generate, live, a world you can walk through.

1. Read CLAUDE.md, README.md, then docs/research/brain_models_2026.md and docs/research/world_models_2026.md.
2. Tell me in 5 simple lines what you understood of the project and of your mission (steps A to D in CLAUDE.md).
3. Look at what we have on the cluster, without starting anything heavy: partitions and GPUs (sinfo), free space and quotas where the data will go, Python and CUDA versions.
4. Propose a plan for step A (preparing THINGS-EEG2): which files to download, how much they weigh, where to put them, and how to reproduce NeuroPlato's preprocessing. Wait for my go-ahead before downloading.

Answer me in French, plainly, without durations, and explain each step as if I were new to EEG.
```
