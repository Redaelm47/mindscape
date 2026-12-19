# CLAUDE.md: Mindscape

You are working on the school's Slurm GPU cluster with Reda, an engineering student. This file gives you the full context. Also read `README.md` and the notes in `docs/research/` before starting.

## The project

Read what someone sees from their EEG, then generate, live, a world you can walk through.

```
EEG → brain model → description of what the person sees (a vector) → world model → world generated live
```

The description is the meeting point. Each half is trained on its own, without a headset:
- **brain side**, on public data of people looking at images (THINGS-EEG2);
- **world side**, on ordinary videos, with the description computed from the video's own frames.

At demo time, the description computed from an image is swapped for the one decoded from the brain. Later: a headset, imagination, then dreams (nobody has decoded a dream from EEG yet).

## How to work with Reda

- **Talk to him in French**, plainly. He is new to EEG: explain each step in simple words, with no unexplained jargon. Code, commits and files in this repository stay in English.
- **Never give durations** ("1 week", "3 to 6 weeks"…). Give the order of the steps and what each step produces, not how long it takes.
- When there are several options: a **short, simple ranking**, each option testable on its own. No long raw lists.
- **No LaTeX**: write formulas in plain text or Unicode.
- Before anything heavy or irreversible (large download, job on many GPUs, deleting data), say what you are about to do and wait for his go-ahead.

## Repository rules

- **Never push** keys, tokens or secrets, nor EEG data, model weights, checkpoints, Python environments or large files. `.gitignore` already excludes them: keep it up to date. This repository is public.
- Data and weights live in a working directory on the cluster, outside the repository. Check free space and quotas before downloading.
- Results: small Markdown tables in `results/`, with the exact command, model, train/test split and date.

## Hardware

Available for this project: **3 H100, 2 L40S, maybe 2 H200, and some RTX cards**. Check partitions with `sinfo`, and run heavy work as `sbatch` jobs, never on the login node.

Planned split:
- **RTX or L40S**: the brain models (all under 400M parameters).
- **H100 (+ H200)**: training the module that connects the brain to EVOKE.
- **1 H200**: EVOKE for the demo (about 17 frames/s, close to live; perfect real time takes 5 H200).

## Decisions already made (and why)

| Role | Choice | Why | Links |
|---|---|---|---|
| Reference brain model | **NeuroPlato** base (91.7M, Apache-2.0, Dec 2026) | Built for vision, best reported scores. **Inference only**: training code is due "after paper acceptance". | [GitHub](https://github.com/NeuroPlato/NeuroPlato), [HF](https://huggingface.co/NeuroPlato/neuroplato-base), [paper](https://arxiv.org/abs/2612.24909) |
| Brain model we adapt, #1 | **REVE** (BRAIN team, IMT Atlantique) | Full code: pretraining (`src/train.py`) and downstream training (`src/dt.py`, modes `lp`, `ft`, `lp+ft`). Accepts any electrode layout. | [GitHub](https://github.com/elouayas/reve_eeg), [HF](https://huggingface.co/brain-bzh/reve-base) |
| Brain model we adapt, #2 | **Universal Brain Model** by Meta (code MIT, weights CC BY-NC 4.0, Dec 2026) | First on NeuralBench-EEG. Its pretraining already includes predicting DINOv2 features of seen images. Pretraining code already supports Slurm. | [GitHub](https://github.com/facebookresearch/universal-brain), [HF](https://huggingface.co/facebook/universal-brain-base) |
| Benchmark | **NeuralBench** (Meta, MIT) | Already has the EEG → image task on THINGS-EEG2 and compares frozen, probed and fine-tuned models under one protocol. | [GitHub](https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo) |
| World model | **Alaya-EVOKE / Evoke-Turbo** (14B, Apache-2.0, Aug–Sep 2026) | Best quality and stability over an hour on WBench-Long. Prompt can be replaced every 1.5 s. Training scripts released. 384×640 at 24 frames/s. | [GitHub](https://github.com/AlayaLab/Evoke), [HF](https://huggingface.co/AlayaLab/Evoke-Turbo) |
| Backup world models | WorldCrafter (TencentARC, academic licence), ABot-World Iris (5B, one GPU), Waypoint-1.5 (1.2B, one GPU) | Lighter or less complete. | see `docs/research/world_models_2026.md` |

**Ruled out:** HY-World (all versions): its licence excludes the European Union, so it cannot be used in France. Atlas (World Labs): paid, weights announced for early 2027. A world model trained from scratch: worse-looking than existing ones, and not the new part of the project.

## Already done

NeuroPlato was tested on a laptop with the bundled example (`things-eeg2/sub-01`, 24 images to find among 200, chance = 0.5 %):

| What the model gets | Right image 1st | Right image in top 5 |
|---|---|---|
| 1 viewing | 25 to 33 % | 58 to 67 % |
| average of 4 viewings | 67 % | 96 % |
| average of 80 viewings | 96 % | 100 % |
| shuffled signals (control) | 0 to 4 % | 0 to 8 % |

Its output is a 1,024-number vector in the space of the OpenCLIP ViT-H/14 image encoder. See `results/neuroplato_mac.md`.

## Your mission now (in order)

**A. Prepare THINGS-EEG2 once, for every model.**
- Data: [OSF](https://osf.io/3jk45/), 10 people, 63 electrodes. Training: 16,540 images seen 4 times. Test: 200 images seen 80 times.
- NeuroPlato's preprocessing (paper, section 4.2): epoch the raw recordings from −0.2 to 1.0 s around image onset at 250 Hz; correct the pre-stimulus baseline; keep the 0–1 s window (250 samples); then **whiten the channels separately for each session**, using the covariance of the post-stimulus training samples of that session, without labels. The whitening is part of the method: the bundled subject card has `alignment=None`, so it must be computed.
- So the training recordings are needed too, not only the test ones. Check space before downloading, and propose the download plan to Reda first.

**B. Full NeuroPlato test.** All 200 images × all 10 people, at 1, 4 and 80 viewings, plus the shuffled control. Compare with the reported numbers (96.3 % at 80 viewings, 34.0 % at 1 viewing, 25.9 % for people never seen in training).

**C. Adapt REVE and Meta UBM to the same task, with the same train/test split.**
- Simplest first: frozen backbone + a small output head (attentive pooling, then a projection), trained with a contrastive loss towards the image descriptions.
- Then: retrain the last blocks, or add LoRA adapters.
- Finally, if useful: full fine-tuning.
- Target: the OpenCLIP ViT-H/14 space (the same as NeuroPlato, convenient for what comes next), plus DINOv2-large if NeuralBench already does it.
- Meta example: `pip install neuralbench`, then `neuralbench eeg lite -m universal_brain_eeg -w frozen_no-agg_attentive lpft_no-agg_attentive`.

**D. Final table.** Model | right image 1st at 1 viewing | in top 5 | person never seen | shuffled control. Keep the best **of the models we can modify** (REVE or Meta) for what follows; NeuroPlato stays the score to beat.

**Then (do not start without Reda's go-ahead):** run Evoke-Turbo as is on one H200, then drive it from the brain through its text prompt, then train a small module (zero-initialised, like WorldCrafter's camera branch) that feeds it the description directly.

## Rigour rules (always)

1. **Shuffled control on every test**: pair the signals with the wrong images; the score must fall back to chance. Otherwise there is a leak or a bug. (Known precedent: a 2017 EEG dataset where models recognised the recording time, not the image.)
2. **Same train/test split for every model**, and never look at the test set to tune anything.
3. **The single-viewing score is the real score** of the project (live, you only see once). 80-viewing scores are only a sanity check.
4. For every number, say where it comes from: measured by us, or reported by the authors.
5. Licences: read the licence file before using a new model (Tencent licences often exclude the EU).

## Research notes

- `docs/research/brain_models_2026.md`: brain models, published scores, Meta, dreams, headsets.
- `docs/research/world_models_2026.md`: late-2026 world models compared, licences, how to plug in a description.
- Other files in `docs/research/`: Tesla Reality View, World Labs Atlas, driving and real-time world models, feasibility. They come from the project's first idea (a Reality View for cars) and remain useful background.
