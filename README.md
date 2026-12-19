# Mindscape

**Read what someone sees from their EEG, and turn it into a world you can walk through, live.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![EEG](https://img.shields.io/badge/EEG-THINGS--EEG2-6E40C9)
![World model](https://img.shields.io/badge/World_model-Alaya--EVOKE-0D9488)
![Status](https://img.shields.io/badge/Status-research_in_progress-orange)

A person looks at something. Electrodes on their scalp pick up how their brain reacts. A brain foundation model turns that signal into a description of what they saw, and a real-time world model generates a world from that description, frame by frame, that you can move through with a keyboard. The brain sets what the world looks like; the world model keeps it alive.

The same idea as Tesla FSD v15's Reality View, which renders the world around the car from what its cameras see, except the camera here is a human brain.

## How it works

```
EEG ──► brain model ──► description ──► world model ──► a world you walk through
        NeuroPlato        one vector       Alaya-EVOKE      generated live,
        REVE · Meta UBM   (CLIP space)                      frame by frame
```

The description in the middle is the meeting point. Each half is trained on its own, without a headset:

- **Brain side:** public recordings of people looking at images (THINGS-EEG2: 10 people, 63 electrodes, 16,540 training images, 200 test images seen 80 times each). The brain model learns to output the description of the image the person saw.
- **World side:** ordinary videos. The description is computed from the video's own frames, so the world model learns "description → world" with no EEG at all.
- **At demo time:** the description computed from an image is swapped for the one decoded from the brain.

Seeing comes first. Imagination and dreams come later: nobody has decoded a dream from EEG yet.

## Status

| Step | State |
|---|---|
| 1. NeuroPlato on a laptop (bundled example: 1 person, 24 images) | done |
| 2. Full test (200 images × 10 people), REVE and Meta UBM adapted to the same task | next |
| 3. Keep the best brain model we can modify | |
| 4. Evoke-Turbo on one H200, driven by the brain through its text prompt | |
| 5. A small module that feeds the description to EVOKE directly | |
| 6. Headset, per-person calibration, live demo | later |
| 7. Imagination, then dreams | stretch goal |

## First result

The model gets the brain signal and must pick the image the person saw out of 200 candidates. Chance is 0.5 % for first place.

| What the model gets | Right image ranked 1st | Right image in top 5 |
|---|---|---|
| **a single viewing** (what a live system sees) | 25 to 33 % | 58 to 67 % |
| average of 4 viewings | 67 % | 96 % |
| average of 80 viewings | 96 % | 100 % |
| shuffled signals (control) | 0 to 4 % | 0 to 8 % |

NeuroPlato base, on CPU (Apple M4), bundled example `things-eeg2/sub-01` (24 query images). Details in [`results/neuroplato_mac.md`](results/neuroplato_mac.md), script in [`scripts/neuroplato_mac_check.py`](scripts/neuroplato_mac_check.py).

Its misses are close in meaning: bok choy → lettuce, bun → meatloaf, aircraft carrier → sailboat. From one viewing, EEG gives the gist of what someone sees, not the exact picture.

**The control matters.** Every test also pairs each brain signal with the wrong image; the score must fall back to chance. If it does not, the model is reading something other than the brain. That has happened before: a widely cited 2017 EEG dataset turned out to let models recognise *when* a trial was recorded rather than *what* was shown.

## Choices so far

| Role | Model | Why |
|---|---|---|
| Brain model, reference | [NeuroPlato](https://github.com/NeuroPlato/NeuroPlato) (Dec 2026, Apache-2.0) | Built for vision, best reported scores. Inference only: its training code is not released yet. |
| Brain model we adapt | [REVE](https://github.com/elouayas/reve_eeg) (BRAIN team, IMT Atlantique) | Full pretraining and fine-tuning code; works with any electrode layout. |
| Brain model we adapt | [Universal Brain Model](https://github.com/facebookresearch/universal-brain) (Meta, Dec 2026) | First on NeuralBench-EEG; already learned to predict image features during pretraining. Code MIT, weights CC BY-NC 4.0. |
| Benchmark | [NeuralBench](https://github.com/facebookresearch/neuroai/tree/main/neuralbench-repo) (Meta) | Same EEG → image task, same split, for every model. |
| World model | [Alaya-EVOKE / Evoke-Turbo](https://github.com/AlayaLab/Evoke) (14B, Apache-2.0) | Best quality and least drift over an hour on WBench-Long; its prompt can change every 1.5 s; training scripts released. |

**Ruled out:** HY-World (its licence excludes the European Union), World Labs' Atlas (paid API, weights announced for early 2027), and training a world model from scratch (it would look worse than open ones, and it is not the new part of the project).

## Repository layout

```
CLAUDE.md          context, rules and next steps for Claude Code on the GPU cluster
PROMPT.md          the message that starts a session on the cluster
docs/research/     source notes: brain models, world models, Tesla Reality View, World Labs
results/           measured results, one file per run
scripts/           test scripts
```

Data, model weights and Python environments never go in the repository.

## License

MIT. Models and datasets keep their own licences: check each one before use.
