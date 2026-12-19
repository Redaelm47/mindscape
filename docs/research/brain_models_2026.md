# Brain foundation models and EEG → image / video decoding (state on 19 Dec 2026), for a "brain → live world" project

Scope note: all dates checked against arXiv / GitHub / Hugging Face (HF) metadata on 19 Dec 2026. "Confirmed" = read on a primary page (paper, model card, repo, official challenge page). "Claim" = self-reported by the authors, not independently replicated. Numbers in search-engine snippets that I could not open are marked "(snippet only)".

Key vocabulary used below:
- "200-way top-1": THINGS-EEG2 zero-shot retrieval among the 200 test images (chance 0.5 %); top-5 chance 2.5 %.
- "Averaged" = the 80 test repetitions of each image are averaged before decoding (standard in papers). "Single-trial" (k = 1) = one 1-s EEG epoch, which is what a live system gets.
- "Within-subject" = same people in train and test (only the test images are new). "Cross-subject" = new people.

## 1. Which EEG foundation models exist today, and how do they compare (date, size, data, weights, licence, montage flexibility, visual decoding)?

### Takeaway
Three models stand out for a visual-decoding project in Dec 2026: REVE (Brain-BZH, open weights, any montage, the backbone most used by top teams of the 2026 EEG-to-image challenge), Meta's Universal Brain Model (released 9 Dec 2026, #1 on NeuralBench-EEG, pretrained partly to predict DINOv2 image features, non-commercial weights) and NeuroPlato (15 Dec 2026, a visual-specific brain model, Apache-2.0, best claimed single-trial THINGS-EEG2 score but brand new and unreplicated). Older generic models (LaBraM, CBraMod, EEGPT, NeuroLM) are open and cheap baselines but were not designed or reported for image decoding; several late-2026 papers show EEG foundation models are only marginally better than well-tuned non-EEG baselines.

### Cited Findings

**REVE (Brain-BZH)**
- Paper: arXiv 2510.21585 (24 Oct 2025), NeurIPS 2025. Authors: El Ouahidi, Lys, Thölke, Farrugia, Pasdeloup, Gripon, Jerbi, Lioi. Masked-autoencoder pretraining on >60,000 h of EEG from 92 datasets / 25,000 subjects; key novelty = 4D positional encoding (3D electrode coordinates + time) so it accepts any electrode layout and any length — [arXiv](https://arxiv.org/abs/2510.21585); [NeurIPS page](https://neurips.cc/virtual/2025/poster/117334)
- Model card: reve-base = 69.2 M parameters; input (batch, channels, time) at 200 Hz + electrode positions from a separate `brain-bzh/reve-positions` bank looked up by electrode name; developers "BRAIN team and UdeM" — [HF reve-base](https://huggingface.co/brain-bzh/reve-base)
- Sizes on HF (API, 19 Dec 2026): reve-base 69.2 M (created 26 Nov 2025), reve-large 390.0 M (created 28 Nov 2025), reve-small (created 3 Nov 2026); `gated=False` for base and large — [HF API reve-large](https://huggingface.co/api/models/brain-bzh/reve-large); [HF author listing](https://huggingface.co/api/models?author=brain-bzh)
- Licence: "REVE Responsible Use License v1.0", allows research, commercial, educational and personal use; prohibits privacy intrusion, re-identification, non-consensual surveillance/profiling and discriminatory uses — [HF reve-base](https://huggingface.co/brain-bzh/reve-base). Code repo licence: MIT — [GitHub elouayas/reve_eeg](https://github.com/elouayas/reve_eeg)
- Gating conflict: Meta's NeuralBench docs say access to brain-bzh checkpoints "requires agreeing to the authors' data usage terms" (snippet only) — [NeuralBench REVE page](https://facebookresearch.github.io/neuroai/neuralbench/models/reve.html); contradicted by the HF API which reports `gated=False` on 19 Dec 2026 — [HF API](https://huggingface.co/api/models/brain-bzh/reve-base). NeuralBench also warns that some REVE pretraining datasets overlap its evaluation tasks, so some scores may be inflated (snippet only) — same NeuralBench page.
- Self-reported downstream results are on clinical/BCI tasks (TUAB 0.832, TUEV 0.676, PhysionetMI 0.648, BCICIV2a 0.640, FACED 0.565, ISRUC 0.782…), none on visual decoding — [HF reve-base](https://huggingface.co/brain-bzh/reve-base)
- Visual decoding (third party): on THINGS-EEG2 (NeuralBench Table 1 as reproduced by the challenge), a frozen REVE + probe reaches top-5 = 84.75 ± 0.38 % vs EEGNet 28.13 ± 0.14 % and chance 2.22 %; REVE listed there as "14 M" params, 0.5 GPU-h for the probe — [Challenge participant guide](https://neural-interfaces26.github.io/participant-guide.html)
- In the 2026 EEG-to-image challenge, many top sealed-phase entries declare REVE fine-tunes or ensembles (e.g. "Ensemble of 12 fine-tuned REVE-base… Alljoined-1.6M, +THINGS-EEG2…", "REVE … + REVE-large", "REVE-base E10 last-two-block SoftCLIP") — [Challenge leaderboard data](https://neural-interfaces26.github.io/leaderboard.html)

**Universal Brain Model (UBM, Meta FAIR Brain & AI) — see also Q2**
- One model for EEG, MEG, iEEG, fMRI, fNIRS; released sizes xtiny 1.6 M, tiny 5.3 M, small 21 M, base 85 M encoder (130 M with input projection); large 308 M "coming soon"; released v0.1 checkpoints trained on a subset of studies — [GitHub README](https://github.com/facebookresearch/universal-brain)
- NeuralBench-EEG overall score (mean normalized score): UBM 46.9, NeuroRVQ 44.2, REVE 42.0, LaBraM 40.5, DIVER-1 40.4, ST-EEGFormer 40.0, CBraMod 39.8, SimpleConv 37.8, BrainOmni 37.3, EEG-DINO 36.8 — [UBM paper, Fig. 3a](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf). Caveat: one press analysis says the top scores come from the unreleased Large model — [letsdatascience](https://letsdatascience.com/news/meta-releases-universal-brain-model-for-five-brain-recording-f51afb35)

**NeuroPlato (new, visual-specific)**
- arXiv 2612.24909, submitted 15 Dec 2026, "A foundation model of visual brain activity across modalities and species" (Dongyang Li, Fan Ye, Liyuan Wang, Xiaoxuan Jia). Pretrained on 4.4 M trials, 119,000 images, 12 human + macaque datasets (EEG, MEG, fMRI, MUA, LFP); 98 individuals, 15 held out; four sizes from 2.6 M to 160.7 M params + a 377 M model — [arXiv abs](https://arxiv.org/abs/2612.24909); [arXiv HTML](https://arxiv.org/html/2612.24909)
- THINGS-EEG2 200-way top-1: 96.3 % repetition-averaged, 34.0 % single-trial, 25.9 % for held-out individuals (chance 0.5 %); UBM under the same shared protocol: 74.2 % averaged and 16.6 % single-trial (UBM's native pipeline) — [arXiv HTML](https://arxiv.org/html/2612.24909) (claim by NeuroPlato authors)
- Architecture: per-modality tokenizers + "sensor attention" for different sensor layouts, 8 shared multimodal attention blocks, projection heads aligned to a frozen vision transformer; image reconstruction through a neural conditioner + frozen diffusion model (2-way CLIP identification 82.6 % on THINGS-EEG2) — [project page](https://neuroplato.github.io); [arXiv HTML](https://arxiv.org/html/2612.24909)
- Release: GitHub repo created 13 Dec 2026, Apache-2.0 — [GitHub NeuroPlato](https://github.com/NeuroPlato/NeuroPlato); HF neuroplato-base 91.7 M params, Apache-2.0, not gated, created 16 Dec 2026 — [HF](https://huggingface.co/NeuroPlato/neuroplato-base)
- Compared against NICE, ATM-S, EEGNet, UBP, LaBraM, CBraMod, UBM; REVE is not mentioned — [arXiv HTML](https://arxiv.org/html/2612.24909)

**Older generic EEG foundation models (all have open weights)**
- LaBraM: ICLR 2024 spotlight; 5.8 M params (base), 16 datasets, ~2.5 K h (per NeuralBench); code MIT — [GitHub](https://github.com/935963004/LaBraM); [NeuralBench model list](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)
- CBraMod: ICLR 2025, "criss-cross" attention; 4.9 M params, pretrained on TUEG (per NeuralBench); code MIT; weights on HF (`weighting666/CBraMod`, HF licence tag apache-2.0) — [GitHub](https://github.com/wjq-learning/CBraMod); [HF API](https://huggingface.co/api/models/weighting666/CBraMod); [NeuralBench model list](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)
- EEGPT: NeurIPS 2024; README says 10 M params (NeuralBench lists 25.3 M — different variant/count), checkpoint trained on 58 channels, 256 Hz, 4 s windows, downloadable from figshare; licence Apache-2.0 — [GitHub](https://github.com/BINE022/EEGPT); [NeuralBench model list](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)
- NeuroLM: ICLR 2025 (Jiang, Wang, Lu, Li); EEG treated as a "foreign language" (VQ tokenizer + LLM); largest variant NeuroLM-XL 1.7 B params; ~25,000 h of EEG — [arXiv 2409.00101](https://arxiv.org/abs/2409.00101); weights on HF `Weibang/NeuroLM`, code MIT — [GitHub](https://github.com/935963004/NeuroLM)
- ERP-FM: arXiv 2609.32796 (Sept 2026), DL4mHealth group; first FM specific to event-related potentials; single-channel temporal tokens + electrode-coordinate embeddings, mixed masked autoencoding on a 38-dataset single-trial ERP corpus; evaluated vs 17 methods on 12 ERP/clinical datasets (no visual image decoding seen) — [arXiv](https://arxiv.org/pdf/2609.32796); [GitHub README](https://github.com/DL4mHealth/ERP-FM). GitHub reports no standard licence (NOASSERTION) — [GitHub API](https://api.github.com/repos/DL4mHealth/ERP-FM)
- Other 2025–2026 EEG FMs catalogued by NeuralBench: NeuroRVQ (5.9 M), LUNA (40.4 M), CodeBrain (15.2 M), EEG-DINO (33.8 M), DIVER-1 (50.6 M), Brain-OF (47.5 M, EEG+MEG+fMRI, 2026), STEEGFormer (85.2 M, 2026), BrainOmni (31.8 M, EEG+MEG) — [NeuralBench model list](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)

**Evidence that EEG-specific pretraining helps only modestly**
- NeuralBench white paper (Banville, d'Ascoli, King et al., 8 May 2026): "current foundation models only marginally outperform task-specific models" — [arXiv 2605.08495](https://arxiv.org/abs/2605.08495)
- "Your Vision Foundation Model Is Secretly an EEG Foundation Model" (12 Nov 2026): EEG rendered as images into a frozen DINOv3 ViT-B beats seven EEG FMs on 8 clinical/sleep/affective/BCI datasets (mean rank 1.3 vs 2.9 for REVE, the strongest baseline); not a visual-stimulus decoding study — [arXiv 2611.17031](https://arxiv.org/abs/2611.17031v1)
- ConvNeXt-Tiny with no EEG pretraining beats the best published EEG-FM reference on 8 of 12 benchmarks (snippet only) — [arXiv 2612.03068](https://arxiv.org/html/2612.03068)
- Counterpoint for video decoding: an encoder initialised from an EEG FM scales ~1.6× faster per doubling of subjects than random init; below ~50 subjects no model beats an untrained encoder (Truong, Kokate, Delorme; Oct–Dec 2026; FM not named on abstract page) — [arXiv 2610.09287](https://arxiv.org/abs/2610.09287)

### Inferences
- For "compare several FMs" the meaningful trio is REVE (base/large) vs Universal Brain Model (base) vs NeuroPlato (base): they are the three that accept arbitrary montages, have open weights, and have some visual-decoding evidence. LaBraM / CBraMod / EEGPT are fine as cheap extra baselines but have fixed-ish input assumptions and no visual-decoding track record.
- REVE's authors (Gripon, Lioi, Pasdeloup, Farrugia) are, to my knowledge, from the BRAIN team of IMT Atlantique (Brest) — "brain-bzh" — which may be the "Brain" group the student mentions at school. Not verified on a page during this session; worth checking because it would mean direct access to REVE's authors.
- REVE's licence is the most permissive of the three (commercial use allowed); UBM weights are CC BY-NC (fine for a school project, not for a product).
- NeuroPlato's single-trial number (34.0 %) is the highest I found but is four days old, self-reported, and its comparison table omits REVE; treat as "to be reproduced".

### Gaps
- No REVE paper result on visual decoding; the 84.75 % top-5 comes from NeuralBench via the challenge page, protocol = within-subject, likely with repetition averaging ("subject-aggregated"); I could not read NeuralBench Table 1 itself.
- LaBraM large/huge sizes and pretraining hours of CBraMod were not re-verified on primary pages here.
- No head-to-head single-trial THINGS-EEG2 comparison of REVE vs UBM vs NeuroPlato under one protocol was found.

## 2. What has Meta (FAIR Brain & AI, Jean-Rémi King) released, is it open source, and is it useful for EEG → image?

### Takeaway
The "open-source Meta brain thing" is most likely either TRIBE v2 (March 2026, predicts fMRI from video/audio/text — an encoder, not a decoder) or, much more relevant here, the Universal Brain Model released 9 Dec 2026 (code MIT, weights CC BY-NC 4.0), plus its benchmark NeuralBench (MIT). UBM is directly usable for EEG → DINOv2 image embeddings; TRIBE v2 is not a decoder and is fMRI-only.

### Cited Findings

**Universal Brain Model (Dec 2026)**
- GitHub repo `facebookresearch/universal-brain` created 9 Dec 2026, last push 15 Dec 2026, MIT code licence; weights CC BY-NC 4.0; `pip install universal-brain`; weights download from HF "with no login" — [GitHub README](https://github.com/facebookresearch/universal-brain); [GitHub API](https://api.github.com/repos/facebookresearch/universal-brain)
- Paper "Universal Brain Model: a unified architecture to scale with human brain activity", Banville, d'Ascoli, Dahan, … King (Meta FAIR Brain & AI + Rothschild, Inria/CEA, ENS, UCSD/SCCN, Donders, Emotiv, etc.): >100,000 h from >35,000 individuals; EEG 42.3 k h, MEG 1.6 k h, iEEG 61.1 k h, fMRI 6.5 k h, fNIRS 1.5 k h; compared with 60 models on NeuralBench (74 tasks); first on every device, top-3 on 73 % of task–device pairs — [UBM paper PDF](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)
- Pretraining = masked reconstruction (75 % of brain tokens masked) AND prediction of stimulus features: Llama-3.2-3B (text), w2v-BERT 2.0 (speech), DINOv2 (images/video); released base checkpoint uses 61 k h — [HF model card](https://huggingface.co/facebook/universal-brain-base)
- EEG input contract: 200 Hz, 0.1–75 Hz band-pass, notch 50/60 Hz, robust scaling, 8-s windows, one token = 0.5 s of one channel, channels described by 3D MNI305 positions (so any montage); stimulus targets at 20 Hz including DINOv2-large (1,024-d) — [GitHub README](https://github.com/facebookresearch/universal-brain)
- Image decoding in the paper: fine-tuned to predict the DINOv2 embedding of the seen image, retrieval among 100 test images on NOD-EEG / NOD-MEG / NOD-fMRI: top-1 = 6.6 % (EEG), 5.4 % (MEG), 15.9 % (fMRI), chance 1 %; beats NeuroRVQ on EEG (5.2 %), Brain-OF on MEG (3.7 %), CortexMAE-F on fMRI (13.8 %), McNemar p < 0.001 — [UBM paper, Fig. 5a and text](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf). NOD shows each image to only one subject, so this split holds out both people and images — [NeuralBench image task](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/image.html)
- Other UBM results: MEG typing char accuracy 0.71 vs 0.63 for Brain2Qwerty v1 (23 participants); seizure detection 75 % vs 60 % for SeizureTransformer at 1 false alarm/h; sleep staging balanced acc 0.79 vs 0.69 with a linear probe on the frozen model — [UBM paper](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)
- Tutorials run on CPU in minutes (EEG/MEG decoding on MNE sample data, iEEG, fNIRS, fMRI) — [GitHub README](https://github.com/facebookresearch/universal-brain)

**NeuralBench (Meta, open benchmark)**
- arXiv 2605.08495 (8 May 2026); code in `facebookresearch/neuroai` (MIT, created Apr 2026); now covers EEG, MEG, iEEG, fMRI, fNIRS; 40 foundation + 23 task-specific models catalogued — [arXiv](https://arxiv.org/abs/2605.08495); [GitHub API neuroai](https://api.github.com/repos/facebookresearch/neuroai); [models](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)
- EEG "Image decoding" task: default dataset NOD-EEG (Zhang2025, 19 participants, ImageNet photos), alternatives `--dataset gifford2022` (THINGS-EEG2), `grootswagers2022human` (THINGS-EEG1), `xu2024alljoined`, `xu2025alljoined` (Alljoined-1.6M); target = frozen `facebook/dinov2-large` embedding (1,024-d, layer 2/3, mean tokens); CLIP contrastive loss; metric = retrieval AUC (0.5 chance), window 0–1 s after image onset — [NeuralBench image task](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/image.html)
- EEG "Video decoding" task: EEG Moments (Gifford2026, 6 participants, 128 ch, 1,102 3-s videos), target V-JEPA 2 ViT-L features, 0–2 s window — [NeuralBench video task](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/video.html)
- NeuralBench also lists an EEG "Perception vs. imagination classification" task and "Mental imagery classification" — [EEG task index](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/index.html)
- Adaptation strategies selectable from the CLI (`-w`): frozen probe, LoRA, full fine-tuning; example `neuralbench eeg lite -m universal_brain_eeg -w frozen_no-agg_attentive lpft_no-agg_attentive` — [Track 1 guide](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html); [UBM README](https://github.com/facebookresearch/universal-brain)

**TRIBE v1 / v2 (brain encoding, fMRI)**
- TRIBE v1 (d'Ascoli, Rapin, Benchetrit, Banville, King): trimodal (text/audio/video) fMRI encoder, 1st of 263 teams at Algonauts 2025 — [arXiv 2507.22229](https://arxiv.org/abs/2507.22229); [Algonauts winners analysis](https://arxiv.org/html/2508.10784)
- TRIBE v2 released ~26 Mar 2026; predicts fMRI responses to video/audio/text; HF README licence CC-BY-NC-4.0; text encoder needs gated Llama-3.2-3B — [HF facebook/tribev2 README](https://huggingface.co/facebook/tribev2/blob/main/README.md); GitHub repo created 24 Mar 2026 (licence field NOASSERTION) — [GitHub API](https://api.github.com/repos/facebookresearch/tribev2). Training data reported as 1,117.7 h fMRI from 720 subjects (secondary source) — [The Rundown](https://www.therundown.ai/tools/tribe-v2)
- TRIBE v2 used as a data generator: "Boosting Brain-to-Image Decoding with TRIBE v2 Data Augmentation" (Benchetrit, Careil, Dahan, Banville, d'Ascoli, King; 4 Jun 2026, v2 23 Nov 2026), fMRI (NSD 7T, BOLD5000): up to +68 % Top-10 retrieval vs real-data-only decoders — [arXiv 2606.06345](https://arxiv.org/abs/2606.06345)

**Earlier Meta decoding work**
- "Brain decoding: toward real-time reconstruction of visual perception" (Benchetrit, Banville, King; arXiv Oct 2023; ICLR 2024): MEG decoder with ~7× better image retrieval than linear decoders; MEG reconstructions still less precise than fMRI — [arXiv 2310.19812](https://arxiv.org/abs/2310.19812); [Meta blog](https://ai.meta.com/blog/brain-ai-image-decoding-meg-magnetoencephalography)
- Brain2Qwerty v1 (Feb 2025): typing decoded from MEG (CER 32 %) vs EEG (CER 67 %), 35 participants — [arXiv 2502.17480](https://arxiv.org/html/2502.17480v1); [Meta blog](https://ai.meta.com/blog/brain2qwerty-brain-ai-human-communication/). Brain2Qwerty v2 (~1 Jul 2026, MEG) with training code reported as open-sourced; reported metrics differ across outlets (CER 29 % vs WER 39 %) — [The Next Web](https://thenextweb.com/news/meta-brain2qwerty-v2-non-invasive-brain-to-text); [AI Weekly](https://aiweekly.co/node/4916)
- Meta FAIR Brain & AI sponsored Track 2 (BCI decoding) and Meta Reality Labs Track 4 (EMG-to-pose) of the 2026 EEG/EMG Foundation Challenge — [Prizes](https://neural-interfaces26.github.io/prizes.html)

### Inferences
- For EEG → image, the useful Meta release is UBM (+ NeuralBench as the harness to compare it with REVE/LaBraM/CBraMod under one protocol). TRIBE v2 only helps indirectly (simulating fMRI to augment fMRI decoders); it does not read EEG.
- UBM was explicitly pretrained to predict DINOv2 features of what people see, so a DINOv2-space output head is the natural target for it — matching the student's plan of outputting a DINOv2/CLIP embedding.
- Non-commercial licence is fine for a school project; it would block a commercial product.

### Gaps
- No per-task UBM number on THINGS-EEG2 in the UBM paper text I extracted (only NOD-EEG); the 74.2 % / 16.6 % numbers come from the NeuroPlato paper.
- The UBM Large model (the one reportedly behind the headline benchmark scores) is not released yet.
- I did not find a Meta 2026 brain FM other than UBM / TRIBE v2.

## 3. Best current results for EEG → image and EEG → video (averaged vs single-trial), and the EEG/EMG Foundation Challenge 2026 Track 1

### Takeaway
On research-grade EEG (THINGS-EEG2, 63 ch), within-subject 200-way top-1 with 80 averaged repetitions is now 83–96 % in 2026 papers, but on a single trial (what a live system sees) it drops to ~14–20 % for strong retrievers and 34 % for the best new claim (NeuroPlato). On consumer EEG (Alljoined-1.6M, 32-ch Emotiv) single-trial top-1 is ~1.4–2 % (chance 0.5 %), and in the challenge's sealed test (new people + new images + Emotiv) the winner's top-5 was 0.14 % against an undisclosed large gallery, ~5× the from-scratch baseline. Video decoding from EEG remains at the level of coarse semantic categories.

### Cited Findings

**Averaged trials (THINGS-EEG2, within-subject, 200-way)**
- NeuroPlato: 96.3 % top-1 (averaged) — [arXiv 2612.24909](https://arxiv.org/html/2612.24909) (claim)
- NEAR (Cui, Kan, Liu, Wu; HUST; 19 Aug 2026): base retriever 83.4 % at k = 80 repetitions; with gallery anchoring 88.0 %; NEAR 87.6 % — [arXiv 2608.19128](https://arxiv.org/abs/2608.19128)
- "Mid-level visual statistics, not semantic embeddings…" (Delgado Saa, Moffat, McConaghy; 17 Dec 2026): 87.5 % top-1 200-way with mid-level visual targets vs 35.2 % for CLIP ViT-bigG/14 in the same pipeline; 13.8 % on Alljoined-1.6M; averaging/split not stated on abstract page — [arXiv 2612.28299](https://arxiv.org/abs/2612.28299)
- Other 2026 preprints (snippets only, protocols not checked): AttrEcho 94.8 % top-1 intra-subject / 25.3 % inter-subject — [arXiv 2611.09123](https://arxiv.org/pdf/2611.09123); DTHA 92.4 % top-1 — [arXiv 2611.12798](https://arxiv.org/pdf/2611.12798); NeuroBridge 63.2 % — [arXiv 2511.06836](https://arxiv.org/pdf/2511.06836); MindAlign 54.1 % (May 2026) — [arXiv 2605.24523](https://arxiv.org/html/2605.24523v1); structured-target cross-subject LOSO 35.3 % / 65.6 % top-1/top-5 — [arXiv 2609.36971](https://arxiv.org/pdf/2609.36971)
- REVE frozen probe: top-5 84.75 % on THINGS-EEG2 (NeuralBench reference, subject-aggregated) vs EEGNet 28.13 % — [participant guide](https://neural-interfaces26.github.io/participant-guide.html)
- ENIGMA (Alljoined, Feb 2026; averaged test trials): THINGS-EEG2 top-1 22.55 % multi-subject / 27.60 % single-subject (ATM-S 16.20 % / 30.15 %); Alljoined-1.6M 6.00 % (ATM-S 0.73 % / 0.50 %); 2.38 M params for the multi-subject model; ~10 min training per subject on an RTX 3090, fine-tune to a new subject with ~15 min of calibration data, runs on 8 GB GPUs — [arXiv 2602.10361](https://arxiv.org/html/2602.10361v1); code MIT — [GitHub Alljoined/ENIGMA](https://github.com/Alljoined/ENIGMA)

**Single-trial (k = 1) — the number that matters for live use**
- NEAR, THINGS-EEG2 200-way top-1: base 14.0 % (k=1), 43.2 % (k=4), 60.4 % (k=8), 72.5 % (k=16), 83.4 % (k=80); NEAR 19.8 % (k=1), 52.5 % (k=4), 68.5 % (k=8) — [arXiv 2608.19128, Table 1](https://arxiv.org/abs/2608.19128)
- NEAR, Alljoined-1.6M (consumer Emotiv, 200-way within-subject) top-1: base 1.41 % (k=1), 2.85 % (k=4), 14.30 % (k=80); NEAR 1.98 % (k=1), 4.29 % (k=4), 18.84 % (k=80) — [arXiv 2608.19128, Table 1](https://arxiv.org/abs/2608.19128)
- NeuroPlato single-trial 34.0 % top-1; UBM 16.6 % single-trial (native pipeline) — [arXiv 2612.24909](https://arxiv.org/html/2612.24909)
- UBM on NOD-EEG (single presentation, unseen people and images): 6.6 % top-1 among 100 (chance 1 %) — [UBM paper](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)

**EEG/EMG Foundation Challenge 2026 — Track 1 (EEG-to-image), sponsor Alljoined**
- Task: from one EEG epoch (−0.2 to +0.8 s around image onset, resampled to 120 Hz) predict a 1,536-d frozen DINOv2-giant embedding; candidates ranked by cosine similarity; metric Top-5 subject-aggregated (predictions averaged over repeated presentations of the same image within each participant before ranking); tie-break Top-1 — [Scientific FAQ Track 01](https://github.com/neural-interfaces26/2026-competition/blob/main/codabench/pages/scientific_faq_image.md); [leaderboard page](https://neural-interfaces26.github.io/leaderboard.html)
- Sealed test: private 2026 Alljoined cohort of 11 new participants, 32-channel Emotiv montage (same as Alljoined-1.6M), new images; gallery size, repetition counts not disclosed. Public training data: THINGS-EEG1 (50 subj, 63/128 ch), THINGS-EEG2 (10 subj, 63 ch, 87 h), Alljoined-1 (8 subj, 64 ch), Alljoined-1.6M (20 subj, 32 ch, 130 h) — [Tracks & Data](https://neural-interfaces26.github.io/tracks.html); [FAQ](https://github.com/neural-interfaces26/2026-competition/blob/main/codabench/pages/scientific_faq_image.md); [Track 1 NeuralBench guide](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html)
- Sealed leaderboard (updated 19 Dec 2026 11:43 UTC, provisional until reproducibility audit): 1. Lucky Jinx 0.001433; 2. iso_simon 0.001398; 3. cchen847 0.001384; 4. _ares_ 0.001378; 5. jmokim 0.001368 (raw fraction, i.e. 0.14 % top-5); 171 ranked entries, 873 registered — [leaderboard](https://neural-interfaces26.github.io/leaderboard.html)
- Sealed baselines trained from scratch on THINGS-EEG2: EEGNet 0.000269, EEGITNet 0.000328 (organizers: "cohort, montage and retrieval gallery differ from warm-up, so the public scores… are not a direct comparison") — [participant guide](https://neural-interfaces26.github.io/participant-guide.html)
- The top-3 sealed entries carry no model description; REVE-based ensembles are visible lower in the board (e.g. "Ensemble of 12 fine-tuned REVE-base…" 0.001001; "REVE … + REVE-large" 0.001146; a CBraMod entry 0.000799) — [leaderboard JSON](https://neural-interfaces26.github.io/leaderboard.html)
- Warm-up boards on public THINGS-EEG2 test data reached top-5 = 1.0 for several teams (saturated; not counted) — [leaderboard JSON](https://neural-interfaces26.github.io/leaderboard.html)
- Timeline: sealed submissions 5–21 Nov 2026; audit 22–30 Nov; winners celebrated at the NeurIPS 2026 Brain & Body workshop in Sydney, 11–12 Dec; Track 1 has no cash prize but a possible paid Alljoined internship (bar: top-3 > 50 % in the best quartile of subjects) — [leaderboard](https://neural-interfaces26.github.io/leaderboard.html); [prizes](https://neural-interfaces26.github.io/prizes.html)
- A winning-solution paper exists for Track 3 (sleep onset, Muse 4-ch), not Track 1 — [arXiv 2612.09130](https://arxiv.org/abs/2612.09130)

**Reconstruction papers named in the brief**
- D²-FOSA (CVPR 2026; Yu, Shen, Li, Li — Beihang + PLA Air Force Medical Center): Frequency-Oriented Mamba EEG encoder + dual-diffusion latent generator; claims >17 FID better than MB2C on THINGS-EEG; also THINGS-MEG, EEGCVPR40, EEGImageNet; code said to be in supplementary — [CVPR poster](https://cvpr.thecvf.com/virtual/2026/poster/38903); [ChatPaper](https://chatpaper.com/paper/294221)
- SPSC (Lu, Jiang, Su, Zhao; arXiv 6 Nov 2026): zero-shot cross-subject (leave-one-subject-out, 10 subjects) EEG-to-image reconstruction; reports score 0.552 → 0.713 (CLIP) and 0.612 → 0.745 (Alex.5) (metric not named on abstract page); no code link — [arXiv 2611.09380](https://arxiv.org/abs/2611.09380)
- "Shared Vision, Simple Decoding" (10 Dec 2026): one frozen visual backbone + light temporal readers, no neural pretraining, claims SOTA retrieval and reconstruction on EEG/MEG; no numbers in abstract — [arXiv 2612.16287](https://arxiv.org/abs/2612.16287)

**EEG → video**
- SEED-DV (EEG2Video, NeurIPS 2024): 20 subjects, 1,400 2-s clips over 40 concepts (6 blocks train, 1 test) — [MindCine paper](https://arxiv.org/html/2601.18192v2)
- MindCine (Jan 2026): 40-way video-level accuracy 0.179 vs 0.161 for EEG2Video; 2-way 0.818 vs 0.800; SSIM 0.278 vs 0.258 (table extraction partly garbled); compared EEG FMs BIOT, LaBraM, EEGPT, CBraMod, Gram (Gram best); code on GitHub — [arXiv 2601.18192](https://arxiv.org/html/2601.18192v2); [GitHub](https://github.com/KevinZhou6/MindCine)
- EEG Moments (Gifford, Oyarzo, Zonneveld, Sartzetaki, Groen, Cichy; 28 Aug 2026): 6 participants, 128-ch EEG + eye-tracking, 1,102 3-s naturalistic videos with audio — [arXiv 2608.28768](https://arxiv.org/abs/2608.28768); 1,000 train videos × 6 reps, 102 test × 24 reps; NeuralBench video task — [NeuralBench video](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/video.html)
- Video decoding scales log-linearly with number of subjects above ~50 — [arXiv 2610.09287](https://arxiv.org/abs/2610.09287)

### Inferences
- The gap between "headline" papers (85–96 %) and live use is mostly averaging: going from 80 averaged repetitions to one trial divides 200-way top-1 by ~4–6 on research-grade EEG, and consumer EEG adds another ~7–10× drop.
- Very different numbers on the same benchmark (22 % to 96 % averaged) come from protocol and target choices (CLIP final layer vs multi-layer / mid-level / DINOv2 targets, training on averaged vs single trials). Any comparison of FMs must fix the protocol — NeuralBench does that.
- The challenge sealed result (0.14 % top-5, ~5× baseline) is the most realistic signal for "new person + consumer headset + new images": above chance, far from usable image identification.
- For "live", a realistic target is coarse semantic content (category / gist / colour-layout) integrated over several seconds or repeated views, not exact image identity.

### Gaps
- Official Track 1 winners' methods were not published as of 19 Dec 2026 (I found no announcement or write-up; ranks still "provisional").
- Exact sealed gallery size is private, so 0.14 % top-5 cannot be converted to "× chance".
- Single-trial numbers for REVE alone on THINGS-EEG2 were not found.
- I did not verify D²-FOSA's main tables or SPSC's retrieval numbers.

## 4. Dreams and mental imagery: datasets, results, realistic expectations

### Takeaway
There is one open dream-EEG dataset with images (Dream2Image, 129 dream samples from 38 people, images generated with DALL·E 3 from dream reports) and a few small mental-imagery EEG datasets with class labels only. As of Nov 2026 a review found no EEG study that reconstructs imagined images scored against image-level targets, and I found no real EEG dream-content decoding result. Dreams/imagery are a research frontier, not something a fine-tuned perception decoder will do reliably.

### Cited Findings
- Dream2Image (Yann Bellec, arXiv 2510.06252, Oct 2025): 38 participants (Northwestern + Furman), >31 h of dream EEG, 129 samples; each has EEG segments before awakening (T-15, T-30, T-60, T-120 s), raw dream report and an approximate visual reconstruction made with DALL·E 3 (kept if semantic similarity ≥ 3/5); hosted on HF behind a contact-info agreement; authors flag small size and dream-recall variability — [arXiv](https://arxiv.org/abs/2510.06252); [HF dataset](https://huggingface.co/datasets/opsecsystems/Dream2Image)
- Review "Seeing Without Seeing" (Zhang, Liang, Zhou; SIAT-CAS; 10 Nov 2026, searches closed 30 Sep 2026): found no EEG image-level reconstruction of imagery scored against an image target; imagery is "coarser and weaker" than perception, emerges later and is less precise; seen→imagined drop of 5.9–26.1 points across five fMRI methods (e.g. MindEye2 75.54 % → 50.21 %); no electrophysiological analogue of NSD-Imagery; warns frozen generators can output realistic images weakly tied to the signal and asks for null-signal controls; dreams treated as a boundary case — [arXiv 2611.13691](https://arxiv.org/html/2611.13691v1)
- Imagery EEG datasets (class labels only): Gao et al. 2026 Visual-Imagery BCI (22 subjects, 10 imagined items, 32 ch, 1000 Hz, Scientific Data; NEMAR mirror CC-BY-NC-ND) — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12886826/); [NEMAR nm000242](https://nemar.org/dataset/nm000242); EEG Semantic Imagination and Perception (124 ch, 13 subjects, 3 concepts, CC0) — [NEMAR on004306](https://nemar.org/dataset/on004306)
- NeuralBench includes an EEG "Perception vs. imagination classification" task — [EEG task index](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/index.html)
- Dream decoding from EEG: the EU project "DreamCode" (multimodal decoding of dream content from EEG) is planned (start listed 1 Oct 2026); a Nov 2026 preprint on dream "reconstruction" was validated on synthetic data only — [CORDIS](https://cordis.europa.eu/project/id/101289398); [ScienceOpen preprint](https://www.scienceopen.com/hosted-document?doi=10.14293%2FPR2199.004805.v1)
- Few-repetition retrieval papers cite dream decoding as a motivation (Horikawa et al. 2013, fMRI) — [arXiv 2608.19128](https://arxiv.org/abs/2608.19128)

### Inferences
- A feasible "dream" demo: train the perception decoder (THINGS/Alljoined), then apply it to Dream2Image pre-awakening EEG and test whether the predicted embedding is closer to the matching DALL·E image than to other dreams' images (retrieval among 129) — with a shuffled-EEG null control. Expect near-chance; any above-chance result would be a genuine finding.
- Sleep EEG also differs in spectrum from awake visual ERPs, so a decoder trained on 1-s image-evoked epochs is out of distribution during REM; sleep-trained FMs (REVE/UBM include sleep data) may help but no evidence was found.

### Gaps
- No published decoding baseline on Dream2Image was found.
- No EEG imagery dataset with image-level targets (like NSD-Imagery for fMRI) was found.

## 5. Headset: how many channels / which positions for visual decoding, and what affordable headsets can do

### Takeaway
Visual information in EEG sits mainly over occipital and parieto-occipital electrodes (O1/Oz/O2, PO3–PO8, P-row); the standard THINGS-EEG2 pipelines use 17 occipito-parietal channels, and Alljoined found gains level off after ~24 channels on a 32-ch consumer cap. The best-studied affordable option is the 32-channel Emotiv Flex 2 (~$2.2 k, the Alljoined datasets and the challenge's test cohort); Muse (4 frontal/temporal sensors) is unsuitable for visual decoding; 8–16-channel kits (g.tec Unicorn, OpenBCI) can work only if electrodes are moved to the back of the head, with much lower accuracy expected.

### Cited Findings
- Occipital channels carry the most visual information: occipital-only input 55.2 % top-1 vs 51.6 % all-channel (frontal/central near chance) — [NeuroCLIP arXiv 2511.09250](https://arxiv.org/pdf/2511.09250); occipital regions best for retrieval/reconstruction, parietal/temporal add semantics — [ATM arXiv 2403.07721](https://arxiv.org/pdf/2403.07721); removing occipital channels causes the largest drop — [ViBE arXiv 2604.26218](https://arxiv.org/pdf/2604.26218); many works use the 17-channel occipito-parietal THINGS-EEG2 montage — [arXiv 2601.21948](https://arxiv.org/pdf/2601.21948) (all from snippets; numbers not checked in full texts)
- Alljoined-1.6M: Emotiv Flex 2, 32 channels, sintered Ag/AgCl gel electrodes, 256 Hz, Bluetooth, ~$2.2 k total vs ~$60 k for the 64-ch Brain Products actiCHamp used for THINGS-EEG2; 20 participants × 4 sessions (~8 h on-task each), ~1.6 M trials, 16,740 THINGS images; performance grows ~log-linearly with trials without saturation; fewer channels lowers performance but channel count is not the main cause of the gap to THINGS-EEG2 and gains level off after ~24 channels; data on HF/GitHub — [arXiv 2508.18571v2](https://arxiv.org/html/2508.18571v2)
- Consumer vs research grade, same model (ENIGMA): top-1 6.0 % (Alljoined-1.6M) vs 22.55 % (THINGS-EEG2), multi-subject; authors call the hardware-quality gap "a key limitation to overcome" — [arXiv 2602.10361](https://arxiv.org/html/2602.10361v1)
- Muse 2: four electrodes TP9, AF7, AF8, TP10 (reference FPz), 256 Hz — [Muse](https://choosemuse.com/muse-2/); [Muse Monitor manual](https://musemonitor.com/Technical_Manual.php). Muse 4-ch EEG is used for the challenge's sleep-onset track (Track 3) — [Tracks & Data](https://neural-interfaces26.github.io/tracks.html)
- g.tec Unicorn Hybrid Black: 8 channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8), 24-bit, 250 Hz — [g.tec](https://www.gtec.at/product/unicorn-hybrid-black/); [MathWorks listing](https://in.mathworks.com/products/connections/product_detail/unicorn-bi.html)
- OpenBCI: Cyton + Daisy 16-ch board $2,499; Ultracortex Mark IV headset from $499.99 (product page $899.99, sold out); complete headset from $2,999 (prices vary across shop pages) — [OpenBCI board](https://shop.openbci.com/products/cyton-daisy-biosensing-boards-16-channel); [Ultracortex](https://shop.openbci.com/products/ultracortex-mark-iv); [Complete headset](https://shop.openbci.com/products/the-complete-headset-eeg)
- Portable 8-channel EEG (Guenther, Kosmyna, Maes, Sci Rep 2024): 9 subjects, ~34.4 % accuracy over 20 image classes; 35.3 % top-1 on a 50-class reconstruction task (brand/positions not given on page) — [MIT Media Lab](https://www.media.mit.edu/publications/image-classification-and-reconstruction-from-low-density-eeg/)
- Research-grade reference: THINGS-EEG2 = 63 ch, 1000 Hz; THINGS-EEG1 = 63/128 ch — [Tracks & Data](https://neural-interfaces26.github.io/tracks.html)

### Inferences
- Best value for this project: a 32-ch gel cap with good occipital coverage (Emotiv Flex 2 matches Alljoined-1.6M exactly, so public data and challenge models transfer directly; a 32-ch research cap would be better). Minimum viable: 8–16 channels placed over O1, Oz, O2, PO7, PO3, POz, PO4, PO8, P7, P3, Pz, P4, P8 (OpenBCI with Daisy, or Unicorn which already has PO7/Oz/PO8/Pz).
- Muse is fine for sleep staging / detecting REM for a dream protocol, not for decoding visual content.
- Because REVE/UBM/NeuroPlato encode electrode positions, they can ingest any of these montages; fixed-montage models (EEGNet, ATM) need retraining per headset.
- Even with the right headset, the student will need per-person calibration data (ENIGMA: ~15 min) because cross-subject single-trial accuracy is very low.

### Gaps
- No published natural-image decoding study with Muse, and no direct THINGS-style benchmark for OpenBCI or Unicorn found.
- Emotiv EPOC X (14 ch) and Brain Products consumer options were not checked.

## 6. Recommended setup: which 2–3 foundation models to compare, on which dataset and metric, and what to fine-tune

### Takeaway
Compare REVE-base (and REVE-large if GPUs allow), Universal Brain Model base and NeuroPlato base, with ENIGMA/EEGNet as from-scratch baselines, all inside Meta's NeuralBench image task so preprocessing, splits and metric are identical. Develop on Alljoined-1 (5 GB) then THINGS-EEG2, report single-trial (k = 1) and k = 4 200-way top-1/top-5 plus retrieval AUC, within- and cross-subject, and test transfer to Alljoined-1.6M (consumer). Fine-tune in three stages: frozen backbone + attentive-pooling head → LoRA / last blocks → full fine-tune, with a CLIP-style contrastive loss to frozen DINOv2 (or CLIP) image embeddings.

### Cited Findings
- NeuralBench reproduces the Track 1 pipeline: `neuralbench eeg image --dataset gifford2022 -m reve` (and `-m eegnet`), any own model via `evaluate_model(my_model, "eeg", "image", dataset="gifford2022")`; `-w` switches between frozen probe, LoRA and full fine-tuning; THINGS-EEG2 is a ~220 GB download, Alljoined-1 ~5 GB "under a minute to fetch" for a quick end-to-end check — [Track 1 guide](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html). The challenge data table lists THINGS-EEG2 as 59 GB / 87 h (different packaging; conflict noted) — [Tracks & Data](https://neural-interfaces26.github.io/tracks.html)
- Default target and loss in NeuralBench image task: frozen `facebook/dinov2-large` (1,024-d), CLIP loss, retrieval AUC as headline (replaced top-5 in Oct 2026 because it does not depend on the number of candidates); challenge used DINOv2-giant (1,536-d) — [NeuralBench image](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/image.html); [Track 1 guide](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/biosignal_challenge_2026/plot_track1_eeg_to_image.html)
- UBM evaluation presets: `frozen_no-agg_attentive` and `lpft_no-agg_attentive` (linear-probe then fine-tune) — [UBM README](https://github.com/facebookresearch/universal-brain)
- Compute references: REVE probe 0.5 GPU-h, EEGNet 2 GPU-h on THINGS-EEG2 — [participant guide](https://neural-interfaces26.github.io/participant-guide.html); ENIGMA ~10 min/subject, ~5.5 h for 30 subjects on one RTX 3090 — [arXiv 2602.10361](https://arxiv.org/html/2602.10361v1)
- Challenge entries describe partial fine-tunes of REVE ("last-two-block SoftCLIP", "TrueLoRA", ensembles over seeds, Euclidean alignment of inputs, output centering) — [leaderboard JSON](https://neural-interfaces26.github.io/leaderboard.html)
- Target choice matters: mid-level visual targets 87.5 % vs CLIP ViT-bigG 35.2 % top-1 in one pipeline — [arXiv 2612.28299](https://arxiv.org/abs/2612.28299); "The Visual Target Matters" (learning across the visual hierarchy) — [arXiv 2609.24136](https://arxiv.org/pdf/2609.24136)
- Few-repetition tricks: denoising the query and "gallery anchoring" add ~+6 points top-1 at k=1 and +9 at k=4 on THINGS-EEG2 — [arXiv 2608.19128](https://arxiv.org/abs/2608.19128)
- Consumer-hardware match: train/validate on Alljoined-1.6M if the target headset is a 32-ch Emotiv; fixed 63-channel checkpoints need adaptation to 32 ch; match electrodes by name and position — [Track 1 FAQ](https://github.com/neural-interfaces26/2026-competition/blob/main/codabench/pages/scientific_faq_image.md)

### Inferences
- Suggested comparison grid (all in NeuralBench, same split, 3 seeds): {EEGNet, ENIGMA} × {REVE-base, REVE-large, UBM-base, NeuroPlato-base} × {frozen + attentive head, LoRA/last-2-blocks, full fine-tune}; targets {DINOv2-large, CLIP ViT-L/14} (CLIP space if the downstream generator is conditioned on CLIP image embeddings, e.g. unCLIP / IP-Adapter style; DINOv2 if comparing with NeuralBench/challenge).
- What "fine-tuning the foundation model" concretely means here: (1) a new output head (attentive pooling over channel×time tokens → linear projection to the 1,024/1,536/768-d image space) trained with a contrastive loss; (2) optionally LoRA adapters or the last 1–2 transformer blocks; (3) a short per-person calibration (≈15 min of viewing) — the backbone itself does not need to be retrained from scratch.
- On the world-model side, the decoder output is a noisy image embedding; the world model (or an image generator feeding it) must accept image-embedding conditioning. Given single-trial accuracy, it is wiser to condition on a smoothed embedding (moving average over several seconds) or on a retrieved category/caption than on each 1-s decode.
- Report results honestly with a null control (shuffled EEG → same generator) because generators produce plausible images even from noise (review warning in Q4).

### Gaps
- Which world models accept CLIP/DINOv2 conditioning was out of my scope (covered by the parallel world-model research).
- Real-time latency of REVE/UBM/NeuroPlato inference on 1-s windows was not reported in sources found (EEG visual information peaks ~100–200 ms after image onset per NeuroPlato, so a 1-s window gives ~1 decode per second at best).
- No source compares REVE vs UBM vs NeuroPlato single-trial on the same split; this would be the student's own contribution.
