# Most recent open world models (state on 19 Dec 2026) and the best base for "brain → live world"

Scope: open world models a student in France can use (EU licence) as the generator in EEG → embedding (CLIP / DINOv2) → world model that keeps taking that embedding and generates a world you can move in, ideally in real time. GPUs are not a limit.

Reading notes: "WBench-Long" = Meituan LongCat / Fudan benchmark (arXiv 2612.05396, 3 Dec 2026), 17 open-weight models, 840 sessions of 1 to 60 minutes, efficiency measured on one H800. Its headline score "Excess" = revisit pass rate minus off-view pass rate (how well a model remembers a place when you come back). Action-conditioned and pose-conditioned models are ranked in separate groups.

## 1. Is there anything newer than Waypoint-1.5 (Overworld) or HY-World 2.1 (Tencent)? Can HY-World be used in France?

### Takeaway
Overworld has a newer model, **Waypoint-2** (paper 1 Dec 2026: 1.49B, 720p, 75 FPS on one RTX 5090, text plus keyboard and mouse), but it is in an invite-only beta and **no weights are public**. Waypoint-1.5 (Apr 2026, Apache-2.0) is still Overworld's newest open model. On the Tencent side, nothing called HY-World 2.2, 3.0 or "WorldPlay 2" has been released under the Tencent-Hunyuan name. "HY World 2.1" (July 2026) looks like an update to Tencent's hosted product, with no new public weights. **No HY-World version can be used in France.** The HY-World 2.0 licence and the HY-WorldPlay (1.5) licence both exclude the EU, the UK and South Korea. Two Tencent-linked models released under other licences have no EU exclusion: **WorldPlay2** (CC BY-NC 4.0, by an author team that overlaps the HY-World 1.5 team) and **WorldCrafter** (TencentARC, academic use only).

### Cited Findings
**Overworld**
- Waypoint-1.5-1B: Apache 2.0. Autoregressive diffusion transformer, 1.2B parameters ("2B params" in the BF16 file metadata). Tiny Hunyuan autoencoder (taehv1_5). Context of 512 frames. Inputs are a start image or video, keyboard and mouse, and a prompt string. 56 FPS unquantized on an RTX 5090, 72 FPS w8a8, 30 FPS w8a8 on an RTX 3090. Called the "smallest dense model" of the family. The card mentions no training code. — [HF card Waypoint-1.5-1B](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Waypoint-1.5 came out on 9 Apr 2026, with a 720p model and a 360p model, trained on about 100 times more data than Waypoint-1. — [Overworld blog](https://over.world/blog/waypoint-1-5); [Yahoo Finance / press release](https://finance.yahoo.com/sectors/technology/articles/overworld-releases-waypoint-1-5-170000303.html)
- Overworld's public Hugging Face models on 19 Dec 2026 are Waypoint-1-Small (Jan 2026), Waypoint-1.1-Small (Jan 2026), Waypoint-1.5-1B and the 360P variant (Apr 2026, all Apache-2.0), plus inverse-dynamics models (owl-idm-4, Jun 2026). There is **no Waypoint-2 repository**. — [HF Overworld org](https://huggingface.co/Overworld) (checked through the HF API, 19 Dec 2026)
- Waypoint-2 paper (arXiv 2612.08135, submitted 1 Dec 2026). "Separable Causal Diffusion": a large encoder runs once per frame and a light decoder runs at each denoising step. **1.49B** trainable parameters, against 1.28B for Waypoint-1.5. **720×1280** output, against 512×1024 for Waypoint-1.5. Frozen **Qwen3.5-4B text encoder** feeding a text connector that makes **28 text tokens per latent frame**, plus 4 control tokens per frame (512 conditioning tokens per latent frame in all). Noise level goes in through AdaLN. FPS with decoding: RTX 5090 74.6, RTX 4090 59.1, RTX 3090 28.6. Control fidelity against Waypoint-1.5: key F1 0.91 vs 0.88, mouse direction error 1.8° vs 4.3°. The attention window is 64 latent frames plus 4 pinned frames. The paper does not say whether weights or code will be released. — [arXiv 2612.08135](https://arxiv.org/abs/2612.08135); [HTML](https://arxiv.org/html/2612.08135)
- Overworld's homepage calls Waypoint 2 its "latest frontier world model", with access through a beta and builders invited "in waves". — [over.world](https://over.world/)
- Overworld's code: `world_engine`, the inference engine, is **GPL-3.0** (last pushed 30 Sep 2026). `Biome`, the client, is GPL-3.0. Training repositories (`owl-wms` "Basic world models", `owl`) carry no licence and were last updated in Oct to Dec 2025. There is no official Waypoint-1.5 fine-tuning recipe. — [GitHub Overworldai](https://github.com/Overworldai); [world_engine](https://github.com/Overworldai/world_engine)
- WBench-Long scores for **Waypoint-1.5** (1B, action group): Excess 0.00, Revisit 0.00, Quality 53.07, Drift 84.28, Collapse 21.36. Runtime 2.51 s of compute per generated second on an H800 with the released defaults, latency 0.14 s, memory 4.65 GB. It is one of the models that can generate continuously. — [WBench-Long leaderboard](https://meituan-longcat.github.io/WBench/long/); [paper HTML](https://arxiv.org/html/2612.05396)

**Tencent HY-World**
- HY-World 2.0 news: technical report, partial code and WorldMirror 2.0 weights on 16 Apr 2026; HY-Pano 2.0 on 11 May 2026; world-generation code and WorldStereo 2.0 on 18 May 2026; "July 2026: Update HY World 2.1!" with a link to the product page. Nothing about 2.2, 3.0 or WorldPlay 2. Outputs are **meshes and 3DGS** (3D assets, not a streamed video), and inference code only. — [GitHub HY-World-2.0](https://github.com/Tencent-Hunyuan/HY-World-2.0)
- No `tencent/HY-World-2.1` repository is public on Hugging Face (the HF API returns 401, which means it does not exist or is private). `tencent/HY-World-2.0` exists. — [HF tencent/HY-World-2.0](https://huggingface.co/tencent/HY-World-2.0) (checked through the HF API, 19 Dec 2026)
- A Splats News article (5 Aug 2026) says Tencent moved HY-World "to 2.1", but the rest of the article and its links describe 2.0, and it gives no changelog. Reported sizes: HY-Pano-2 about 80B, WorldStereo-2 about 17B, WorldMirror-2 about 1.2B. — [Splats News](https://www.splats.com/2026/08/05/tencent-hy-world-21)
- HY-World 2.0 licence (License.txt, read in full): "THIS LICENSE AGREEMENT DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA". "Territory" means the world excluding those three. Section 4(c) bans using the Works, **or their Output**, outside the Territory. — [HY-World-2.0 License.txt](https://github.com/Tencent-Hunyuan/HY-World-2.0/blob/main/License.txt)
- HY-WorldPlay (HY-World 1.5, released 17 Dec 2025) licence: "TENCENT HY-WORLDPLAY COMMUNITY LICENSE AGREEMENT", with the same exclusion of the EU, UK and South Korea. — [HY-WorldPlay License.txt](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/main/License.txt)

**Tencent-linked models under other licences**
- **WorldPlay2** (arXiv 2609.35560, submitted 28 Sep 2026). Authors include Tengfei Wang, Junta Wu and Chunchao Guo; the README thanks HY-World 1.5 and 2.0. Weights and inference code came out on 6 Oct 2026 in a separate GitHub org (WorldPlay2/WorldPlay2). The LICENSE.txt is one line: `license: cc-by-nc-4.0`. The HF weights (aejion/WorldPlay2-Fast, -BI, -AR) are tagged cc-by-nc-4.0. There is no territorial clause. — [GitHub WorldPlay2](https://github.com/WorldPlay2/WorldPlay2); [LICENSE.txt](https://github.com/WorldPlay2/WorldPlay2/blob/main/LICENSE.txt); [HF WorldPlay2-Fast](https://huggingface.co/aejion/WorldPlay2-Fast); [arXiv](https://arxiv.org/abs/2609.35560)
- **WorldCrafter** (TencentARC) licence: an MIT-style grant with the condition "use the WorldCrafter only for academic purposes, and refrain from using it for any commercial or production purposes". It has **no** EU, UK or South Korea clause. It builds on Helios-Base (Apache-2.0). — [WorldCrafter LICENSE.txt](https://github.com/TencentARC/WorldCrafter/blob/main/LICENSE.txt)

### Inferences
- For France, the dividing line is the licence family, not the company. The Tencent Hunyuan "Community License" releases (HunyuanWorld, HY-World 1.5 WorldPlay, HY-World 2.0) are off-limits. A research spin-off such as WorldPlay2, or a TencentARC release such as WorldCrafter, is fine for a non-commercial school project.
- HY-World 2.0/2.1 would fit the project badly even without the licence problem. It builds a static 3D asset offline (mesh or 3DGS) and then renders it, so it cannot take a continuous stream of embeddings while you move.
- Waypoint-2's per-frame text tokens would suit a streamed embedding very well, but it cannot be planned around while it is a closed beta.

### Gaps
- What HY World 2.1 changed: no official changelog or weights were found, only a link to a product page.
- Waypoint-2: any release date or licence for weights (Overworld has not announced anything public).
- Waypoint-1.5's text encoder and how text is injected are not documented on the card. The Waypoint-2 abstract presents text conditioning as one of the things Waypoint-2 adds, while the Waypoint-1.5 example still passes a prompt. How much Waypoint-1.5 actually uses text is unclear.

## 2. Other recent open world models (Sep–Dec 2026) and the WBench-Long top models

### Takeaway
The open field moved a long way after April 2026. Almost every serious new model is a 5B to 27B video-diffusion world model (Wan2.2, Helios or LTX-2 lineage) distilled into a causal few-step streamer. On WBench-Long, **WorldCrafter** (TencentARC, 14B) is far ahead in the pose-conditioned group (Excess 61.41). **WorldPlay2** (27B) leads the action-conditioned group (Excess 8.11). **Alaya-EVOKE** (14B, Apache-2.0) has the best visual quality and the least degradation over an hour. Waypoint-1.5 is at the bottom on memory and quality. The newest releases (Nov to Dec 2026) are ABot-World 0.5 Iris (24 Nov, Apache-2.0, 21 FPS on a 5090), JiT-World (TencentARC, 14 Dec) and the Waypoint-2 paper (1 Dec, no weights). Genie 4 (DeepMind, Oct 2026) is closed.

### Cited Findings
**Full WBench-Long table** (official project page). Higher Excess, Revisit and Quality are better. Lower RRE (rotation error, in degrees), Drift, Degradation and Collapse are better. Runtime is seconds of compute per generated second on one H800, latency is in seconds, memory in GB. — [WBench-Long project page](https://meituan-longcat.github.io/WBench/long/)

| Model | Group | Params | Excess | Revisit | RRE | Drift | Quality | Degrad. | Collapse | Runtime | Latency | Mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WorldCrafter | Pose | 14B | **61.41** | 60.56 | **4.20** | 42.63 | 66.49 | 9.59 | 14.83 | 4.15 | 8.62 | 68.0 |
| AlayaWorld | Pose | 22B | 22.31 | 22.26 | 18.95 | 71.65 | 46.40 | 19.23 | 53.78 | 4.69 | 4.45 | 67.7 |
| Alaya-EVOKE | Pose | 14B | 20.00 | 18.92 | 11.73 | 35.80 | **77.05** | **1.89** | **0.17** | 3.74 | 6.15 | 45.4 |
| Lyra 2.0 | Pose | 14B | 13.80 | 12.93 | 6.59 | 57.66 | 62.18 | 13.92 | 22.14 | 9.40 | 52.83 | 63.7 |
| WorldPlay2 | Action | 27B | 8.11 | 7.73 | 18.37 | 54.01 | 69.83 | 8.41 | 4.34 | 3.43 | 4.18 | 49.2 |
| Matrix-Game 3.5 | Pose | 5B | 1.42 | 1.17 | 9.25 | 76.84 | 49.30 | 16.34 | 40.11 | 18.35 | 16.30 | 33.0 |
| Zing-0.5 | Action | 5B | 1.30 | 1.34 | 14.87 | 68.65 | 57.54 | 15.08 | 26.04 | 5.87 | 4.53 | 49.1 |
| HelixWorld | Action | 22B | 1.09 | 1.30 | 10.43 | 57.34 | 61.45 | 13.79 | 19.19 | 4.61 | 6.51 | 68.8 |
| Echo-WM | Pose | 22B | 0.62 | 1.20 | 6.01 | **29.96** | 72.39 | 4.77 | 3.16 | 5.38 | 5.51 | 65.3 |
| LingBot-World 2.0 | Pose | 14B | 0.28 | 0.75 | 9.60 | 62.67 | 67.64 | 10.39 | 4.55 | 5.76 | 5.92 | 64.9 |
| SANA-WM | Pose | 2.6B | 0.04 | 0.03 | 7.92 | 68.66 | 62.57 | 8.79 | 4.81 | 2.31 | 3.40 | 50.0 |
| ABot-World-0 | Action | 5B | 0.02 | 0.04 | 12.60 | 71.06 | 61.14 | 9.42 | 14.40 | 1.17 | 1.54 | 36.6 |
| Matrix-Game 2.0 | Action | 1.8B | 0.01 | 0.00 | 6.03 | 81.54 | 51.95 | 10.57 | 24.42 | **0.61** | 0.73 | 11.2 |
| Waypoint-1.5 | Action | 1B | 0.00 | 0.00 | 27.30 | 84.28 | 53.07 | 9.43 | 21.36 | 2.51 | **0.14** | 4.65 |
| DreamX-World | Pose | 5B | 0.00 | 0.05 | 14.74 | 46.83 | 52.54 | 32.70 | 29.66 | 3.06 | 2.32 | 42.4 |
| SolarWM | Pose | 5B | 0.00 | 0.00 | 16.12 | 81.27 | 29.49 | 28.82 | 70.47 | 1.38 | 1.11 | 31.7 |
| LingBot-World 2.0 | Pose | 1.3B | −0.57 | 0.86 | 17.40 | 63.99 | 62.76 | 11.84 | 8.48 | 1.86 | 2.10 | 16.6 |
| (Static baseline) | – | – | – | 0.00 | 18.25 | 4.89 | 76.38 | 0.01 | 0.00 | – | – | – |

- Efficiency was measured on **one H800** with released defaults and native resolution. **Only Matrix-Game 2.0 runs faster than real time** in that setup. Eight models are "length-limited to 150–512 s" with restarts: Matrix-Game 2.0, Zing-0.5, WorldPlay2, Matrix-Game 3.5, both LingBot-World 2.0 models, SANA-WM and Lyra 2.0. The rest generate continuously. Alaya-EVOKE and Echo-WM show the least quality loss at 1 hour. WorldCrafter keeps 19.39% of revisits beyond 10 minutes (82.52% within 2 minutes). Six of the nine continuous-hour models show a significant rise in rotation error late in the session. — [WBench-Long paper HTML](https://arxiv.org/html/2612.05396); [arXiv abstract](https://arxiv.org/abs/2612.05396)
- WorldCrafter's README marks "2026-12-17: WorldCrafter-Fast ranked 1st on WBench-Long among 17 open-weight world models". — [GitHub WorldCrafter](https://github.com/TencentARC/WorldCrafter)

**Release timeline of open models found (2026)**
- Helios (PKU-YuanGroup) base: 14B real-time long-video model, 19.5 FPS on one H100. Training and inference code plus weights released on 4 Mar 2026. It is the base of WorldCrafter and EVOKE. — [GitHub Helios](https://github.com/PKU-YuanGroup/Helios)
- Matrix-Game 3.0: 27 Mar 2026. Matrix-Game 4.0: 15 Oct 2026. — [GitHub SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game)
- SANA-WM (NVIDIA, 2.6B, Apache-2.0): checkpoints May to Sep 2026. — [HF SANA-WM_chunk_causal](https://huggingface.co/Efficient-Large-Model/SANA-WM_chunk_causal)
- LingBot-World v2 / "Infinity" (Robbyant, Ant Group): 9 Jul 2026, 14B causal-fast, CC BY-NC-SA 4.0. — [HF lingbot-world-v2-14b-causal-fast](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast)
- AlayaWorld: July 2026, LTX-2-based, under the LTX-2 Community License. Alaya-EVOKE: 12 to 14 Aug 2026 (arXiv 2608.13546), Apache-2.0. EVOKE-Turbo: 11 Sep 2026. — [GitHub AlayaWorld](https://github.com/AlayaLab/AlayaWorld); [GitHub Evoke](https://github.com/AlayaLab/Evoke); [HF Evoke-Turbo](https://huggingface.co/AlayaLab/Evoke-Turbo)
- Echo-WM (JD JoyAI): 23 Aug 2026, LTX-2.3-based, 720p video plus audio, LTX-2 Community License, "Academic research and non-commercial use only". — [HF Echo-WM](https://huggingface.co/Echo-Team/Echo-WM)
- Zing-0.5 (Seedleap): 26 Aug 2026, 5B, Apache-2.0. The Zing-1.0 technical report followed on 24 Nov 2026 (weights not seen). — [GitHub zing-world-model](https://github.com/seedleap/zing-world-model); [HF zing-0.5](https://huggingface.co/seedleap/zing-0.5)
- HelixWorld Preview (NoizAI): 3 Sep 2026, 22B, Apache-2.0 LICENSE file, but described as a "private inference checkpoint" containing an audio/video autoencoder and vocoder. — [HF HelixWorld-preview](https://huggingface.co/NoizAI/HelixWorld-preview)
- WorldCrafter (TencentARC): weights 21 Sep 2026 (arXiv 2609.24984), fine-tuning code 22 Oct, Context checkpoint 6 Nov. — [GitHub](https://github.com/TencentARC/WorldCrafter)
- WorldPlay2: paper 28 Sep 2026, weights 6 Oct 2026. — [GitHub](https://github.com/WorldPlay2/WorldPlay2)
- Lyra 2.0 (NVIDIA, 14B, built on Wan2.1-14B): image plus camera poses → long video → **3D Gaussian scene**. NVIDIA Internal Scientific Research and Development Model License, which forbids distribution and deployment. — [HF nvidia/Lyra-2.0](https://huggingface.co/nvidia/Lyra-2.0)
- ABot-World 0.5 (AMAP CV Lab, Alibaba): **24 Nov 2026**, Iris 5B (Wan2.2-TI2V-5B base), Apache-2.0, **21 FPS on one RTX 5090**, keyboard plus "Prompt Switch". Halo (30B, video plus audio) is hosted on Reactor only. Technical report 4 Dec 2026 (arXiv 2612.05986). — [GitHub ABot-World](https://github.com/amap-cvlab/ABot-World); [HF Iris](https://huggingface.co/acvlab/ABot-World-0-5-5B-Iris)
- JiT-World (TencentARC): **14 Dec 2026**, an "agentic world model". A coding agent (DeepSeek) lays out 3D boxes and a LoRA on MiniMax-H3 Ref2VA renders them. Code is Apache-2.0, weights are "under their own terms", and MiniMax-H3 is under the "minimax-h3-community-license-agreement". — [HF JiT-World](https://huggingface.co/TencentARC/JiT-World); [GitHub](https://github.com/TencentARC/JiT-World); [HF MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- LTX-2.5 (Lightricks), described as an "open weights world model", around Aug 2026 (secondary source). — [Techzine](https://www.techzine.eu/blogs/applications/143513/ltx-turns-on-open-world-model-for-video-real-time-physical-ai/)
- Genie 4 (Google DeepMind), 27 Oct 2026, real-time with native audio, reported by a secondary roundup. It is not open. — [DEV Community roundup](https://dev.to/felipe0liveira/the-frontier-keeps-climbing-but-the-open-weight-gap-is-closing-fast-2k41)

### Inferences
- The "Drift" column direction (lower is better) is inferred from the static baseline scoring 4.89. Under that reading, Echo-WM (29.96) and EVOKE (35.80) drift least and Waypoint-1.5 (84.28) drifts most.
- The 27B listed for WorldPlay2 matches Wan2.2 I2V-A14B, a mixture-of-experts model with about 27B total and 14B active parameters. This is an inference, not stated by the authors.
- Waypoint-1.5's runtime of 2.51 s per generated second on an H800 contradicts Overworld's own 56 to 66 FPS on an RTX 5090. The benchmark probably ran the released defaults without quantization or compile, so treat its runtime column as a relative measure under default settings, not the best achievable speed.

### Gaps
- Matrix-Game 3.5: no release note was found in Skywork's README (which lists only 3.0 and 4.0), so its date and licence are unverified.
- Zing-1.0: no public weights were found, only the report.
- HelixWorld: its real base model and whether the "private" checkpoint can actually be downloaded were not verified.
- No search turned up any open December 2026 release that is a general real-time explorable world model, other than JiT-World and the Waypoint-2 paper. The arXiv and X sweep was not exhaustive.

## 3. Technical comparison of serious candidates (weights, training code, licence in France, real time, conditioning, how easy it is to add an embedding stream)

### Takeaway
Only a few models combine open weights, **training or fine-tuning code**, a licence usable in France, long-horizon stability and a **semantic channel that can be changed during the rollout**. **Alaya-EVOKE** (full 3-stage training scripts, Apache-2.0, per-chunk re-prompting, endless bounded-memory generation, best 1-hour quality) and **WorldCrafter** (fine-tuning code, best memory and camera control, academic licence, zero-initialized adapter pattern already used for the camera) are the two strongest. **WorldPlay2** has the richest semantic control (scene, character and event text scheduled over time) but no training code, and needs 8 GPUs for 16 FPS. **Waypoint-1.5** is the only one that runs truly real time on one consumer GPU, but it has no training code and the weakest quality and memory.

### Cited Findings
**Alaya-EVOKE (AlayaLab, Aug 2026)**
- 14B, **384×640 at 24 FPS**, **3 denoising steps with no classifier-free guidance (CFG)**. Scene geometry lives in an external, camera-indexed "world state bank", so context stays bounded however long the session runs. The README calls it "Re-promptable mid-flight": per-chunk conditioning lets the prompt change while the rollout runs. Speed: 1.5 s of video in 2.11 s on one H200, or 1.34 s on 5 H200 (interactive UI, 12 Sep 2026). — [GitHub Evoke](https://github.com/AlayaLab/Evoke)
- **Training code is public**: `train_stage1_camera_control.sh` (1×8 GPUs), `train_stage2_few_step_training.sh` (1×8), `train_stage3_long_distillation.sh` (6×8) and `train_stage3_post_distillation.sh` (6×8). The VAE, text encoder and scheduler come from the Helios base, which traces back to Wan. Licence: **Apache-2.0**. The README asks users to check the depth-backend licences before commercial use (ViGeo 1.1 is required). — [GitHub Evoke README](https://github.com/AlayaLab/Evoke); [LICENSE](https://github.com/AlayaLab/Evoke/blob/main/LICENSE)
- EVOKE-Turbo (11 Sep 2026) improves camera following and instruction following, with the same 3-step, no-CFG setup at 384×640 / 24 FPS. On WBench, Turbo averages 82.00 against 80.82 for EVOKE. — [HF Evoke-Turbo](https://huggingface.co/AlayaLab/Evoke-Turbo)

**WorldCrafter (TencentARC, Sep to Nov 2026)**
- Initialized from **Helios-base**. Evaluated at **640×384**. The distilled system runs at **16 FPS on 4 GPUs** with 6 steps. Inputs are text, an image, a per-frame camera trajectory (pose and intrinsics) and memory. Memory tokens are concatenated into self-attention. **The camera goes through a parallel attention branch (UCPE) with its own projections, added through a zero-initialized projection**. The memory encoder starts from the LagerNVS encoder (22 DINO blocks). Training data: OSP subset, DL3DV and synthetic MIND videos. — [arXiv HTML 2609.24984v2](https://arxiv.org/html/2609.24984v2)
- Released: Base, Fast and Context weights; inference and a Gradio-style demo; **fine-tuning pipeline for Base**; part of the dataset. Fast uses two transformer branches with "independent DMD LoRA and camera adapters". — [GitHub](https://github.com/TencentARC/WorldCrafter); [HF WorldCrafter-Fast](https://huggingface.co/TencentARC/WorldCrafter-Fast)
- Licence: academic only, no territorial exclusion. — [LICENSE.txt](https://github.com/TencentARC/WorldCrafter/blob/main/LICENSE.txt)

**WorldPlay2 (Sep/Oct 2026)**
- "Factorized hybrid control". Frame-aligned actions: continuous pitch and yaw go through an MLP, discrete controls through learned embeddings, and both are injected before the FFN of each block. Structured semantic captions have three fields, **scene, character and event**. Memory compression is about 32×. Real time is **16 FPS on 8 H20 GPUs** (FP8, SageAttention, KV cache, light VAE), about 1.0 s per chunk. Training data: about 700K navigation clips plus 10K event clips. — [arXiv HTML 2609.35560v1](https://arxiv.org/html/2609.35560v1)
- Repo: built on Wan2.2 I2V-A14B. Weights for Fast (4 steps), BI and AR. **No training code**, and the causal VAE is "coming soon". Text prompts for scene, character and events are scheduled over time; actions are WASD, arrow keys and space. 8 GPUs by default; the Reactor setup uses 4×B200. Licence CC BY-NC 4.0. — [GitHub WorldPlay2](https://github.com/WorldPlay2/WorldPlay2)

**Waypoint-1.5 (Overworld, Apr 2026)**: see section 1. Apache-2.0 weights, GPL-3.0 inference engine, no training code. Real time on one RTX 5090 (56 to 72 FPS). Conditioning is a start image, keyboard and mouse, and a prompt through `engine.set_prompt()`, which can be called again at any time. — [world_engine README](https://github.com/Overworldai/world_engine); [HF card](https://huggingface.co/Overworld/Waypoint-1.5-1B)

**Other candidates (shorter)**
- Zing-0.5: 5B, Wan2.2-TI2V-5B base, Apache-2.0. Text prompts and W/A/S/D/I/J/K/L keyboard change the rollout during generation; causal KV cache and 4-step DMD; "real-time on a single GPU" (validated on an H100 80 GB); 24 FPS output. The README lists inference and SGLang real-time serving only, no training code. — [HF](https://huggingface.co/seedleap/zing-0.5); [GitHub](https://github.com/seedleap/zing-world-model)
- ABot-World 0.5 Iris: 5B, Apache-2.0, 21 FPS on one RTX 5090, keyboard plus Prompt Switch (EventAlign ties each local prompt to its own interval of video latents), released 24 Nov 2026. — [GitHub](https://github.com/amap-cvlab/ABot-World); [HF](https://huggingface.co/acvlab/ABot-World-0-5-5B-Iris)
- Matrix-Game 4.0: Apache-2.0, 5B (Wan2.2-Fun-5B-Control base), 480×864. But it is a **neural renderer for a game engine**: it re-renders low-poly RGB from an executable game. Only 3 scene-specialized checkpoints exist, with no training code or data. 480p at 60 FPS on one RTX 5090. — [HF Matrix-Game-4.0](https://huggingface.co/Skywork/Matrix-Game-4.0); [Skywork on X](https://x.com/Skywork_ai/status/2110615377088745817)
- LingBot-World v2: 14B Wan2.2 base, CC BY-NC-SA 4.0. Claims 720p at 60 FPS for its real-time variant, but "We do NOT plan to release our deployment code". The released causal-fast inference runs at 480p on 8 GPUs. — [HF card](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast)
- Echo-WM: LTX-2.3 base (22B), 720p video plus audio. Camera intent is either WASD/IJKL commands or continuous 6-DoF poses, injected through relative UCPE. Needs the gated Gemma-3-12B text encoder. Academic and non-commercial only. — [HF Echo-WM](https://huggingface.co/Echo-Team/Echo-WM)
- LTX-2 Community License (which covers AlayaWorld and Echo-WM): entities with **annual revenue of $10M or more** need a paid commercial licence. No EU exclusion was found, only a sanctions clause. — [AlayaWorld LICENSE](https://github.com/AlayaLab/AlayaWorld/blob/main/LICENSE)
- Lyra 2.0: offline (latency 52.8 s on WBench-Long), outputs 3DGS, under a research licence that forbids distribution and deployment. — [HF Lyra 2.0](https://huggingface.co/nvidia/Lyra-2.0)

**Conditioning slots relevant to a CLIP / DINOv2 embedding**
- Wan2.1 I2V has a **dedicated image-embedding cross-attention branch**. `WanI2VCrossAttention` adds `k_img`/`v_img` projections, and `img_emb = MLPProj(1280, dim)` maps **257 CLIP ViT-H tokens** (`clip_fea`) into it. — [Wan2.1 model.py](https://github.com/Wan-Video/Wan2.1/blob/main/wan/modules/model.py)
- Wan2.2's `WanCrossAttention` only has text-context cross-attention, with no `k_img` or `clip_fea`. Wan2.2-based world models (WorldPlay2, Zing, ABot, LingBot v2, Matrix-Game 4) therefore have **no native CLIP-image slot**, only the umT5 text slot. — [Wan2.2 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)
- Waypoint-2 injects 28 text tokens **per latent frame**, so semantic conditioning can change every frame. — [arXiv HTML 2612.08135](https://arxiv.org/html/2612.08135)

### Inferences
- **The easiest way in needs no change to the world model.** Most new models accept a prompt that can change during the rollout: EVOKE (per chunk), WorldPlay2 (scheduled scene and event text), Zing, ABot (Prompt Switch), Waypoint (`set_prompt`). So the EEG decoder can output text (EEG → CLIP embedding → caption, or a learned projection into the model's umT5 / Qwen text-token space) and feed that slot every chunk, about every 1.5 s for EVOKE. That gives a working "brain → world" demo with no world-model training.
- **The proper way is a zero-initialized adapter.** Add a decoupled cross-attention branch (IP-Adapter style, like Wan2.1's `k_img`/`v_img`) or a parallel branch like WorldCrafter's UCPE camera branch, which takes a stream of CLIP or DINOv2 embeddings. Train it **self-supervised on ordinary videos**: compute the CLIP or DINOv2 embedding of each chunk's own frames as the condition, so the world model needs no EEG data. At run time, swap in the embeddings the EEG model predicts. Only a framework with released **training code** makes this realistic: EVOKE (all stages) or WorldCrafter (Base fine-tuning). WorldPlay2, Zing, ABot, LingBot v2 and Waypoint-1.5 release inference only.
- For a "show what the person sees or dreams" demo, image quality, stability over minutes and semantic steering matter more than coming back to the exact same spot (WBench "Excess"). That favours EVOKE (quality 77.05, degradation 1.89, collapse 0.17). WorldCrafter remains best if spatial consistency matters.
- Real time: with many GPUs, EVOKE (about real time on 5 H200), WorldCrafter-Fast (16 FPS on 4 GPUs) and WorldPlay2 (16 FPS on 8 H20) can all be interactive. Only the 1B to 5B models (Waypoint-1.5, ABot Iris, Zing, Matrix-Game) are real time on a single GPU.

### Gaps
- Whether the Helios / EVOKE / WorldCrafter DiT keeps Wan2.1's CLIP-image cross-attention branch was not checked in their code. If it does, a CLIP-embedding adapter could reuse it directly.
- Exact VRAM and training compute for fine-tuning EVOKE or WorldCrafter with a new adapter are not published (EVOKE's stage-3 scripts are sized for 6×8 GPUs).
- No published work was found that conditions these world models on CLIP or DINOv2 embedding streams, so the adapter approach is an untested proposal.

## 4. Verdict: the single most relevant base, a runner-up, and HY-World in France

### Takeaway
**Main pick: Alaya-EVOKE (or EVOKE-Turbo).** It is Apache-2.0 and fine in France. It releases the full training pipeline. Its prompt can be changed every 1.5 s chunk, which is the natural slot for a stream of embeddings. It generates without limit with bounded memory, has the best quality and least collapse over an hour on WBench-Long, and runs about real time at 384×640 / 24 FPS on a few H200s. **Runner-up: WorldCrafter.** It is #1 on WBench-Long for memory and camera accuracy, has a fine-tuning pipeline and a zero-initialized adapter design to copy, and its academic-only licence is fine for a school project. **Keep Waypoint-1.5** only as a lightweight single-GPU real-time prototype (weakest quality and memory, no training code), and **watch Waypoint-2** (per-frame text tokens, 720p at 75 FPS) in case Overworld opens the weights. **HY-World (2.0, 2.1, 1.5 WorldPlay) cannot be used in France.** Its licences explicitly exclude the EU, even for outputs.

### Cited Findings
- EVOKE: Apache-2.0, training scripts for all stages, per-chunk re-promptable conditioning, external world-state bank, 384×640 at 24 FPS, 3 steps with no CFG. — [GitHub Evoke](https://github.com/AlayaLab/Evoke)
- EVOKE on WBench-Long: Excess 20.00 (3rd of the pose group), Quality 77.05 (best of all 17), Degradation 1.89 and Collapse 0.17 (best), continuous-hour capable. — [WBench-Long](https://meituan-longcat.github.io/WBench/long/); [paper](https://arxiv.org/html/2612.05396)
- WorldCrafter: Excess 61.41, RRE 4.20, Revisit 60.56 (all best). Fine-tuning code released 22 Oct 2026. Academic licence with no EU exclusion. — [WBench-Long](https://meituan-longcat.github.io/WBench/long/); [GitHub](https://github.com/TencentARC/WorldCrafter); [LICENSE](https://github.com/TencentARC/WorldCrafter/blob/main/LICENSE.txt)
- HY-World 2.0 and HY-WorldPlay licences: "DOES NOT APPLY IN THE EUROPEAN UNION, UNITED KINGDOM AND SOUTH KOREA". Use of Works **or Output** outside the Territory is unlicensed. — [HY-World-2.0 License.txt](https://github.com/Tencent-Hunyuan/HY-World-2.0/blob/main/License.txt); [HY-WorldPlay License.txt](https://github.com/Tencent-Hunyuan/HY-WorldPlay/blob/main/License.txt)

### Inferences
- Why not WorldPlay2 first, even though it leads the action group and is the "successor" of HY-World 1.5: it has no training code, needs 8 GPUs for 16 FPS, and is length-limited with restarts on WBench-Long. It is still a good comparison baseline, and its scene/character/event text interface is the best match for "dream events" if only prompting is used. Its licence is CC BY-NC 4.0, fine for non-commercial use.
- Why not Waypoint-1.5 even though it is simpler: Excess 0, Quality 53, Drift 84, no fine-tuning code, and an inference engine under GPL-3.0.
- Suggested plan: (1) an EEG → CLIP-embedding → text demo driving EVOKE's per-chunk prompt (no world-model training); (2) a zero-initialized CLIP or DINOv2 cross-attention adapter trained self-supervised on video inside EVOKE's stage-1 / stage-2 scripts; (3) if spatial consistency matters, port the same adapter to WorldCrafter.

### Gaps
- No head-to-head test of these models driven by a semantic stream exists. Which one responds best to fast changes of embedding is unknown and would need a pilot.
- The licences of EVOKE's depth backend (ViGeo 1.1) and other vendored parts were not read in full. The README says they are non-commercial or need checking, which is fine for a school project but not for a product.
