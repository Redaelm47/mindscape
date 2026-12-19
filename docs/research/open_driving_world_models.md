# Open-source driving world models vs Tesla FSD v15 "Reality View" (state as of 19 Dec 2026)

Scope: generative models that produce driving video (single or multi-camera) conditioned on past frames, actions, maps, boxes or sensor features, plus a short look at feed-forward 3D reconstruction. General game world models (Genie, Oasis, Matrix-Game…) are out of scope.

## Q1. Inventory: for each candidate, who made it, when, what is released, licence, size, resolution, cameras, conditioning, length, speed and quality

### Takeaway
The open landscape splits into (a) 2024–2025 "offline" models (Vista, GEM, OpenDWM, MagicDrive-V2, Epona, DrivingWorld, DriveArena/DreamForge, Cosmos Predict/Transfer 2.5, Cosmos-Drive-Dreams) that make good clips but take seconds to minutes per clip, and (b) a 2026 wave of distilled, streaming, real-time models. In wave (b), only NVIDIA OmniDreams (June 2026, 2B, 720p, single front camera released) and DriveForge (Dec 2026, 7B, 5 cameras at 832×480) have public weights. Other 2026 real-time driving models (ZYT-World, CausalDrive, Xiaomi Auto World Model 2.0, M4World) are papers with no confirmed release.

### Cited Findings

**NVIDIA OmniDreams (most relevant open model, real-time)**
- Released 2 June 2026 (arXiv 2606.03159; v4 revised 12 Nov 2026). It is a generative world model "mid- and post-trained" from NVIDIA's Cosmos diffusion model on 21k hours of driving data. It autoregressively generates action-conditioned video in real time, conditioned on past frames, the current simulator state and driving actions, and was tested closed-loop with the Alpamayo 1 policy and AlpaSim — [arXiv abstract](https://arxiv.org/abs/2606.03159)
- Paper numbers: the single-view model is "the 2B OmniDreams" at 704×1280. It is a 2-step diffusion model distilled with Self Forcing (K=2, timesteps [1000,450]). Single-view chunk = 8 RGB frames, 118 ms per chunk, "68 FPS videos at 720p" on one GB300. The four-view model reaches "up to 105 FPS at 720p with 16 GB300 GPUs" (16-frame chunk, 151 ms), and the paper says it "supports up to 7 synchronized views". FVD (StyleGAN-V) is 24.8 for the distilled model with the original VAE and 45.4 with the LightTAE decoder; the bidirectional teacher scores 26.8. Evaluated rollouts are 20 s (597 frames at 30 FPS), and the paper says "minutes-long videos" are possible. A ~2B world-action model built on it beats the ~10B Alpamayo 1.5 (collision rate 6.9% → 4.2%) — [arXiv HTML](https://arxiv.org/html/2606.03159)
- Release: code on GitHub (nv-tlabs/omni-dreams, Apache-2.0). The released conditioning is one input RGB frame + text prompt + a per-frame coarse HD-map image + trajectory poses. Post-training needs an 8-GPU Ampere/Hopper node (validated on 8×H100). Inference is accelerated by the open "FlashDreams" stack — [GitHub](https://github.com/nv-tlabs/omni-dreams)
- Weights: HF `nvidia/omni-dreams-models`, released 06/02/2026, gated (you must accept the terms). NVIDIA Open Model License, "ready for commercial/non-commercial use". The released model, Omniverse-Dreams-v1-2B, generates only the front camera at 704×1280 (checkpoint named 30 FPS). The card cites ~52 FPS at 720p on one GB300 with the distilled chunk-2 checkpoint (TensorRT, CUDA Graphs) and lists H100, B300 and RTX 6000 Pro as test hardware — [HF model card](https://huggingface.co/nvidia/omni-dreams-models)
- FlashDreams is described as "an open-source streaming inference stack for autoregressive world and video models", with up to 1.95× speed-up for Self Forcing on one GB200 — [arXiv HTML](https://arxiv.org/html/2606.03159)

**DriveForge (Peking University-linked authors incl. Baoquan Chen / Wenzheng Chen; Dec 2026) — most open multi-camera real-time model**
- arXiv 2612.03708, submitted 2 Dec 2026, "An Open Foundation for Multi-Camera Driving Video Synthesis and Real-Time Simulation" — [arXiv abstract](https://arxiv.org/abs/2612.03708)
- Base Wan2.2-TI2V-5B, 7.009B parameters. Five synchronized cameras. Bidirectional model at 1280×704 (50 steps). Causal student at 832×480 per view (4 steps per block), "real-time 10 FPS sampling on four NVIDIA A800 GPUs", ~1 s end-to-end latency for 5 views (3 GPUs denoise, 1 GPU decodes with TAEW2.2-Super). Conditioning: 3D boxes + world-anchored ground grid (ControlNet-style), camera-ID + per-pixel ray ("GeoRay") encoding, motion-aware captions, first frame. FID/FVD16 on nuScenes: 8.36/42.9 (bidirectional) vs MagicDrive-V2 34.4/146.8, UniMLVG 28.8/96.7, CTSD-3.5 36.0/89.6, OmniNWM 17.5/87.5. On PAV data: AR model 2.99/21.3 vs Cosmos3-Transfer 3.28/35.7. Trained on only 85 h of 5-camera PAV video with 160 A800 — [arXiv HTML](https://arxiv.org/html/2612.03708)
- Release (Dec 2026): inference code + 4 BF16 checkpoints (PAV-Bi, PAV-AR, nuScenes-Bi, Waymo-Bi; ~14 GB each) on HF `Magnefic/DriveForge`, Apache-2.0 for code and weights. Upstream Wan2.2 VAE, UMT5-XXL and TAEW2.2-Super keep their own licences. Training code and full technical report are not yet out ("Coming Soon") — [GitHub](https://github.com/linghaiCTL/DriveForge)

**NVIDIA Cosmos family**
- Cosmos-Predict2.5 (initial release 6 Oct 2025): checkpoints 2B and 14B, plus a 2B "auto/multiview" driving checkpoint for 7 camera views (text + image/video input). There is also a distilled 2B Text2World checkpoint (Dec 2025), DMD2 distillation, autoregressive sliding-window long-video generation and a multiview cross-attention module (Nov 2025). Code Apache-2.0, models NVIDIA Open Model License. The repo is "no longer under active development"; future work moves to Cosmos 3 — [GitHub cosmos-predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5)
- The auto/multiview checkpoint outputs 720p video at 16 FPS (per HF card, as summarised by search; not opened directly) — [HF Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B)
- Cosmos 3 (launched 31 May / 1 June 2026): Super = 64B, OpenMDW 1.1 licence, "ready for commercial and non-commercial use". Inputs are text/image/video/action and outputs include video. It supports an "autonomous vehicle (9D)" action embodiment and outputs 5–400 frames (default 189) at up to 720p. Recommended setup is 8×H100/H200/A100; 50-step generation takes ~55 s on 8×H200 and ~3 min on 2×H200. No multiview checkpoint and no distilled variant are listed — [HF Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super)
- Cosmos 3 Edge (20 July 2026, updated 25 Aug 2026): 4B, OpenMDW 1.1, video at 256p/480p, 12–30 fps, 50–150 frames. Image-to-video latency for 189 frames at 480p is 27.6 s on H100 SXM, 12.2 s on DGX Station, 137.5 s on Jetson AGX Thor, 194.8 s on Jetson T3000. Real-time video generation is not claimed — [HF Cosmos3-Edge](https://huggingface.co/nvidia/cosmos3-edge)
- A "Cosmos3-Nano-Transfer-Auto" checkpoint for driving simulation is listed by NVIDIA (search summary). A MathWorks tutorial says Auto Multiview was at the time only in Cosmos-Transfer2.5, so sources conflict on whether Cosmos 3 multiview has shipped — [NVIDIA AV blog](https://blogs.nvidia.com/blog/autonomous-vehicle-ecosystem-ai-models-developer-tools); [MathWorks blog](https://blogs.mathworks.com/autonomous-systems/?p=1688)
- Cosmos-Drive-Dreams (NVIDIA Toronto AI lab, 10 June 2025): checkpoints Cosmos-7B-AV-Sample, Cosmos-7B-Multiview-AV-Sample, Cosmos-Transfer1-7B-Sample-AV, Cosmos-7B-Single2Multiview-Sample-AV, Cosmos-7B-LiDAR-GEN-Sample-AV. Conditioning is HD-map + box renders, LiDAR depth or "World Scenario" 3D renders. The release includes 5,843 labelled 10-s clips and 81,802 synthetic 121-frame videos (~3 TB). Repo Apache-2.0, dataset commercial use allowed — [GitHub](https://github.com/nv-tlabs/Cosmos-Drive-Dreams)
- Alpamayo is a driving VLA policy family, not a world model. Alpamayo 1.5 = 8.2B Cosmos-Reason backbone + 2.3B action expert, needs ≥24 GB VRAM — [NVIDIA Alpamayo / HF blog](https://huggingface.co/blog/drmapavone/nvidia-alpamayo)

**OpenDriveLab Vista (NeurIPS 2024)**
- Code released 28 May 2024 and weights v1.0 on 6 June 2024 (HF `vista.safetensors`). Code Apache-2.0. Built on Stability AI generative-models. Conditioning: steering angle, speed, commands, trajectories, goal points. Can also score actions as a reward — [GitHub](https://github.com/OpenDriveLab/Vista)
- 576×1024 at 10 Hz, 25 frames per clip, initialised from Stable Video Diffusion, 50 sampling steps, nuScenes FID 6.9 / FVD 89.4, long-horizon rollouts to 15 s. Front camera only — [arXiv HTML](https://arxiv.org/html/2405.17398)

**GEM (EPFL VITA, CVPR 2025)**
- Code (training, sampling, evaluation, pseudo-labelling pipelines) and weights (`gem.safetensors`) on HF, Apache-2.0. Conditioning: ego-motion, object manipulation, human pose/skeleton, depth, trajectory. Trained with BDD100K and nuScenes among others. Parameters, resolution and speed are not stated in the README — [GitHub](https://github.com/vita-epfl/GEM)

**OpenDWM (SenseTime, 2025)**
- Releases Feb–May 2025: multi-view video models on SD 2.1, SD 3.0 (UniMLVG), SD 3.5 (CTSD 3.5), DFoT and SD3.5 + CogVideoX VAE (the latter "faster generation"). Also LiDAR generation (VQVAE/MaskGIT/DiT) and an experimental interactive mode with CARLA. Conditioning: text, layout (3D boxes, HD map), pose, camera parameters. Short videos up to 6 frames per iteration, long videos 6–40 frames per iteration. Needs ~32 GB GPU for short and 80 GB (A100/H100) for long video. MIT licence — [GitHub](https://github.com/SenseTime-FVG/OpenDWM)

**MagicDrive-V2 / MagicDriveDiT (CUHK et al., ICCV 2025)**
- Paper 22 Nov 2024. Code 3 Dec 2024. Stage-3 checkpoint 7 Dec 2024 (stage 1/2 weights "later"). AGPL-3.0. Up to 848×1600, frame counts up to "full" (20 s at 12 fps). Conditioning: 3D boxes, BEV maps, T5 text/weather options. Full-length generation shown on 8×H20/A800 — [GitHub](https://github.com/flymin/MagicDriveDiT)
- nuScenes FID/FVD16 measured by DriveForge: 34.4/146.8, the weakest of the baselines in that table — [DriveForge arXiv HTML](https://arxiv.org/html/2612.03708)

**Epona (Horizon Robotics / Tsinghua, ICCV 2025)**
- Code + pretrained world models + finetuned DCAE on HF. MIT licence. Inference runs on a single RTX 4090. Trajectory-conditioned, can also act as a planner — [GitHub](https://github.com/Kevin-thu/Epona)
- 2.5B parameters (1.3B spatiotemporal transformer + 1.2B next-frame DiT + 50M trajectory DiT). 512×1024 front camera. Generates >2 minutes (600 frames). On a 4090 the next-frame DiT takes ~2 s per frame at 100 steps and ~0.3 s at 10 steps. nuScenes FVD 82.8 (Vista 89.4, DrivingWorld 90.9), FID 7.5 (Vista 6.9). Planning up to 20 Hz — [arXiv HTML](https://arxiv.org/html/2506.24113)

**DrivingWorld (Dec 2024)**
- Inference code + Video VQVAE + world model weights on HF, MIT. Training code and full evaluation code still TODO. Conditioned on ego pose/yaw with 15 frames of history. Claims >40 s videos — [GitHub](https://github.com/YvanYin/DrivingWorld)

**DriveArena / DreamForge (Shanghai AI Lab PJLab-ADG; DriveArena ICCV 2025)**
- Closed-loop generative simulator: generated images feed the driving agent, whose planned trajectory goes back to a traffic manager. The "World Dreamer" has inference code, training code and pretrained weights (V1.1 trained on nuScenes + nuPlan). DreamForge-DiT (autoregressive multi-view, conditioned on road layout + 3D boxes + text) was integrated on 22 May 2025 — [GitHub DriveArena](https://github.com/pjlab-ADG/DriveArena); [DreamForge arXiv](https://arxiv.org/html/2409.04003v4)

**comma.ai**
- commaVQ (2023): MIT. 100,000 minutes of driving video compressed to 128 tokens/frame (8×16 grid, 10-bit) at 20 FPS. Releases the VQ encoder/decoder and a GPT world model trained on 3M minutes — [GitHub commaVQ](https://github.com/commaai/commavq)
- New comma world model (blog 17 Mar 2026; driving model merged 19 Jan 2026): ~2B block-causal Diffusion Transformer with rectified flow plus a 50M/100M ViT compressor. Two cameras at only 3×128×256 each, 5 FPS samples. Conditioned on 2 s past context and 6-DOF actions. ~12.2 frames/s per GPU with KV cache and 15 Euler steps. Trained on ~2.5M minutes of fleet video and used to train the openpilot policy offline. The post does not say whether its weights or training code are released — [comma blog 0.11](https://blog.comma.ai/011release/)

**2026 papers without confirmed open weights**
- ZYT-World (ZYT AI Team, 18 Sep 2026): a single 5B DiT that can start from Wan weights. Native 7-view rig (4 fisheye >180° + 3 pinhole, ~720p native). Conditioned on Plücker camera adapters, ego-motion AdaLN and pixel-aligned layout (boxes, signals), with implicit memory for revisits. 40-step teacher → one-step streaming generator (TF + causal CD + self-rollout DMD). 19M TinyVAE (59.8× faster than the Wan decoder), W8A8. Generator 107.7× faster than the teacher. "Real-time throughput is 4 FPS for the full seven-view rig on the two-GPU setup". 30 s rollouts. No code/weights release statement found — [arXiv abstract](https://arxiv.org/abs/2609.21712); [arXiv PDF](https://arxiv.org/pdf/2609.21712)
- CausalDrive (13 June 2026; ECCV 2026): front-view, conditioned on first frame + ego trajectory + text, does not take future NPC layouts. Context-Forced DMD distillation. "Interactive speeds of 12 FPS" (GPU not stated in abstract). No code link — [arXiv](https://arxiv.org/abs/2606.15341)
- Xiaomi Auto World Model 2.0 (1 Nov 2026, v2 14 Dec 2026): streaming causal multi-view model (View-Temporal Attention, multi-view RoPE, Gated Linear Attention). Uses WorldRec 2.0 to reconstruct static + dynamic 3D Gaussians in one forward pass as scene context. Distillation-based post-training. Speed, size and release not stated in abstract — [arXiv](https://arxiv.org/abs/2611.01677)
- M4World (Meituan / CAS / BIT; v2 15 Dec 2026): surround-view video + synchronized LiDAR, object manipulation, "online causal generation in only four denoising steps", minute-long streaming. Release not stated — [alphaXiv](https://www.alphaxiv.org/abs/2607.14005)
- Other 2026 names that came up but were not checked: WorldDrive (NeurIPS 2026, GitHub TabGuigui/WorldDrive), OpenDriveLab WorldEngine (3DGS-based post-training framework, checkpoints 15 Sep 2026), BoschDreams-7V (arXiv 2611.36334), DriveVerse (arXiv 2612.17071), SV-WAM (arXiv 2609.03602) — [search results: WorldDrive](https://github.com/TabGuigui/WorldDrive), [WorldEngine](https://github.com/OpenDriveLab/WorldEngine), [BoschDreams-7V](https://arxiv.org/pdf/2611.36334), [DriveVerse](https://arxiv.org/pdf/2612.17071)

**UniScene (CVPR 2025)**
- Occupancy-centric: it generates semantic occupancy first, then video and LiDAR. There is an HF repo `Arlolo0/UniScene`, but the contents (weights vs code) were not confirmed — [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_UniScene_Unified_Occupancy-centric_Driving_Scene_Generation_CVPR_2025_paper.html); [HF](https://huggingface.co/Arlolo0/UniScene/blame/main/README.md)

### Inferences
- Synthesis table (from the findings above; "?" = not found):

| Model (date) | Open? | Licence | Params | Res. / cams | Speed |
|---|---|---|---|---|---|
| OmniDreams (Jun 2026) | code + gated weights | Apache-2.0 / NVIDIA OML (commercial OK) | 2B | 704×1280, front cam released (paper: 4–7 views) | 52–68 FPS on 1 GB300; 105 FPS 4-view on 16 GB300 |
| DriveForge (Dec 2026) | inference code + 4 weights | Apache-2.0 | 7B | 832×480 ×5 cams (AR) / 1280×704 (bi) | 10 FPS, ~1 s latency on 4×A800 |
| Cosmos-Predict2.5 auto/multiview (Oct–Nov 2025) | code + weights | Apache-2.0 / NVIDIA OML | 2B | 720p, 7 cams | offline (not stated) |
| Cosmos 3 Super/Edge (May/Jul 2026) | weights | OpenMDW 1.1 (commercial OK) | 64B / 4B | ≤720p / ≤480p, single view | ~55 s per clip on 8×H200 / 12–195 s per clip |
| Epona (Jun 2025) | code + weights | MIT | 2.5B | 512×1024, front | ~0.3 s/frame on 4090 at 10 steps |
| Vista (Jun 2024) | code + weights | Apache-2.0 (code) | SVD-based (?) | 576×1024, front, 10 Hz | offline, 50 steps |
| MagicDrive-V2 (Dec 2024) | code + stage-3 weights | AGPL-3.0 | ? | up to 848×1600, multi-view | offline, 8 GPUs |
| OpenDWM (2025) | code + weights | MIT | ? | multi-view | offline, 32–80 GB GPU |
| GEM, DrivingWorld | code + weights | Apache-2.0 / MIT | ? | front | offline |
| ZYT-World, CausalDrive, Xiaomi WM 2.0, M4World (2026) | paper only | – | 5B / ? | 7 / 1 / multi / multi cams | 4 FPS 7-view on 2 GPUs / 12 FPS / ? / 4 steps |

- FVD numbers are not comparable across papers: they use different datasets, frame counts and FVD implementations (e.g. Vista 89.4 on nuScenes front-camera vs DriveForge 42.9 FVD16 multi-view vs OmniDreams 24.8 StyleGAN-V FVD on NVIDIA's own data).
- For commercial use the cleanest options are DriveForge (Apache-2.0, check upstream Wan2.2 parts), OmniDreams/Cosmos (NVIDIA Open Model License or OpenMDW, commercial use allowed), Epona/DrivingWorld/OpenDWM/commaVQ (MIT) and GEM/Vista (Apache-2.0 code). Models built on Stable Diffusion/SVD may carry the base model's licence restrictions; not verified here. MagicDrive-V2 is AGPL-3.0.

### Gaps
- No direct check of the following: Panacea, the DriveDreamer family (DriveDreamer-2, DriveDreamer4D, ReconDreamer), InfinityDrive, UniScene weights, WorldDrive, BoschDreams-7V, DriveVerse. Their release status, licence and speed are unknown here.
- Parameter counts for Vista, GEM, MagicDrive-V2 and OpenDWM, and per-clip generation times for most offline models, were not stated in their READMEs.
- Cosmos-Predict2.5 auto/multiview resolution/FPS comes from a search summary of the HF card, not a direct read. Whether a Cosmos 3 multiview driving checkpoint ("Cosmos3-Nano-Transfer-Auto") is public is conflicting/unconfirmed.
- Whether comma's 2026 2B world model weights are public is not stated anywhere found.
- DriveForge affiliations were inferred from author names only (not confirmed).

## Q2. Which run in real time or near real time, on what hardware, and which could be distilled to real time?

### Takeaway
Real-time open driving world models now exist, but only on datacenter hardware. OmniDreams runs single-view 720p at 52–68 FPS on one NVIDIA GB300, and DriveForge runs 5 views at 832×480 at 10 FPS on 4×A800. Nothing open has been shown running in real time on a consumer GPU at Tesla-like quality, let alone on an in-car chip. The recipe to get there (2–4-step Self-Forcing/DMD distillation, tiny VAE decoder, INT8 quantization, KV cache) is now standard and public.

### Cited Findings
- OmniDreams: 2-step Self-Forcing model. "68 FPS videos at 720p" on one GB300 (118 ms per 8-frame chunk). 4 views at 105 FPS on 16 GB300 — [arXiv HTML](https://arxiv.org/html/2606.03159). The HF card gives ~52 FPS at 720p on one GB300 and lists H100, B300 and RTX 6000 Pro as tested hardware, without speed figures for them — [HF card](https://huggingface.co/nvidia/omni-dreams-models)
- DriveForge: "real-time 10 FPS sampling on four NVIDIA A800 GPUs", ~1 s latency for 5 views at 832×480. The README mentions CPU KV-cache offload for low-VRAM single-GPU use but gives no single-GPU FPS — [arXiv HTML](https://arxiv.org/html/2612.03708); [GitHub](https://github.com/linghaiCTL/DriveForge)
- ZYT-World (not released): 4 FPS for 7 views on two GPUs after one-step distillation, TinyVAE and W8A8 — [arXiv PDF](https://arxiv.org/pdf/2609.21712)
- CausalDrive (not released): 12 FPS, front view — [arXiv](https://arxiv.org/abs/2606.15341)
- comma world model (release unclear): ~12.2 frames/s per GPU at 2×128×256 using KV cache and 15 Euler steps — [comma blog](https://blog.comma.ai/011release/)
- Epona: on one RTX 4090, ~0.3 s per 512×1024 frame at 10 steps (~3 FPS), ~2 s at 100 steps. Its planner (not the video generator) reaches 20 Hz — [arXiv HTML](https://arxiv.org/html/2506.24113)
- Cosmos 3 Edge (4B): 12–195 s per 189-frame 480p clip depending on hardware (H100 to Jetson). Not real time — [HF](https://huggingface.co/nvidia/cosmos3-edge)
- Cosmos 3 Super: ~55 s per 50-step video on 8×H200 — [HF](https://huggingface.co/nvidia/Cosmos3-Super)
- Public distillation tooling: Cosmos-Predict2.5 ships DMD2 distillation, a distilled 2B checkpoint and a distillation guide — [GitHub](https://github.com/nvidia-cosmos/cosmos-predict2.5). OmniDreams ships FlashDreams, an open streaming inference stack (TensorRT, CUDA Graphs) — [HF card](https://huggingface.co/nvidia/omni-dreams-models); [arXiv HTML](https://arxiv.org/html/2606.03159)

### Inferences
- Best distillation candidates: DriveForge's bidirectional 1280×704 checkpoints (already have an AR student; could be pushed further with fewer steps, a smaller backbone or INT8). Cosmos-Predict2.5 2B auto/multiview (7 views, NVIDIA's own DMD2 + sliding-window AR tooling). Epona (MIT, 2.5B, already autoregressive; 10 steps → 1–2 steps would bring it to roughly real time on a 4090 by a simple steps ratio, though this is not demonstrated).
- A 1B, 1–2-step, INT8 model with a tiny decoder at screen resolution (like Tesla's) is the shape that public recipes point to (OmniDreams 2B/2-step, ZYT 1-step + TinyVAE + W8A8). Shrinking to 1B and running on embedded hardware is not demonstrated by any open project.
- GB300/A800 numbers mean "real time on a server". For a car or a desktop RTX 4090/5090, expect a 5–20× slowdown vs GB300. This is an estimate from relative hardware capability, not measured in any source.

### Gaps
- No source gives OmniDreams FPS on H100 or RTX 6000 Pro, or DriveForge FPS on a single GPU.
- No open model reports on-device (Jetson Thor / automotive SoC) real-time video generation. Cosmos 3 Edge numbers show minutes per clip on Jetson.

## Q3. Feed-forward 3D reconstruction / Gaussian splatting that could render a live 3D view without a generative model

### Takeaway
Feed-forward driving 3DGS (STORM, DrivingForward, DGGT, ReconDrive and others) can turn surround-camera frames into Gaussians in one pass and then render any viewpoint, including a virtual camera above or behind the car, in real time. Quality degrades for unseen areas and novel viewpoints far from the cameras. A hybrid "feed-forward Gaussians + diffusion refiner" is what Xiaomi WM 2.0 and DGGT do, and what an independent YouTuber believes Tesla does.

### Cited Findings
- STORM (NVIDIA, ICLR 2025): feed-forward, self-supervised reconstruction of dynamic scenes (3D Gaussians + scene flow) from sparse multi-view sequences, "real-time rendering (once Gaussians are generated)". Code public under the NVIDIA License (non-standard). No official checkpoint ("We cannot share an official checkpoint at this moment"). Trained on Waymo with 8 GPUs, tested on A100 — [GitHub](https://github.com/NVlabs/GaussianSTORM)
- DrivingForward (AAAI 2025): feed-forward 3DGS from flexible surround-view input on nuScenes. At inference only a depth network and a Gaussian network run, described as real-time reconstruction. Code at github.com/fangzhou2000/DrivingForward — [arXiv](https://arxiv.org/html/2409.12753v2); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/32793)
- DGGT (Dec 2025; CVPR 2026 per a citing paper): single-pass 4D reconstruction from unposed images with dynamic and lifespan heads, plus diffusion-based rendering refinement. No code link on arXiv — [arXiv](https://arxiv.org/abs/2512.03004)
- ReconDrive (Mar 2026): feed-forward 4D Gaussian splatting from two surround-camera snapshots, ~15 s instead of tens of minutes, matching optimiser PSNR on nuScenes — [alphaXiv](https://www.alphaxiv.org/abs/2603.07552)
- Other 2025–2026 feed-forward driving 4D methods seen but not checked: DrivingScene (ICASSP 2026), Envision4D, IGGLoop, IGRecon4D, FreeForward4D, MCSplat — [DrivingScene](https://arxiv.org/pdf/2510.24734); [Envision4D](https://arxiv.org/pdf/2606.10656); [IGGLoop](https://arxiv.org/pdf/2611.41178); [IGRecon4D](https://arxiv.org/pdf/2611.21126)
- Xiaomi Auto World Model 2.0 uses WorldRec 2.0 to reconstruct static and dynamic 3D Gaussians "in a single forward pass" and feeds the renderings to the generative model as scene context — [arXiv](https://arxiv.org/abs/2611.01677)
- OpenDriveLab WorldEngine turns scenarios into real-time-renderable 3DGS simulation environments (checkpoints 15 Sep 2026) — [GitHub](https://github.com/OpenDriveLab/WorldEngine)
- An independent creator rebuilt a Reality-View-like view from ~13 min of six-camera Tesla footage with Gaussian splats (offline, ~3 h of refining). They believe Tesla uses a similar 3D approach plus diffusion for the "last 10%". This is their belief, not a Tesla statement — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)

### Inferences
- For the "camera above/behind the car" view, a 3D intermediate (feed-forward Gaussians or occupancy) is the natural open route. All open generative world models found render ego/sensor camera views, not a free third-person viewpoint.
- A practical open prototype: STORM/DrivingForward-style feed-forward Gaussians from surround cameras → render a chase-cam view → a small distilled diffusion refiner (OmniDreams/DriveForge-style, conditioned on the previous output frame) to fill holes and add photorealism. This mirrors Tesla's description (encoder features + previous frame) and Xiaomi's WorldRec + generator design.
- Per-scene-optimized methods (OmniRe, StreetGaussians) render in real time but need minutes of optimization per scene, so they are not "live".

### Gaps
- OmniRe/drivestudio and StreetGaussians were not checked in this session (no search results returned). Their licences and render FPS are unverified here.
- Concrete feed-forward reconstruction latency (ms per frame) for STORM, DrivingForward and DGGT was not found in the pages read.
- No open project was found that renders a live third-person driving view from feed-forward reconstruction on a car.

## Q4. Overall verdict: is there an open model with Tesla-level photorealism AND real-time speed today?

### Takeaway
No — not in the Tesla sense. As of 19 Dec 2026, open models reach real time only on datacenter GPUs, render ego-camera views rather than a free virtual chase camera, and are conditioned on frames, maps and boxes rather than a driving network's internal features. The closest are NVIDIA OmniDreams (2B, 720p, 52–68 FPS on one GB300, commercial-use licence, front camera only in the public weights) and DriveForge (Apache-2.0, 5 cameras at 10 FPS on 4×A800). Building a Reality-View-like system on these plus feed-forward 3DGS is feasible for a well-resourced team, but none of it has been shown on embedded hardware.

### Cited Findings
- Tesla reference (Not a Tesla App, 23 Nov 2026): Reality View is a separate ~1B-parameter model. It branches off the FSD vision encoder output and also takes its previous output frame (add noise, then denoise into the next frame). Each cycle makes 8 images at 36 fps. It uses "half a TRIP out of three" on one of the car's two chips, with a virtual camera above the car. Musk said "the latency is a bit high due to compute constraints". Tesla's in-car model is a much smaller version of a world model used since 2025 for synthetic training data — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video); also reported as 1B parameters at 36 fps by [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/)
- Closest open real-time model: OmniDreams 2B, 704×1280, 52–68 FPS on one GB300; the public checkpoint is front-camera only and gated, under the NVIDIA Open Model License (commercial OK) — [HF card](https://huggingface.co/nvidia/omni-dreams-models); [arXiv HTML](https://arxiv.org/html/2606.03159)
- Most open multi-camera real-time model: DriveForge 7B, Apache-2.0, 5 views at 832×480, 10 FPS, ~1 s latency on 4×A800 — [GitHub](https://github.com/linghaiCTL/DriveForge); [arXiv HTML](https://arxiv.org/html/2612.03708)
- NVIDIA's on-device Cosmos 3 Edge (4B) still takes 12–195 s per clip, real time not claimed — [HF](https://huggingface.co/nvidia/cosmos3-edge)
- The strongest real-time multi-view industrial models (ZYT-World 7 views at 4 FPS on 2 GPUs; Xiaomi WM 2.0; CausalDrive 12 FPS) have no confirmed open weights — [ZYT arXiv](https://arxiv.org/pdf/2609.21712); [Xiaomi arXiv](https://arxiv.org/abs/2611.01677); [CausalDrive arXiv](https://arxiv.org/abs/2606.15341)

### Inferences
- Photorealism: OmniDreams and DriveForge are trained on large real-world driving data (21k h for OmniDreams) at 720p-class resolution and are probably in the same visual class as Tesla's display. No side-by-side comparison exists, and Tesla's claims are not independently measured.
- Real-time on the car is the missing piece: Tesla runs ~1B on a fraction of an automotive chip, while open models need GB300 or 4×A800 for real time.
- Viewpoint/conditioning mismatch: Tesla conditions on its driving network's encoder features and renders a bird's-eye/chase view. Open models condition on RGB frames, HD maps, boxes and trajectories and output camera views. An open replication would need either a 3D intermediate (feed-forward 3DGS) or retraining with a novel-view target.
- Plausible "do it ourselves" path: start from OmniDreams (2B, already 2-step, FlashDreams) or DriveForge (Apache-2.0, multi-view, AR student). Add a feed-forward 3DGS front end (STORM/DrivingForward) to render the chase-cam view. Fine-tune a small (~1B) causal diffusion refiner conditioned on the previous output frame + rendered view. Then distil to 1–2 steps with TinyVAE and INT8. Training would need multi-GPU clusters, judging by the compute these papers used (DriveForge: 160 A800 for the base, 16 A800 for distillation; OmniDreams post-training: 8×H100 minimum).

### Gaps
- No published measurement of Tesla Reality View quality (FVD/FID) or exact resolution and diffusion steps. Tesla figures are company or Musk statements.
- No open benchmark compares OmniDreams and DriveForge head-to-head, or against Tesla.
- The "startup that will open-source a world model" mentioned by the user was not identified within this driving-specific scope.
