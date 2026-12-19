# Feasibility: building a small open "Reality View" ourselves (as of 19 Dec 2026)

Scope: a student at a French engineering school with a Slurm GPU cluster and a Mac wants to rebuild something like Tesla FSD v15 "Reality View" with open data and open models. These notes cover the target, datasets and licences, four technical routes (A to D), training budgets from real papers, 2026 GPU prices, real-time inference on consumer and embedded hardware, and a 4 to 8 week prototype.

## Q0. What exactly is the target (what Tesla reportedly built)?

### Takeaway
Reality View is reportedly a ~1B-parameter diffusion model, separate from the 3B driving model, that reads the same vision-encoder features and turns the previous output frame (with added noise) into the next frame, in 8-frame chunks at 36 fps, from a virtual camera above the car, on a small slice of the AI4 computer. All details come from Elon Musk's posts as relayed by the press. Tesla has published no technical paper.

### Cited Findings
- About 1B parameters, separate from FSD's driving model, using the same vision-encoder data. Each step takes the previous Reality View frame, adds noise and denoises it into the next frame. Each cycle produces 8 images at 36 fps. The virtual camera sits above the car. Musk's X post is dated 22 Nov 2026 and FSD v15 began rolling out to a small group the weekend before 23 Nov 2026 — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- Musk said latency is "a bit high due to compute constraints" and that Tesla has a way to cut about 35% of the delay. Wide release was announced for the Holiday Update — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- Compute: "half a TRIP out of three" accelerators on one of the computer's two chips — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video). Another outlet gives "20 TOPS of an AI4 TRIP accelerator" — [besthub.dev](https://www.besthub.dev/articles/tesla-fsd-v15-reality-view-end-to-end-ai-generates-photorealistic-3a-game-world-in-real-time-on-20-tops-5de6d1d36f69). Wccftech (24 Nov 2026) says the model "employs a conditional mean-flow approach", is built on Tesla's Universal Vision Encoder (UVE) features, and that interleaving newer UVE features throughout the diffusion transformer's layers could cut latency by about 35%. It gives 8 images at 36 FPS "matching the vehicle's user-interface resolution", with no pixel value — [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/)
- Musk says Tesla has had a much larger "pixel-perfect world model" since last year, used to generate synthetic training data. The in-car model is a much smaller version — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- AI4 compute is disputed: about 500 TOPS for the system per Not a Tesla App, 1,000 TOPS per chip in one Electrek table, or Electrek's own estimate of 100 to 150 TOPS across both chips. Each SoC has 3 TRIP NPU cores and the board has 2 SoCs — [Electrek AI4 vs Thor](https://electrek.co/2025/11/25/tesla-ai4-vs-nvidia-thor-reality-self-driving-computers/), [Not a Tesla App hardware history](https://www.notateslaapp.com/news/3521/how-teslas-fsd-hardware-has-changed-over-the-years), [WikiChip FSD NPU](https://fuse.wikichip.org/?p=2707)
- MeanFlow (Geng, Deng, Bai, Kolter, He, NeurIPS 2025) is a one-step generative method that models average velocity. It reaches FID 3.43 with 1 network evaluation on ImageNet 256 trained from scratch, without distillation — [arXiv 2505.13447](https://arxiv.org/html/2505.13447v1). This is the likely technique behind "mean-flow" if that report is right.
- A community rebuild, **dashsplat** (Ryan Vogel, public 22 Nov 2026, Apache-2.0 code), reconstructs a Tesla drive from its six dashcams as Gaussian splats and draws the chase view with NVIDIA Difix-ref (one diffusion step per frame). Vogel reportedly said pure diffusion approaches "failed" and believes Tesla combines a 3D method with diffusion for the "last 10%" — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video), [Radiance Fields](https://radiancefields.com/dashsplat-rebuilds-a-tesla-drive-in-gaussian-splats), [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)
- Commentators note that the display shows camera imagery mapped onto 3D shapes. It can look confident when wrong and does not clearly show what FSD detected — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)

### Inferences
- The task is mainly **live re-rendering from a new viewpoint** (camera features in, chase view out), not long-horizon forecasting. Every frame is re-anchored on fresh sensor features, so errors cannot pile up over minutes as they do in free-running world models such as Oasis or Vista rollouts. This makes a small model (100M to 1B) much more plausible than for a "dream the future" world model.
- The "previous frame + noise → denoise" trick is close to SDEdit/img2img with one or a few steps, conditioned on features. Open building blocks that do exactly this already exist: StreamDiffusion, SD-Turbo, Difix, Self-Forcing.
- If ~20 TOPS INT8 is really enough on AI4, a well-optimized ~1B one-step model should fit on a single RTX 4090/5090 or Jetson Thor, which have far more compute. Model design and distillation are the hard part, not raw compute.

### Gaps
- No Tesla paper, resolution, latency in milliseconds, training data or training compute is public. "Conditional mean-flow" comes from one secondary outlet (Wccftech), presumably relaying Musk's posts. One headline URL says "10B parameters" ([st-hakky](https://book.st-hakky.com/en/news/tesla-onboard-ai-10b-parameter-generative-model-36fps)), which conflicts with the 1B figure given everywhere else; probably a typo.
- How Tesla obtains ground-truth chase-view images for training is not public. The likely answer is its larger world model or reconstruction, but that is speculation.

## Q1. Which open datasets can be used, under what licences, and how to get a third-person ground-truth view?

### Takeaway
There is plenty of open multi-camera driving data: nuScenes, Waymo, Argoverse 2, NVIDIA PhysicalAI-AV (1,700 h, 7 cameras), plus front-camera OpenDV-YouTube (1,700 h), commaVQ and comma2k19. Almost all of it is non-commercial or tightly restricted, which is fine for school research. **No real dataset contains a third-person chase-camera ground truth.** It must come from a simulator (CARLA, exact and free) or from 3D reconstruction (Gaussian splatting) rendered from a virtual camera and cleaned up by a one-step diffusion "fixer" (the dashsplat approach).

### Cited Findings
**Real multi-camera datasets**
- **nuScenes**: 1,000 scenes of 20 s each, 6 cameras + 5 radars + 1 lidar, 360°. Licence CC BY-NC-SA 4.0 (non-commercial) — [nuScenes paper, arXiv 1903.11027](https://arxiv.org/pdf/1903.11027)
- **Waymo Open**: Perception = 2,030 segments of 20 s at 10 Hz (390,000 frames), 5 cameras (front and sides). End-to-End Driving dataset = 5,000 segments of 20 s with 8 cameras covering 360°, plus trajectories and route text. "Licensed for non-commercial use", research only — [Waymo Open about](https://waymo.com/open/about). Custom agreement (March 2025 version); redistribution only to people who registered; commercial use needs a separate licence — [Waymo licensing](https://waymo.com/open/licensing)
- **Argoverse 2 Sensor**: 1,000 sequences with 7 ring cameras + 2 stereo cameras + lidar + 6-DoF poses. CC BY-NC-SA 4.0 — [Argoverse 2 paper, arXiv 2301.00493](https://arxiv.org/pdf/2301.00493)
- **NVIDIA PhysicalAI-Autonomous-Vehicles**: 1,700 h, 306,150 clips of 20 s, 25 countries and 2,500+ cities (10,364 clips from France), **7 cameras at 1080p 30 fps**, top 360° lidar on 298,324 clips, radar on 160,760 clips, egomotion and calibration, **133 TB** in total. Latest version 26.12 — [HF dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/README.md)
  - Licence ("NVIDIA Autonomous Vehicle Dataset License Agreement"): limited to AV use cases; the card says "commercial/non-commercial AV use per the license agreement". **No redistribution and no derivative works. The licence expires 12 months after download and copies must be destroyed.** No surveillance or de-anonymization. Gated access — [HF dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/README.md)
  - An academic user asked on NVIDIA's forum whether a copy on shared HPC storage is allowed; no answer was visible — [NVIDIA forum](https://forums.developer.nvidia.com/t/physicalai-av-dataset-license-clarification-for-academic-use-shared-hpc-storage-and-publishing-results/386658)
- **NATIX multi-camera** (used by Valeo for its scaling study): ~5,500 h collected June to December 2025 in 28 countries; access-controlled and non-commercial; a first 100 h public subset, target 2,000+ h — [Valeo VATIX GitHub](https://github.com/valeoai/VATIX), [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)

**Front-camera / large-scale video**
- **OpenDV-YouTube**: 1,700+ h, 244 cities in 40 countries, mostly 1080p. About 3 TB raw videos and ~24 TB as extracted frames. Mini subset of 25 h is ~44 GB raw / 390 GB processed. The video list is "under YouTube license" and the code is Apache-2.0 — [OpenDriveLab/DriveAGI](https://github.com/OpenDriveLab/DriveAGI). The language annotations on HF are cc-by-nc-sa-4.0 — [HF OpenDV-YouTube-Language](https://huggingface.co/datasets/OpenDriveLab/OpenDV-YouTube-Language/blob/main/README.md?code=true). Vista used ~1,735 h after filtering — [Vista paper](https://arxiv.org/html/2405.17398v4)
- **commaVQ**: MIT licence, 100,000 heavily compressed driving videos (VQ tokens) — [HF commaVQ](https://huggingface.co/datasets/commaai/commavq/blob/main/README.md). **comma2k19**: MIT, 33+ h of highway commute in California — [HF comma2k19](https://huggingface.co/datasets/commaai/comma2k19/blame/main/README.md)
- **BDD100K**: 100,000 videos at 30 fps, 720×1280; OpenViGA used 778 h of training video from it — [OpenViGA, arXiv 2509.15479](https://arxiv.org/html/2509.15479v1)

**Simulators (exact chase-camera ground truth)**
- **CARLA**: code is MIT and CARLA's own assets are CC-BY. Unreal Engine has its own licence, and pedestrian models cannot be redistributed outside the provided executable — [CARLA README](https://raw.githubusercontent.com/carla-simulator/carla/ue4-dev/README.md)
- CausalDrive mixes nuPlan logs (80%) with CARLA/Bench2Drive clips (20%) in its benchmark, showing that CARLA data is used alongside real data in 2026 driving world models — [CausalDrive, arXiv 2606.15341](https://arxiv.org/html/2606.15341)
- Matrix-Game 2.0 built ~1,200 h of training video from Unreal Engine and GTA5 pipelines, including 574 h of "game-driver" data — [Matrix-Game 2.0, arXiv 2508.13009](https://arxiv.org/html/2508.13009v3)

**Making pseudo ground truth from real data (reconstruction)**
- dashsplat calibrates the six Tesla cameras from the footage alone (0.81 to 0.97 px reprojection error), builds the road as a 1 to 2 cm/texel texture, makes static objects into Gaussian splats (4.08 M splats for a 55 s stretch) and vehicles into rigid splat models, then redraws the chase view with Difix-ref in one diffusion step per frame (3,183 frames) — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)
- Limits: 53.1% of the ground within 40 m is predicted rather than photographed, the sky is ~78% invented, large signs come out as garbled text, and orbiting more than ~2.3° from the chase pose makes the viewer fall back to raw splats — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)
- Model licences inside dashsplat: Difix-ref (NVIDIA research, non-commercial, built on SD-Turbo under the Stability Community License), MapAnything (CC BY-NC 4.0), Depth Anything 3 Large (Apache-2.0 on the model card vs CC BY-NC 4.0 in the README), Mask2Former trained on Cityscapes (non-commercial data) — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)

### Inferences
- Best data mix for a student project:
  1. **CARLA paired data** (6 surround cameras + chase camera rendered at the same timestamps) gives exact supervision for free and unlimited quantity.
  2. **nuScenes / Waymo / Argoverse 2 / PhysicalAI-AV** for real-world appearance, with pseudo chase views from reconstruction.
  3. **OpenDV-YouTube** for generic driving appearance pre-training (front view only).
- For a school project, the non-commercial licences are not a blocker. They do block any later startup use without new agreements. PhysicalAI-AV's 12-month expiry and no-derivatives clause make it the riskiest choice for a project that publishes trained weights.
- Storage matters: PhysicalAI-AV is 133 TB in total and OpenDV frames are ~24 TB. Start with nuScenes (much smaller), the OpenDV 25 h mini subset, or a slice of PhysicalAI-AV.

### Gaps
- Exact current nuScenes and Argoverse 2 terms pages were not fetched; the CC BY-NC-SA 4.0 status comes from their papers.
- Whether Waymo's licence restricts publishing generative models trained on it: not checked in the full terms.
- The BDD100K licence was not checked.
- No public paired real-world dataset with a real chase camera (a drone or follow car filming the ego car) was found.

## Q2. Route A — no heavy generative model: perception (depth, segmentation, 3D boxes) + game-engine / Three.js rendering

### Takeaway
This is the easiest route and already runs in real time on one GPU: camera-only 3D detection at ~30 FPS and small monocular depth at 100+ FPS. It produces a clean "FSD visualization" look (stock car models on a road), not photorealism. The look depends entirely on the assets and the renderer; it cannot show what the cameras actually see (textures, signs, odd objects) unless camera images are projected onto the geometry.

### Cited Findings
- StreamPETR (ICCV 2023, open source): camera-only multi-view 3D detection on nuScenes. The R50 "lightweight" model reaches 45.0% mAP at 31.7 FPS on an RTX 3090 (FP32, batch of 6 views, no flash attention); the V2-99 backbone runs at 12.5 FPS. The repo mentions TensorRT inference — [StreamPETR paper](https://arxiv.org/pdf/2303.11926.pdf), [GitHub](https://github.com/topdatascience/StreamPETR)
- Depth Anything V2 Small at 518 px: 127 FPS FP16 with TensorRT on a laptop RTX A2000 (trtexec), with INT8 slower than FP16 in that report — [NVIDIA forum thread](https://forums.developer.nvidia.com/t/depthanythingvb2/324397)
- Depth Anything 3 on Jetson: TensorRT brought inference from 153 ms to ~23 ms on an Orin NX 16GB — [Open Robotics discourse](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364). A DA3 Small PyTorch deployment on AGX Orin ran at only 6 FPS — [Seeed wiki](https://wiki.seeedstudio.com/deploy_depth_anything_v3_jetson_agx_orin/)
- dashsplat's three.js + Spark viewer renders its splat scene at 60 fps at 3200×2000 in Chrome on an Apple M5 Max — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)
- dashsplat found that re-projecting photographs onto geometry "failed" when depth was wrong — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)

### Inferences
- Expected quality: a classic FSD visualization (grey road, stock car models, lane lines). It can look polished with good assets and lighting (Three.js PBR, Unreal), but it is not "Reality View photoreal". Adding camera textures projected onto depth gives a "2.5D" look with stretching artifacts wherever depth is wrong.
- Compute cost: close to zero. Pretrained models run on the cluster or a single consumer GPU; optional fine-tuning is at most tens of GPU-hours.
- Main risks: depth scale errors from monocular models, flicker between frames, and the "toy" look. It is valuable as a baseline and as **conditioning input** for Routes B and C (boxes, depth, semantics).

### Gaps
- No direct FPS figures were found for a full pipeline (detection + depth + rendering) on a Mac or on Jetson Thor.
- No published side-by-side comparison of "perception + game engine" against a diffusion re-rendering for perceived realism.

## Q3. Route B — feed-forward 3D reconstruction / Gaussian splatting rendered from a virtual camera

### Takeaway
Feed-forward Gaussian-splatting models for driving already exist: STORM reconstructs in ~200 ms, DrivingForward handles 6 images in under 1 s, and EVolSplat, DrivingScene and PointForward also exist. Rendered splats are real-time even on a Mac. The weak point is everything the cameras did not see from the chase viewpoint (car roof, sky, behind objects). A **one-step diffusion fixer** (Difix, built on SD-Turbo) can clean those regions and is fast enough for real time on a 4090 at modest resolution. This "3D + light diffusion" hybrid is what dashsplat does offline, and what Vogel believes Tesla does.

### Cited Findings
- **STORM** (NVIDIA, ICLR 2025): feed-forward; reconstructs large outdoor dynamic scenes "in 200ms" as 3D Gaussians with velocities, supports real-time rendering, evaluated on Waymo, nuScenes and Argoverse 2. +2.1 to 4.7 PSNR over earlier feed-forward methods in dynamic regions. Code: NVlabs repository — [arXiv 2501.00602](https://arxiv.org/html/2501.00602v1), [NVIDIA project page](https://research.nvidia.com/labs/avg/publication/yang.huang.etal.iclr2025)
- **DrivingForward** (AAAI 2025): jointly trains a pose network, a depth network and a Gaussian network; synthesizes a 6-image surround scene within one second; beats other feed-forward methods on nuScenes — [arXiv 2409.12753](https://arxiv.org/html/2409.12753v2)
- **EVolSplat** (2025): feed-forward 3DGS for urban scenes with efficient reconstruction and real-time rendering from sparse vehicle cameras — [arXiv 2503.20168](https://arxiv.org/html/2503.20168v1). **DrivingScene** (2025): online 4D reconstruction from two consecutive surround-view frames — [arXiv 2510.24734](https://arxiv.org/html/2510.24734v1). **PointForward** (2026) targets the layering artifacts of per-pixel Gaussian prediction — [arXiv 2605.11594](https://arxiv.org/html/2605.11594)
- **Difix3D+** (NVIDIA, CVPR 2025): a single-step diffusion model fine-tuned from Stable Diffusion that removes NeRF/3DGS rendering artifacts. It works as a post-processing step on rendered views and "can operate at near real time on modern NVIDIA GPUs". It struggles where the 3D reconstruction has entirely failed — [arXiv 2503.01774](https://arxiv.org/html/2503.01774v1), [project page](https://research.nvidia.com/labs/toronto-ai/difix3d)
- **StreamDiffusion**: SD-Turbo with 1 step reaches 93.9 fps img2img (106.2 fps txt2img) on an RTX 4090 + i9-13900K — [arXiv 2312.12491](https://arxiv.org/html/2312.12491v2), [PC Watch](https://pc.watch.impress.co.jp/docs/news/1557249.html)
- **dashsplat** cost (offline, per-scene optimisation): on a rented L40S at $1.11/h, about 4.7 compute hours and $5.27 per minute of driving. On an M5 Ultra Mac, about 70 times slower than real time. The chase video alone costs 85.7 to 102.1 min of compute per minute of video on the M5 Ultra — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)
- dashsplat's chase-view flicker is reported as lower than the real camera's — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat)

### Inferences
- A real-time Route B pipeline is plausible: surround cameras → STORM/DrivingForward-style feed-forward Gaussians (~0.2 to 1 s per reconstruction, so it would have to run asynchronously or every N frames) → render the chase view (real-time) → one-step Difix/SD-Turbo-style fixer (~90 fps at 512 px on a 4090 per StreamDiffusion numbers, slower at higher resolution) → previous-frame blending for stability.
- Reconstruction latency (~200 ms for STORM) is the bottleneck for a live 36 fps feel. Solutions: reuse the last Gaussians and move only the virtual camera and ego car between updates, or predict Gaussians incrementally.
- Cost: inference with pretrained weights is cheap. Fine-tuning a Difix-like fixer on driving chase views (CARLA pairs + pseudo-GT) is probably tens to a few hundred GPU-hours. This is an estimate; no paper figure was found.
- Main risks: licences (Difix is non-commercial, SD-Turbo is under the Stability Community License), holes behind the ego car and above it, moving objects, sky and sign hallucinations (as dashsplat shows), and the mismatch between datasets STORM was trained on and new camera rigs.

### Gaps
- Training compute (GPU-hours) for STORM, DrivingForward and Difix was not found.
- No measured end-to-end FPS was found for "feed-forward GS + Difix" on a single consumer GPU.
- Whether STORM's code and weights licence allows reuse was not checked.

## Q4. Route C — fine-tune an existing open video/world model, then distil to few steps for real time

### Takeaway
This is now the most realistic "Tesla-like" route. Self-Forcing turned Wan2.1-1.3B into a 4-step causal real-time generator (17 FPS on one H100, ~10 FPS reported on a 4090) for roughly 100 to 130 H100-hours of distillation. Driving-specific versions appeared in 2026: CausalDrive (Wan2.1-1.3B, 12.4 FPS on one A100, ≤4 steps) and DriveForge (Apache-2.0, 7B, 5-camera causal streaming at 10 FPS on 4×A800). NVIDIA Cosmos-Predict2.5 offers a 7-camera driving checkpoint but is a slow multi-step model. A student can fine-tune a 1.3B causal model on the school cluster. Reaching 36 fps at good resolution on one consumer GPU will need further distillation (1 to 2 steps, MeanFlow-style or a smaller student) and TensorRT.

### Cited Findings
- **Self-Forcing** (Adobe + UT Austin, NeurIPS 2025): built on Wan2.1-T2V-1.3B, 832×480, 4-step diffusion, chunks of 3 latent frames. Throughput on one H100: 17.0 FPS chunk-wise with 0.69 s first-frame latency; frame-wise 8.9 FPS with 0.45 s. "Each Self Forcing experiment with DMD converges in approximately 1.5 hours on 64 H100 GPUs" (≈96 H100-h). Initialization uses 16k ODE pairs from the base model; DMD training is data-free — [arXiv 2506.08009v2](https://arxiv.org/html/2506.08009v2)
- Self-Forcing README: 600 iterations in under 2 h on 64 H100s. With gradient accumulation it "should be possible" to reproduce in under 16 h on 8 H100s (≈128 H100-h; the authors have not tested this). Needs a GPU with at least 24 GB (RTX 4090, A100, H100 tested) and 64 GB RAM. Code Apache-2.0; weights licence not stated — [GitHub Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- Self-Forcing on an RTX 4090: ~0.8 s initial latency then ~10 FPS streaming, per a third-party guide (not peer-reviewed) — [Patreon guide](https://www.patreon.com/TheLocalLab/posts/wan-self-forcing-131563171). NVIDIA's FlashDreams docs list a variant using the faster TAEHV decoder — [FlashDreams](https://nvidia.github.io/flashdreams/main/models/self_forcing.html)
- **CausalDrive** (University of Macau, CASIA, Xiaomi EV; June 2026): initialized from Wan2.1-1.3B; pre-trained on 1,700 h of OpenDV front-view video using 8 NVIDIA H20 GPUs (GPU-hours not reported); fine-tuned on nuPlan + SocioDrive-Bench (20K clips, 20% from CARLA). Distilled student uses ≤4 steps and runs at **12.4 FPS on a single A100**. Conditioned on the first frame, the ego trajectory (Plücker coordinates via AdaLN) and a text prompt. Single front view. Code/weights availability not stated — [arXiv 2606.15341](https://arxiv.org/html/2606.15341)
- **DriveForge** (arXiv 2612.03708, Dec 2026): open multi-camera driving world model family based on Wan2.2-TI2V-5B (checkpoints ~7.0B parameters, BF16). Bidirectional models at 1280×704 with 50 steps; causal AR model at 832×480 with 4 steps, distilled via causalization + Causal Consistency Distillation + on-policy Self-Forcing DMD. "Real-time 10 FPS five-camera streaming on four NVIDIA A800 GPUs". Checkpoints for PhysicalAI-AV, nuScenes and Waymo rigs. **Model and code Apache-2.0** — [HF DriveForge](https://huggingface.co/Magnefic/DriveForge)
- **Matrix-Game 2.0** (Skywork): initialized from SkyReels-V2-I2V-1.3B; ~1,200 h of Unreal/GTA5 data, including 574 h of game-driver data; 40k ODE pairs and 6k causal fine-tuning steps, then 4k DMD Self-Forcing steps; **25 FPS on a single H100** with KV caching — [arXiv 2508.13009](https://arxiv.org/html/2508.13009v3), [project page](https://matrix-game-v2.github.io)
- **minWM** (May 2026): an open-source framework that turns camera-controllable multi-step bidirectional video models into few-step autoregressive generators (Causal Forcing / Causal Forcing++) — [arXiv 2605.30263](https://arxiv.org/html/2605.30263)
- **NVIDIA Cosmos-Predict2.5-2B**: NVIDIA Open Model License (the card also lists Apache-2.0 information), gated on HF. The auto/multiview checkpoint predicts 7-camera driving views from text, an image and/or video. 720p at 16 FPS output; no real-time benchmark — [HF Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B), [project page](https://research.nvidia.com/labs/cosmos-lab/cosmos-predict2.5)
- **Vista** (fine-tuned from Stable Video Diffusion, 2.5B params of which 1.6B UNet, 576×1024, 10 Hz, 50-step DDIM): open weights v1.0 from June 2024 — [arXiv 2405.17398](https://arxiv.org/html/2405.17398v4), [GitHub README](https://raw.githubusercontent.com/OpenDriveLab/Vista/main/README.md). **GEM** (EPFL, CVPR 2025; also SVD-based): about 1 s per forward pass on a GH200, 124 s for 25 frames with 50 steps. Code, models and data open — [arXiv 2412.11198](https://arxiv.org/html/2412.11198v1)
- **OpenViGA** (fine-tunes an open VQGAN + a 7B LLaMA-2-based world model + a video decoder on BDD100K at 256×256, 4 fps): 4× H100 94GB; wall-clock times 24 h (tokenizer), 65 h (world model), 65 h (decoder). Code and models on GitHub — [arXiv 2509.15479](https://arxiv.org/html/2509.15479v1)

### Inferences
- Concrete Route C recipe: start from Wan2.1-1.3B or the Self-Forcing / CausalDrive / DriveForge code. Replace text and trajectory conditioning with **current surround-camera frames or features** (e.g. a frozen DINOv2/StreamPETR/BEV encoder, injected by cross-attention or by channel concatenation of a coarse chase render from Route B). Add the Tesla trick: start each new chunk from the previous output plus noise. Train on CARLA paired data (exact chase GT) + real pseudo-GT, then distil to 1 to 4 steps with DMD / Self-Forcing.
- Budget estimate (my calculation from the figures above, not a paper figure):
  - Conditioning fine-tune of a 1.3B model at 480p: a few hundred H100-hours.
  - ODE pair generation + causal init + DMD: about 100 to 300 H100-hours (Self-Forcing ≈ 96 to 128 H100-h for DMD alone).
  - Total roughly 300 to 1,000 H100-hours, i.e. about $800 to $4,400 at the RunPod H100 SXM price range ($2.69 community to $4.39 secure per hour). It is cheaper if the school cluster provides the GPUs.
- Expected speed: ~10 to 17 FPS at 832×480 on a 4090/H100 out of the box (Self-Forcing numbers). 36 fps needs lower resolution, 1 to 2 steps, a lighter VAE decoder (TAEHV-style) and TensorRT FP8. Multi-camera 7B models such as DriveForge need 4 data-centre GPUs and are out of reach for real-time on one consumer card.
- Main risks: changing the conditioning from text to camera features may need much more data and steps than the trajectory/text conditioning used in the papers; flicker and drift; VAE decode cost; Wan/Cosmos licence terms for redistribution.

### Gaps
- Matrix-Game 2.0, CausalDrive and DriveForge total GPU-hours were not found.
- Whether CausalDrive code and weights are released was not confirmed.
- No paper was found that conditions a causal video model on live surround-camera features to output a third-person view, which is exactly Tesla's setting. This would be a novel contribution.
- Cosmos-Predict2.5 training or post-training cost for a new conditioning was not found.

## Q5. Route D — train a small (~100M to 1B) causal diffusion model from scratch

### Takeaway
Training from scratch is now affordable for small models thanks to compressed latents. WDDQ trained a 138M autoencoder + 696M world model on Minecraft in under 50 GH200-hours, and DIAMOND trained a 381M CS:GO model in 12 days on one RTX 4090. For real driving video, Valeo's 2026 scaling study shows that a 1.1B model trained from scratch on 5,500 h already beats Vista and GEM on nuScenes FVD. Free-running prediction from 1.1B breaks down after ~2.5 s, but Reality View-style re-rendering is re-anchored on cameras every frame, so it does not need long free-running horizons. Route D is feasible but riskier than Route C for a first prototype; it fits better as a second phase, for example a small student distilled from the Route C teacher.

### Cited Findings
- **WDDQ** (Xiong, Shen, Lourentzou; arXiv 3 Dec 2026): highly compressed autoencoder (four 640×360 frames → 12×20×32 latent, 384× compression) + causal diffusion decoder + masked predictor + diffusion world model. Video autoencoder 138M + world model 696M. Trained from scratch "in under 50 GPU hours on one NVIDIA GH200". 8.81 FPS inference on a GH200 including decoding, versus MineWorld 3.59 and Open Oasis 9.60. FVD 63.4 vs MineWorld 104.9 and Open Oasis 365.1 — [arXiv 2612.06312](https://arxiv.org/abs/2612.06312), [HF PLAN-Lab/WDDQ](https://huggingface.co/PLAN-Lab/WDDQ)
- **DIAMOND** (NeurIPS 2024): CS:GO model scaled to 381M parameters (including a 51M upsampler), trained 12 days on one RTX 4090 on 87 h of gameplay — [arXiv 2405.12399](https://arxiv.org/pdf/2405.12399). It runs at ~10 FPS on an RTX 3090 with heavy glitches, and the simulation collapses when leaving common paths — [The Decoder](https://the-decoder.com/ai-model-simulates-counter-strike-with-10-fps-on-a-single-rtx-3090/), [Tom's Hardware](https://www.tomshardware.com/video-games/pc-gaming/counter-strikes-dust-ii-runs-purely-within-a-neural-network-on-an-rtx-3090-performance-is-disappointing-at-only-10-fps)
- **Valeo "How Far Can 5,500 Hours of Driving Take You?"** (ECCV 2026 DriveX workshop): flow-matching video DiTs trained **from scratch** on driving, 1.6M to 9B parameters (Base 135M, XLarge 643M, 1B = 1.14B, 9B). Front camera only, 320×416, 25 frames at 9 Hz, frozen Wan 2.1 VAE. Trained on 4× H100 80GB (FSDP2 for the 9B) — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2). The VATIX README also names IDRIS (French national HPC), EuroHPC MareNostrum 5 and LUMI — [GitHub valeoai/VATIX](https://github.com/valeoai/VATIX)
  - nuScenes FVD (I3D): Vista 89.4, GEM 158.5, Valeo 1B 28.46, Valeo 9B 25.50 (Vista split) — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)
  - Scaling: training exposure matters much more than model size (data exponent ≈0.74 vs model exponent ≈0.21). **Cutting unique footage from 5,500 h to 55 h barely changed loss** (0.0939 → 0.0980 for the Base model at 12.5M samples); degradation appeared only near 2,000 epochs — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)
  - Qualitative: models under 20M keep the layout but lose objects; the 135M model understands the scene but struggles over long horizons; 1.1B breaks down after ~2.5 s; only 9B stays coherent for the full 5 s — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)
  - Training cost per step: 2.47 TFLOPs (Base), 23.09 TFLOPs (1B), 143.84 TFLOPs (9B); total GPU-hours not reported — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)
- **Oasis 500M** (Decart + Etched, Oct 2024): open weights (gated), trained on Minecraft video based on OpenAI's VPT data; demo at 360×360 and 20 fps — [GitHub open-oasis](https://github.com/etched-ai/open-oasis), [HF Etched/oasis-500m](https://huggingface.co/Etched/oasis-500m), [Tom's Hardware](https://www.tomshardware.com/video-games/ai-powered-minecraft-runs-without-a-game-engine-game-rendered-in-real-time-at-a-continuous-20-fps)
- **Open-Sora 2.0** (general text-to-video, Apache-2.0): about $200k for the main training run on 224 H200s. Analysts note this excludes experiments and failed runs — [arXiv 2503.09642](https://arxiv.org/html/2503.09642v1), [The Decoder](https://the-decoder.com/open-sora-2-0-achieves-competitive-ai-video-quality-at-one-tenth-the-training-cost-of-commercial-models/), [bdtechtalks](https://bdtechtalks.com/2025/03/24/open-sora-2/)
- **MeanFlow**: one-step generation trained from scratch, without distillation (ImageNet 256, FID 3.43 at 1-NFE) — [arXiv 2505.13447](https://arxiv.org/html/2505.13447v1)

### Inferences
- From-scratch budget tiers, using the figures above and December 2026 prices (my calculations):
  - **Toy / proof of concept** (100M to 700M, compressed latents, CARLA-only or one city): 50 to 300 GPU-hours (WDDQ < 50 GH200-h; DIAMOND 288 RTX 4090-h, about $256 at RunPod's $0.89/h).
  - **Serious real-world model** (~1B, a few thousand hours of driving): likely thousands of H100-hours. Valeo did it on a 4×H100 setup plus national HPC; exact hours unknown.
  - **Tesla-class** (larger teacher world model + distilled 1B student + huge proprietary data): out of reach.
- Valeo's data-repetition result suggests a student does not need thousands of hours. A few hundred hours repeated for many epochs gives most of the gain, which helps with storage and licences.
- A conditional re-rendering model (input = current cameras) should need far less capacity than Valeo's unconditional forecasting, because the content is given and only the viewpoint and style must be generated. This is a hypothesis to test, not a published result.
- Route D risks: tokenizer/VAE quality is the visual ceiling (Valeo reused the Wan 2.1 VAE); training instability; months of iteration; no pretrained prior for unusual objects.

### Gaps
- GPU-hours for Valeo's models, GEM, Oasis and Matrix-Game 2.0 are not reported in the sources found.
- No from-scratch model found that is trained specifically for camera → third-person-view re-rendering.

## Q6. Compute budgets of comparable models and 2026 GPU rental prices

### Takeaway
Reference points span four orders of magnitude: under 50 GPU-hours (WDDQ), ~100 to 130 H100-hours (Self-Forcing distillation), 288 RTX 4090-hours (DIAMOND), ~26,500 A100-hours (Vista, a fine-tune of SVD), and about $200k (Open-Sora 2.0). In December 2026 an H100 rents for about $2 to $4.4/h (RunPod, Vast.ai, Lambda) or €2.73 to €2.88/h (Scaleway, France), an A100 for about $0.9 to $2.2/h, and an RTX 4090/5090 for $0.89/$1.39/h.

### Cited Findings
**Training compute in papers**
| Model | What | Compute (source) |
|---|---|---|
| WDDQ (2026) | 138M AE + 696M world model, Minecraft, from scratch | < 50 GPU-h on one GH200 ([HF](https://huggingface.co/PLAN-Lab/WDDQ)) |
| Self-Forcing (2025) | Wan2.1-1.3B → 4-step causal | ~1.5 h on 64 H100 per DMD run (≈96 H100-h) ([arXiv](https://arxiv.org/html/2506.08009v2)); "<16 h on 8 H100" expected (≈128 H100-h) ([GitHub](https://github.com/guandeh17/Self-Forcing)) |
| DIAMOND CS:GO (2024) | 381M, 87 h data | 12 days on 1 RTX 4090 = 288 GPU-h ([arXiv](https://arxiv.org/pdf/2405.12399)) |
| Vista (2024) | 2.5B, SVD fine-tune, 576×1024 | Phase 1: 128 A100 × ~8 days; Phase 2: 8 A100 × ~10 days ([arXiv](https://arxiv.org/html/2405.17398v4)) → ≈24,576 + 1,920 = **≈26,500 A100-h** (my arithmetic) |
| GEM (2025) | SVD-based, >4,000 h data | H100s, batch 1024, 15k + 6k steps; GPU count/hours not given ([arXiv](https://arxiv.org/html/2412.11198v1)) |
| CausalDrive (2026) | Wan2.1-1.3B, OpenDV 1,700 h | 8 H20 for pre-training; hours not given ([arXiv](https://arxiv.org/html/2606.15341)) |
| Matrix-Game 2.0 (2025) | 1.3B, ~1,200 h game data | GPU count not given ([arXiv](https://arxiv.org/html/2508.13009v3)) |
| Valeo scaling (2026) | 1.6M to 9B from scratch, 5,500 h | 4× H100 80GB, TFLOPs per step given, hours not given ([arXiv](https://arxiv.org/html/2608.28404v2)) |
| OpenViGA (2025) | 7B LoRA world model + tokenizer + decoder | 4× H100; 24 + 65 + 65 h wall-clock ([arXiv](https://arxiv.org/html/2509.15479v1)) |
| Open-Sora 2.0 (2025) | general T2V | ~$200k, 224 H200 ([arXiv](https://arxiv.org/html/2503.09642v1), [The Decoder](https://the-decoder.com/open-sora-2-0-achieves-competitive-ai-video-quality-at-one-tenth-the-training-cost-of-commercial-models/)) |
| dashsplat (2026) | per-drive offline reconstruction + chase view | ~4.7 L40S-h and $5.27 per minute of driving ([GitHub](https://github.com/R44VC0RP/dashsplat)) |

**GPU prices (late 2026)**
- RunPod Secure Cloud, page "Updated December 15, 2026": RTX 4090 $0.89/h, RTX 5090 $1.39/h, L40S $1.09/h, A100 PCIe $2.09/h, A100 SXM $2.19/h, H100 PCIe $2.89/h, H100 SXM $4.39/h, H200 $5.29/h, B200 $8.99/h — [RunPod pricing](https://www.runpod.io/pricing)
- RunPod Community Cloud: H100 PCIe from $1.99/h, H100 SXM from $2.69/h, A100 PCIe from $1.19/h, A100 SXM from $1.39/h — [RunPod GPU pricing](https://www.runpod.io/gpu-cloud/pricing) (via search summary)
- Vast.ai (marketplace, interruptible hosts): H100 SXM from $1.53/h with a median around $2.00; A100 SXM4 80GB median $0.93 (from $0.40) — [hackceleration GPU pricing index](https://hackceleration.com/labs/pricing-index/gpu-cloud-pricing), [tech-insider](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- Lambda: H100 SXM about $3.99/h single, $4.59/GPU-h on 8× HGX; A100 80GB about $2.49/h — [tech-insider](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/), [dev.to comparison](https://dev.to/jovan_chan_9500711396d4e6/cloud-gpu-pricing-compared-runpod-vs-vastai-vs-lambda-labs-2026-35bn)
- Scaleway (France): H100 PCIe €2.73/h (since 1 July, previously €2.52), H100-2 €5.46/h, H100 SXM from €2.88/GPU/h, billed per minute — [Scaleway GPU instances](https://www.scaleway.com/en/gpu-instances/), [Scaleway tarifs](https://scaleway.com/fr/tarifs/gpu), [Scaleway signup](https://www.scaleway.com/en/gpu-instances-signup/)

### Inferences
- Rental cost of reference runs (my arithmetic with the prices above):
  - Vista-scale fine-tune (≈26,500 A100-h): ≈$24.6k at Vast median, ≈$36.8k at RunPod Community, ≈$58k at RunPod Secure. Not a student budget.
  - DIAMOND-scale (288 h of 4090): ≈$256 on RunPod.
  - Self-Forcing distillation (96 to 128 H100-h): ≈$260 to $560.
  - WDDQ-scale (< 50 h, GH200 priced like an H100): ≈$135 to $220.
- Practical rule: everything up to roughly 1,000 GPU-hours (a few thousand euros if rented) is realistic for a student, especially on a school cluster. Vista/GEM-scale runs (tens of thousands of GPU-hours) are not, unless the student gets a national allocation such as GENCI/IDRIS Jean Zay, which Valeo also used.

### Gaps
- No official Vast.ai or Lambda pricing page dated December 2026 was fetched; those numbers come from third-party trackers dated August to November 2026.
- The school cluster's GPU types and quotas are unknown and change the cost picture entirely.

## Q7. Can inference run in real time on a single consumer GPU (RTX 4090/5090), an Apple Silicon Mac, or an embedded board (Jetson Thor/Orin)?

### Takeaway
On an **RTX 4090/5090**: yes for Route A (30+ FPS), yes for rendering Gaussians, yes for a one-step image fixer at ~512 px (~90 fps), and roughly 10 FPS for a 1.3B 4-step causal video model at 480p (Self-Forcing). Hitting Tesla's 36 fps with a video diffusion model needs 1 to 2 steps, smaller resolution or a smaller model, and TensorRT. On a **Mac**: splat rendering is real-time (60 fps at 3200×2000 on an M5 Max in Chrome); video diffusion has no published real-time benchmark and is probably too slow except for tiny one-step models. On **Jetson Thor** (2070 FP4 sparse TFLOPS, $3,499 dev kit), raw compute exceeds what Tesla reportedly uses, but no video-diffusion FPS benchmark exists. **Jetson Orin** is likely too weak for real-time diffusion.

### Cited Findings
- Self-Forcing: 17 FPS and 0.69 s latency on one H100 (chunk-wise, 832×480, 4 steps) — [arXiv 2506.08009v2](https://arxiv.org/html/2506.08009v2). The README claims real-time streaming on a single RTX 4090 (needs ≥24 GB) — [GitHub](https://github.com/guandeh17/Self-Forcing). About 10 FPS on a 4090 after ~0.8 s, per a third-party guide — [Patreon](https://www.patreon.com/TheLocalLab/posts/wan-self-forcing-131563171)
- Matrix-Game 2.0: 25 FPS on a single H100 (1.3B, KV cache) — [arXiv 2508.13009](https://arxiv.org/html/2508.13009v3). CausalDrive: 12.4 FPS on a single A100 — [arXiv 2606.15341](https://arxiv.org/html/2606.15341). DriveForge 5-camera streaming: 10 FPS on four A800s — [HF](https://huggingface.co/Magnefic/DriveForge)
- StreamDiffusion SD-Turbo 1-step img2img: 93.9 fps on an RTX 4090 — [arXiv 2312.12491](https://arxiv.org/html/2312.12491v2), [PC Watch](https://pc.watch.impress.co.jp/docs/news/1557249.html)
- DIAMOND CS:GO (381M): ~10 FPS on an RTX 3090 — [The Decoder](https://the-decoder.com/ai-model-simulates-counter-strike-with-10-fps-on-a-single-rtx-3090/). WDDQ: 8.81 FPS on a GH200 including decoding — [HF](https://huggingface.co/PLAN-Lab/WDDQ)
- StreamPETR: 31.7 FPS on an RTX 3090 — [arXiv 2303.11926](https://arxiv.org/pdf/2303.11926.pdf)
- **Mac**: dashsplat's viewer reaches 60 fps at 3200×2000 on an M5 Max; its Difix image model peaks at ~14 GB on an M5 Ultra with PyTorch MPS (offline) — [GitHub dashsplat](https://github.com/R44VC0RP/dashsplat). mlx-video supports Wan2.1/2.2 1.3B and 14B and a 4-step Wan2.2-Lightning; the 1.3B model is 2.7 GB in bf16. The README notes that 4-bit quantization may not speed up small models. No FPS figure is published — [mlx-video](https://github.com/Blaizzy/mlx-video), [mlx-video Wan README](https://git.ddq.nl/n0p/mlx-video/raw/branch/main/mlx_video/models/wan_2/README.md)
- **Jetson AGX Thor**: T5000 module at 2070 TFLOPS sparse FP4 (about half that in sparse FP8), 128 GB memory, 40 to 130 W; dev kit $3,499; T4000 at 1200 TFLOPS FP4 — [NVIDIA Jetson Thor](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/), [NVIDIA dev blog](https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/), [Monoist](https://monoist.itmedia.co.jp/mn/articles/2508/26/news058.html). NVIDIA's published Thor benchmarks are for VLMs (Qwen2.5-VL-7B up to 3.5× faster than Orin), not video diffusion — [NVIDIA blog](https://blogs.nvidia.com/blog/jetson-thor-physical-ai-edge)
- **Jetson AGX Orin**: Jetson AI Lab reportedly quotes 2.2 s for one Stable Diffusion v1.5 image — [NVIDIA forum](https://forums.developer.nvidia.com/t/how-to-run-stable-diffusion-v1-5-on-jetson-agx-orin/328860). Depth Anything 3 runs at ~23 ms per frame on an Orin NX with TensorRT — [Open Robotics discourse](https://discourse.openrobotics.org/t/release-gerdsenais-depth-anything-3-ros2-wrapper-with-real-time-tensorrt-for-jetson/52364)
- Tesla reportedly runs Reality View on "half a TRIP out of three" (~20 TOPS per one outlet) — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video), [besthub.dev](https://www.besthub.dev/articles/tesla-fsd-v15-reality-view-end-to-end-ai-generates-photorealistic-3a-game-world-in-real-time-on-20-tops-5de6d1d36f69)

### Inferences
- RTX 4090/5090 targets that look reachable: Route A at 30+ fps; Route B with a cached Gaussian scene plus a one-step fixer at about 20 to 60 fps at 512 to 640 px; Route C 1.3B at about 10 to 17 fps at 480p with 4 steps, and maybe 25 to 36 fps with 1 to 2 steps, a tiny VAE decoder and TensorRT FP8. Those last numbers are extrapolations.
- Mac: good for viewing and offline processing (dashsplat was built on one). For real-time generation, plan to run the model on a CUDA GPU and stream frames to the Mac; or keep the Mac to Route A/B rendering only.
- Jetson Thor: compute-wise, a distilled 300M to 1B one-step model at modest resolution looks plausible, because Tesla claims to fit in ~20 TOPS INT8. But TensorRT support for the chosen architecture, memory bandwidth and FP4 accuracy are unknowns that need hands-on testing. Orin: Route A only.

### Gaps
- No measured video-diffusion FPS was found for an RTX 5090, any Apple M-series chip, or Jetson Thor.
- No independent benchmark of Self-Forcing on a 4090.

## Q8. What would a credible 4 to 8 week first prototype look like?

### Takeaway
Build the hybrid in stages, each one a demo: (1) Route A baseline in a week; (2) Route B, offline chase view from reconstruction + one-step fixer on nuScenes/CARLA, which also produces training pairs; (3) a small conditional "next chase frame" diffusion model trained on CARLA pairs with Tesla's previous-frame-plus-noise trick, distilled to 1 to 4 steps, aiming for 10+ fps on one GPU. Leave from-scratch world models and multi-camera 7B models for later.

### Cited Findings
- Building blocks with open code: dashsplat pipeline (Apache-2.0 code; several models non-commercial) — [GitHub](https://github.com/R44VC0RP/dashsplat); STORM (NVlabs) — [arXiv 2501.00602](https://arxiv.org/html/2501.00602v1); Difix3D+ — [project](https://research.nvidia.com/labs/toronto-ai/difix3d); Self-Forcing (Apache-2.0 code, works on 1 GPU with ≥24 GB) — [GitHub](https://github.com/guandeh17/Self-Forcing); DriveForge (Apache-2.0) — [HF](https://huggingface.co/Magnefic/DriveForge); WDDQ (from-scratch recipe in < 50 GPU-h) — [HF](https://huggingface.co/PLAN-Lab/WDDQ); StreamDiffusion — [arXiv](https://arxiv.org/html/2312.12491v2)
- dashsplat was built in about a day by AI coding agents directed by one person, on one Mac Studio, and it already produces a credible chase view offline — [Radiance Fields](https://radiancefields.com/dashsplat-rebuilds-a-tesla-drive-in-gaussian-splats), [GitHub](https://github.com/R44VC0RP/dashsplat)
- OpenDV's authors recommend starting experiments on about 1/20 of the dataset — [DriveAGI](https://github.com/OpenDriveLab/DriveAGI). Valeo found 55 h of unique footage almost as good as 5,500 h at fixed training length — [arXiv 2608.28404v2](https://arxiv.org/html/2608.28404v2)

### Inferences
Proposed plan (my synthesis):
- **Week 1 — Route A baseline + data.** Install CARLA on the cluster. Script a nuScenes-like 6-camera rig plus a chase camera (above/behind, Tesla-like) recorded in sync; generate ~10 to 30 h across towns, weather and traffic (cheap, exact pairs). In parallel, run StreamPETR + Depth Anything V2 on nuScenes and display the result in Three.js with car models. Deliverable: a working "FSD visualization" demo.
- **Weeks 2 to 3 — Route B.** Run STORM (or DrivingForward) on nuScenes/Waymo sequences; render the chase view; apply Difix/SD-Turbo one-step cleanup; measure FPS on one cluster GPU. Optionally reuse dashsplat's ideas on PhysicalAI-AV clips. Deliverable: an offline photoreal-ish chase video from real data + a dataset of pseudo-GT chase frames.
- **Weeks 3 to 6 — Route C-lite model.** Train a conditional image/short-video diffusion model (start from SD-Turbo/Difix-like 1-step img2img, or Wan2.1-1.3B via Self-Forcing code if the cluster has ≥4 to 8 H100/A100). Inputs: coarse chase render from Route B (or BEV features), surround camera features, and the previous output frame with noise. Output: the next chase frame. Train mostly on CARLA pairs, then fine-tune on real pseudo-GT. Budget about 200 to 1,000 GPU-hours.
- **Weeks 6 to 8 — Real-time + evaluation.** Distil to 1 to 2 steps (DMD/Self-Forcing, or try MeanFlow), use TensorRT FP16/FP8 and a tiny VAE decoder. Target ≥10 fps at 512 px on one 4090/A100 (stretch: 25 to 36 fps). Measure flicker, FVD/FID against held-out CARLA ground truth, latency, and failure cases (sky, signs, occluded areas). Demo replaying recorded nuScenes/PhysicalAI-AV drives side by side with the input cameras.
- **Success criteria for the prototype:** a recorded drive replayed as a stable chase view at ≥10 fps on one GPU, visibly better than the Route A baseline, with honest failure examples. Real-time on a Mac or Jetson is a phase-2 goal.
- **Main risks:** CARLA-to-real gap; pseudo-GT quality (dashsplat shows sky and sign hallucinations); dataset licences (non-commercial; PhysicalAI-AV expiry and no-redistribution); cluster storage for big datasets; reconstruction latency in Route B.

### Gaps
- No public project was found that already does live (not offline) third-person re-rendering from open driving data on one GPU; the closest are dashsplat (offline) and CausalDrive/DriveForge (forecasting, not re-rendering).
- Training cost for a Difix-like driving fixer and for camera-feature conditioning of Wan-1.3B is not published; the week-3 to 6 budget above is an estimate.
- Whether the school's cluster allows CARLA (Unreal, needs a GPU with rendering and often a display or offscreen mode) and storing gated datasets on shared storage needs checking locally.
