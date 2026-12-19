# Open real-time interactive world models and real-time streaming video diffusion (state at 19 Dec 2026)

Scope: general-purpose (non-driving) open models and open techniques for autoregressive, few-step, real-time frame-by-frame video generation, as building blocks for a Tesla-FSD-v15-"Reality View"-like renderer (~1B diffusion model; previous frame + conditioning features + noise → next frame). Driving-specific world models and World Labs are covered by other researchers and are excluded here.

Note on evidence quality: almost every speed/quality number below is the authors' own claim (paper, README, model card). The only independent cross-model comparison found is WBench-Long (Dec 2026). FPS figures are often "diffusion only" (no VAE decode) or measured on multi-GPU servers — this is flagged per entry.

---

## 1. Inventory: which open models do real-time frame-by-frame generation, with maker, date, openness, licence, size, resolution, FPS/GPU, latency, stability and conditioning

### Takeaway
By Dec 2026 there are many truly open (weights + inference code) real-time world models; the strongest open options for a ~1B, single-consumer-GPU, frame-by-frame renderer are Overworld's Waypoint-1.5 (1.2B, Apache-2.0, 720p at 56–72 FPS on an RTX 5090) and the Self-Forcing family of 1.3B Wan-2.1 distillations (Self-Forcing, LongLive, Causal Forcing++, FastFrames-S), while the highest-quality 720p open models (Matrix-Game 3.0, HY-World 1.5/WorldPlay, LingBot-World 2.0 14B) reach real time only on 8-GPU servers. The most architecturally relevant open model for "Reality View" is Skywork's Matrix-Game 4.0 (Oct 2026), which renders a game engine's rough low-poly view into detailed frames with a causal 1–2-step video model on a single RTX 5090.

### Cited Findings

#### A. Interactive world models (action / camera conditioned), open weights

**Overworld — Waypoint-1 (20 Jan 2026)**
- Architecture: "frame-causal rectified flow transformer", latent model, frame-by-frame autoregressive with a causal mask (each frame attends to itself and earlier frames) — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- Training: pretraining with diffusion forcing; post-training with self forcing via DMD, enabling one-pass CFG and few-step denoising; ~10,000 hours of video-game footage paired with control inputs and text captions — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- Waypoint-1-Small = 2.3B parameters (Medium "coming soon") — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1); a secondary aggregator instead reported ~230M parameters for "Waypoint-1-Small", and another report described 2.3B and 6.1B models — conflicting, trust the HF blog — [ypyl.github.io news](https://ypyl.github.io/news/2026/01/24/overworld-releases-opensource-realtime-game-world-generator.html)
- Speed on RTX 5090 (WorldEngine library): ~30,000 token-passes/s per denoising pass, 256 tokens per frame → 30 FPS at 4 denoising steps, 60 FPS at 2 steps — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- Conditioning: text prompts, keyboard, mouse movement, optional context/forced frame images — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- Waypoint-1 was 360p with a 2-second context window — [HF model card Waypoint-1.5-1B](https://huggingface.co/Overworld/Waypoint-1.5-1B)

**Overworld — Waypoint-1.5 (9 Apr 2026)**
- Release date 9 Apr 2026 (secondary sources) — [ai-tldr summary](https://ai-tldr.dev/releases/waypoint-1-5-overworld/index.md); [GamesBeat](https://gamesbeat.com/?p=320718)
- Autoregressive diffusion transformer; 1.2B parameters per model card (safetensors metadata says 2B — inconsistent); 512-frame context (~10 s); 720p; licence Apache 2.0 — [HF model card Waypoint-1.5-1B](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Autoencoder: Tiny Hunyuan Autoencoder "taehv1_5" (4× temporal, 8× spatial compression, 32 latent channels) — [HF model card](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Speed: RTX 5090 4-step unquantized 56 FPS; RTX 5090 4-step w8a8 72 FPS; RTX 3090 4-step w8a8 30 FPS; recommended RTX 5090, supported RTX 30-series and later; no latency figures published — [HF model card](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- A separate 360p model targets gaming laptops and Apple Silicon Macs ("soon") — [HF Waypoint-1.5-1B-360P](https://huggingface.co/Overworld/Waypoint-1.5-1B-360P); [HF model card](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Conditioning: starting image or video, keyboard/mouse; diffusers example also passes a text prompt. Trained on ~100× more data than Waypoint-1 (sources not disclosed). Stated limitations: long rollouts may drift/collapse, geometry unstable, object permanence not guaranteed — [HF model card](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Tooling: Biome desktop client and world_engine inference library on GitHub — [GitHub overworldai/biome](https://github.com/overworldai/biome)

**Skywork — Matrix-Game 2.0 (Aug 2025)**
- 25 FPS, few-step autoregressive diffusion on a causal architecture, frame-level mouse/keyboard via an action module, minute-level videos, ~1,200 h of Unreal Engine + GTA5 data; weights and code open-sourced — [arXiv 2508.13009](https://arxiv.org/abs/2508.13009)
- Lacks a memory mechanism: long-term PSNR 9.57 vs 18.94 for WorldPlay — [WorldPlay paper](https://arxiv.org/html/2512.14614v1)
- In WBench-Long (Dec 2026) Matrix-Game 2.0 has the best rotation accuracy among action-conditioned models (RRE 6.03°) — [WBench-Long HTML](https://arxiv.org/html/2612.05396)

**Skywork — Matrix-Game 3.0 (27 Mar 2026; paper v2 13 Apr 2026)**
- 5B model built on Wan2.2-TI2V-5B plus a scaled MoE (abstract "2×14B", Sec. 3.5 "MoE-28B"); 720p up to 40 FPS with the 5B model — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- The 40 FPS needs an asynchronous 8+1 GPU setup (8 GPUs DiT, 1 GPU VAE decode); 7+1 slightly slower; H-series with FlashAttention 3 faster than A-series — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- Techniques: multi-segment autoregressive DMD distillation (600-step cold start + 2,400 multi-segment steps), INT8 only on DiT attention projections, MG-LightVAE decoder pruning (50%/75% width → 2.6×/5.2× decoder speedup; PSNR 31.84/31.14 vs 33.79 for Wan2.2 VAE), camera-aware memory retrieval (pose + FoV overlap), relative Plücker encoding, sink latent — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- Conditioning: keyboard (cross-attention), mouse (self-attention), camera pose (for memory retrieval), first-frame image; stable over "minute-long sequences"; no quantitative comparison vs Matrix-Game 2.0 — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- Training data: UE5 synthetic (>1,000 scenes), AAA game recordings (GTA V, RDR2, Cyberpunk 2077…), real video (DL3DV-10K, RealEstate10K, OmniWorld-CityWalk, SpatialVid-HD), ~4.8M clips — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- Licence conflict: HF card says Apache-2.0, GitHub says MIT — [HF Skywork/Matrix-Game-3.0](https://huggingface.co/Skywork/Matrix-Game-3.0); [GitHub SkyworkAI/Matrix-Game](https://github.com/SkyworkAI/Matrix-Game)
- A "Matrix-Game 3.5" (pose-conditioned) appears among the 17 open-weight models in WBench-Long — [WBench-Long HTML](https://arxiv.org/html/2612.05396)

**Skywork — Matrix-Game 4.0 (15 Oct 2026)** — engine + neural renderer
- A game engine runs gameplay/physics/input and outputs a rough low-poly view; a causal few-step video model renders it into detailed visuals in streaming fashion ("the model decides what it looks like"); adapted from Wan2.2 5B Fun Control; trained on paired UE5 low-poly/detailed frames — [Pandaily](https://pandaily.com/skywork-matrix-game-4-open-source-game-engine-real-time-neural-rendering-rtx-5090)
- Company figures on RTX 5090: ~83 FPS at 1 denoising step, ~57 FPS at 2 steps, 480p, peak VRAM ~18.5 GiB, key-press-to-response < 0.15 s; but the GitHub measured table shows ~38–39 FPS model processing in online sessions for shooter scenes — [Pandaily](https://pandaily.com/skywork-matrix-game-4-open-source-game-engine-real-time-neural-rendering-rtx-5090)
- Conditioning: low-poly rendered view, dynamic text captions of visible objects, spatial-memory reference images, cached recent history — [Pandaily](https://pandaily.com/skywork-matrix-game-4-open-source-game-engine-real-time-neural-rendering-rtx-5090)
- Open: inference code, browser demo, three playable games incl. a driving game "City Racing"; weights + assets on HF under Apache-2.0; training code and data not included; HF card states no guaranteed frame rate or consumer-GPU memory fit — [HF Matrix-Game-4.0 card](https://huggingface.co/OxBee/Matrix-Game-4.0); [Foro3D](https://foro3d.com/en/2026/octubre/matrix-game-40-mundos-interactivos-con-ia-y-motor-de-juego.html)

**Tencent Hunyuan — HY-World 1.5 "WorldPlay" (17 Dec 2025; WorldPlay-5B 6 Jan 2026)**
- 720p at 24 FPS streaming, real-time interactive with long-term geometric consistency; hardware for that figure: 8×H800 — [WorldPlay arXiv 2512.14614](https://arxiv.org/html/2512.14614v1)
- 4-step distilled model (teacher 100 NFE) via "Context Forcing"; "Reconstituted Context Memory" (temporal + spatial memory with temporal reframing); dual action input: discrete keys + continuous camera poses via PRoPE — [WorldPlay arXiv](https://arxiv.org/html/2512.14614v1)
- Long-term PSNR/SSIM/LPIPS 18.94/0.585/0.371 vs GameCraft 10.09/0.287/0.614 and Matrix-Game-2.0 9.57/0.205/0.631 — [WorldPlay arXiv](https://arxiv.org/html/2512.14614v1)
- Lighter WorldPlay-5B (Wan-based) released 6 Jan 2026 for small-VRAM GPUs at reduced quality; licence conflict: Tencent HY-WorldPlay Community License (research/non-commercial, commercial conditions) per CGWORLD vs MIT per a SourceForge mirror — [AlphaSignal](https://alphasignal.ai/news/tencent-s-hy-world-1-5-open-sources-real-time-ai-world-generation-at-24-fps); [CGWORLD](https://cgworld.jp/flashnews/01-202601-HYWorld15.html); [SourceForge mirror](https://sourceforge.net/mirror/hy-world-1-5)
- A "WorldPlay2" is among WBench-Long's open models and leads revisit consistency among action-conditioned models (Excess 8.11, Revisit 7.73) — [WBench-Long HTML](https://arxiv.org/html/2612.05396)

**Tencent Hunyuan — Hunyuan-GameCraft (Jun 2025) / GameCraft-2 (28 Nov 2025)**
- GameCraft-2: instruction-following game world model accepting natural-language instructions, keyboard or mouse, on a 14B image-to-video MoE foundation; ~16 FPS claimed (hardware not found); open-weight status not confirmed — [arXiv 2511.23429](https://arxiv.org/html/2511.23429v1); [project page](https://hunyuan-gamecraft-2.github.io)
- Original GameCraft is not real-time (WorldPlay table marks it "No") — [WorldPlay arXiv](https://arxiv.org/html/2512.14614v1)

**Ant Group / Robbyant — LingBot-World (29 Jan 2026) and LingBot-World 2.0 "Infinity" (9 Jul 2026)**
- v1: built on Wan2.2; Base (Cam) camera-pose, Base (Act) actions, Fast variant (2 Apr 2026); 480p and 720p; 16 FPS with latency under 1 s; minute-level horizon; Apache 2.0; examples use 8-GPU torchrun; repo no longer maintained — [GitHub robbyant/lingbot-world](https://github.com/robbyant/lingbot-world); tech report "Advancing Open-source World Models" — [arXiv 2601.20540](https://arxiv.org/html/2601.20540)
- v2: 14B main model + 1.3B causal-fast variant; consistency distillation to cut steps, then DMD over long self-rollouts to reduce drift; real-time distilled model "sufficient to drive 720p video streams at 60 fps"; claims over one hour without visible decay but notes identity/style drift on very long rollouts; conditioning: initial image, Plücker camera poses, chunk-wise + global text, WASD/IJKL keys, VLM "Director" events — [HF paper 2607.07534](https://huggingface.co/papers/2607.07534.md)
- v2 licence CC BY-NC-SA 4.0 (non-commercial); 14B example uses 8 GPUs, 1.3B example uses 4 GPUs; deployment code will not be released (points to SGLang / flashdreams); training code not mentioned — [GitHub Robbyant/lingbot-world-v2](https://github.com/Robbyant/lingbot-world-v2)
- An informal X/Digg claim of 720p 60 FPS on an RTX 3060 for the 1.3B weights is unverified — [Digg](https://digg.com/tech/pjre8jmq)
- FastFrames reduced LingBot 1.3B per-response latency from 842 ms to 52 ms (8×B200) and LingBot 14B from 1373 ms to 233 ms — [Neurohive on FastFrames](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)

**Seedleap — Zing-0.5 (Sep 2026)**
- 5B autoregressive world model; text or image start; mid-rollout prompt changes; WASD/IJKL keys; causal KV cache + 4-step DMD; 832×480 at 24 FPS on a single GPU, ~USD 0.009 per stream-minute; WBench Navigation 81.0 overall / 88.5 consistency (author-reported); code + checkpoints Apache 2.0; long rollouts may drift — [aiweekly](https://aiweekly.co/alerts/zing-05-ships-5b-playable-world-model-at-24-fps-with-joint-keyboard-and-text); [HF seedleap/zing-0.5](https://huggingface.co/seedleap/zing-0.5); [arXiv 2609.17909](https://arxiv.org/pdf/2609.17909)

**Shanghai AI Lab / Fudan — Yume (Jul 2025) and Yume1.5 (26 Dec 2025, CVPR 2026)**
- Text-to-world, image-to-world, text event editing; WASD movement + arrow-key camera; 12 FPS average at 540p on a single A100; bidirectional attention distillation + context compression (TSCM) — [arXiv 2512.22096](https://arxiv.org/html/2512.22096v1); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/36968)

**NVIDIA — SANA-WM (May 2026)**
- 2.6B hybrid linear-attention DiT trained natively for one-minute 720p generation with metric-scale 6-DoF camera control (per-frame camera-to-world poses + intrinsics); second-stage refiner based on LTX-2 (~17B, LoRA); claims comparable visual quality at 36× higher throughput than prior open baselines — [arXiv 2605.15178](https://arxiv.org/html/2605.15178v1); [NVIDIA project page](https://research.nvidia.com/labs/eai/publication/sana-wm/)
- Weights on HF under Apache-2.0 (model card names a "bidirectional" checkpoint, sana_wm_1600m_720p) — [HF SANA-WM_bidirectional](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional)
- Secondary report: 60-s clip generated in ~34 s on a single RTX 5090 — [MarkTechPost](https://www.marktechpost.com/2026/05/16/nvidia-introduces-sana-wm-a-2-6b-parameter-open-source-world-model-that-generates-minute-scale-720p-video-on-a-single-gpu/)

**InSpatio — InSpatio-WorldFM (12 Mar 2026, rev. May 2026)**
- "Open-source real-time frame model": generates each frame independently (lower latency than window-based video models); built from a pretrained image diffusion model → controllability → few-step distillation; explicit 3D anchors + implicit spatial memory; runs on "consumer-grade GPUs"; no FPS/params in abstract; code at github.com/inspatio/worldfm — [arXiv 2603.11911](https://arxiv.org/abs/2603.11911)

**Decart + Etched — Oasis 500M (31 Oct 2024)** — older, low quality
- Open 500M weights + inference code (gated HF repo); the 20 FPS / 360×360 figure is for the hosted larger checkpoint, not the 500M model — [HF Etched/oasis-500m](https://huggingface.co/Etched/oasis-500m); [GitHub open-oasis](https://github.com/etched-ai/open-oasis); [DeepLearning.AI The Batch](https://www.deeplearning.ai/the-batch/ai-creates-an-interactive-minecraft-like-world-in-real-time)
- A third-party card measured Open Oasis at 9.60 FPS (hardware not stated) — [HF PLAN-Lab/WDDQ](https://huggingface.co/PLAN-Lab/WDDQ)

**Independent benchmark — WBench-Long (3 Dec 2026)**
- Evaluated 17 open-weight models. Action-conditioned: WorldPlay2, Zing-0.5, HelixWorld, ABot-World-0, Matrix-Game 2.0, Waypoint-1.5. Pose-conditioned: WorldCrafter, AlayaWorld, Alaya-EVOKE, Lyra 2.0, Matrix-Game 3.5, Echo-WM, LingBot-World 2.0 (14B), LingBot-World 2.0 (1.3B), SANA-WM, DreamX-World, SolarWM — [WBench-Long HTML](https://arxiv.org/html/2612.05396)
- Nearly half the models hit native generation limits within minutes; of 9 models that run continuously for an hour, 6 show significant rise in rotation error; 3 of 9 lose turn direction; best revisit success (WorldCrafter) 82.52% within 2 min but 19.39% beyond 10 min — [WBench-Long abstract](https://arxiv.org/abs/2612.05396)
- Best short-term quality Alaya-EVOKE (77.05), Echo-WM second (72.39); lowest drift Echo-WM (29.96), then Alaya-EVOKE (35.80), WorldCrafter (42.63); Alaya-EVOKE and Echo-WM degrade least at 1 hour (quality > 67, collapse < 10%) — [WBench-Long HTML](https://arxiv.org/html/2612.05396) (note: the fetch tool flagged garbled decimals in the extracted table; values are the ones stated in the paper text)

#### B. Streaming (text/video-to-video) diffusion backbones and recipes, open

**CausVid (Yin, Zhang, Freeman, Durand, Shechtman, Huang et al.; 10 Dec 2024; CVPR 2025)** — first bidirectional→causal DMD distillation (50-step teacher → 4-step causal student), 9.4 FPS on a single GPU with KV caching, VBench-Long 84.27 — [arXiv 2412.07772](https://arxiv.org/abs/2412.07772)

**Self-Forcing (Adobe Research + UT Austin, Jun 2025; NeurIPS 2025 Spotlight)**
- Trains on the model's own autoregressive rollouts with KV cache (fixes exposure bias), holistic video-level loss, few-step diffusion with stochastic gradient truncation, rolling KV cache — [arXiv 2506.08009](https://arxiv.org/abs/2506.08009)
- 480p, ~0.8 s to first frames, ~16 FPS on one H100, ~10 FPS on one RTX 4090 "with some optimizations"; 150–400× lower latency than Wan2.1/SkyReels-V2/MAGI-1 — [Self-Forcing project page](https://self-forcing.github.io/)
- Base Wan2.1-T2V-1.3B; text-only conditioning; Apache-2.0; needs ≥24 GB GPU; training 64 H100 for <2 h (600 iterations); TAEHV and FP8 linear layers optional for more speed at some quality cost — [GitHub guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing)

**Self-Forcing++ (UCLA + ByteDance Seed + UCF, Oct 2025; ICLR 2026)** — teacher guidance on segments of self-generated long videos; up to 4 min 15 s (99.9% of base model's positional-embedding span); same inference code as Self-Forcing — [arXiv 2510.02283](https://arxiv.org/abs/2510.02283v1); [project page](https://self-forcing-plus-plus.github.io)

**Causal Forcing (ICML 2026) and Causal Forcing++ (May 2026)** — AR student initialized from an AR teacher (not bidirectional); +19.3% Dynamic Degree, +8.7% VisionReward vs Self Forcing; Causal Forcing++ uses causal consistency distillation to reach a frame-wise 2-step setup with lower first-frame latency, code released — [arXiv 2602.02214](https://arxiv.org/abs/2602.02214); [arXiv 2605.15141](https://arxiv.org/abs/2605.15141)

**LongLive (NVIDIA, 29 Sep 2025; ICLR 2026) and LongLive 2.0 (13 May 2026)**
- LongLive-1.3B (Wan2.1 backbone, Self-Forcing codebase): 20.7 FPS on one H100 (diffusion only, excludes VAE decode); attention sink, KV-recache, streaming long tuning; interactive sequential text prompts; Apache 2.0 — [GitHub NVlabs/LongLive](https://github.com/NVlabs/LongLive)
- 2026 updates: KV-cache relative RoPE for "infinite" length (Jan), TriAttention KV compression −50% (Apr), LongLive 2.0 5B with NVFP4 + parallelism at 45.7 FPS (2-step NVFP4, one GB200), I2V distillation for Wan2.2-TI2V-5B (May), FP8 W8A8 inference (Jul) — [GitHub NVlabs/LongLive](https://github.com/NVlabs/LongLive)

**StreamDiffusionV2 (Feng, Xu, Song Han, Lvmin Zhang, Agrawala, Keutzer et al.; code 6 Oct 2025; MLSys 2026 Best Research Paper)**
- Live video-to-video streaming on Wan2.1 1.3B and 14B (CausVid-based causal DiT); 64.52 FPS (1.3B) and 58.28 FPS (14B) on four H100s; time-to-first-frame < 0.5 s without TensorRT/quantization; 1–4 steps — [arXiv 2511.07399](https://arxiv.org/abs/2511.07399)
- SLO-aware batching, block scheduler, sink-token-guided rolling KV cache, motion-aware noise controller, pipeline parallelism across denoising steps/layers; example 2 steps at 480×832; 2026: ring-buffer KV cache, PyPI, TAEHV option, Blackwell support; Apache-2.0 — [GitHub StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2)

**Krea Realtime 14B (Krea, Oct 2025)** — Self-Forcing distillation of Wan2.1-T2V-14B; ~11 FPS on one B200 at 4 steps; ~1 s time to first frame; KV-cache recomputation + attention bias against error accumulation; streaming video-to-video (webcam, canvas) with strength ~0.3, mid-stream prompt changes, LoRA; Apache-2.0 — [HF krea/krea-realtime-video](https://huggingface.co/krea/krea-realtime-video)

**FastFrames (Apple + Cornell, Nov 2026, arXiv 2611.23226)**
- FastFrames-S 1.3B (built on Causal Forcing++ / Wan2.1 1.3B): 36 ms per response on one B200 at ~480p (vs 272 ms for Causal Forcing++), 27.8 responses/s; FastFrames-L 14B: 45 ms on 8×B200 (158 ms single GPU); 720p: S 127 ms (1×B200); H100 25–50% slower — [Neurohive](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)
- Key tricks: ConvNeXt-style pixel decoder replacing the Wan VAE (0.9 ms vs 147 ms), small network replacing the extra DiT pass for KV-cache update (2 ms vs 41.6 ms), CUDA graphs, fused QKV, context parallelism; VBench total 84.23 (S) vs 84.11 (Causal Forcing++) — [Neurohive](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)
- Code under Apple Sample Code License; weights on HF for non-commercial research only — [Neurohive](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)

#### C. Structure-conditioned real-time neural renderers (G-buffer / engine-view → frames)
- **FrameDiffuser** (Beisswenger, Dihlmann, Lensch; 18 Dec 2025): autoregressive, conditions on G-buffer (geometry, materials, surface properties) and its own previous output; ControlNet + ControlLoRA; stable over hundreds to thousands of frames; specialised per environment; no FPS on abstract — [arXiv 2512.16670](https://arxiv.org/abs/2512.16670v1)
- **AlayaRenderer-Flash** (21 Jul 2026): few-step autoregressive streaming distillation of AlayaRenderer with distilled codecs; G-buffer + text prompt input from engines; 31.54 FPS (vs 0.56 FPS teacher), physics-engine integration at 30 FPS; GPU/resolution/weights not stated on abstract — [arXiv 2607.18703](https://arxiv.org/abs/2607.18703)
- That paper found the pretrained TAEHV-for-Wan2.1 weights did not reconstruct its game-domain content well enough and distilled the decoder further from the Wan VAE decoder — [search summary of arXiv 2607.18703](https://arxiv.org/pdf/2607.18703)
- **RenderFlow** (Disney Research/ETH, Jan 2026): single-step conditional flow neural rendering, near real time — [arXiv 2601.06928](https://arxiv.org/html/2601.06928v2); **RGBX-Next** estimates G-buffers from real videos to get paired training data — [arXiv 2608.13929](https://arxiv.org/pdf/2608.13929)

#### D. Closed / API-only (for reference — not open)
- **Decart MirageLSD** (Jul 2025): live-stream video-to-video diffusion, 24 FPS, < 40 ms per frame on Hopper GPUs via mega-kernels and architecture-aware pruning; closed — [Decart Mirage page](https://decart.ai/publications/mirage)
- **Decart Oasis 3** (10 Jun 2026): photorealistic driving world model via API at $0.02/s, no open weights found — [TechCrunch](https://techcrunch.com/2026/06/10/decarts-new-world-model-can-simulate-hours-of-photorealistic-driving-with-some-caveats/); Lucy 2.6 live video model (Nov 2026) — [Decart blog](https://decart.ai/blog)
- **Odyssey**: Odyssey-1 (May 2025), Odyssey-2 (3 Nov 2025), Odyssey-3 (14B, 832×480, free research-preview demo; date not confirmed) — hosted, not open weights — [the-decoder Odyssey-3](https://the-decoder.com/odyssey-3-is-a-new-generative-world-model-that-you-can-try-for-free/); [Odyssey-1](https://odyssey.ml/introducing-odyssey-1)
- **Dynamics Lab Mirage / Mirage 2** (Jul / 21 Aug 2025): real-time general-domain world engine from image/text, ~200 ms latency, > 10 min play (company claims); "Magica 2" naming only in a low-authority blog — not open — [CGWORLD Mirage 2](https://cgworld.jp/flashnews/01-202509-Mirage2.html); [skywork.ai blog](https://skywork.ai/skypage/en/mirage-ai-minecraft-generative-worlds/1976844853131145216)

### Inferences
- Open real-time world models now cluster into two hardware tiers: (a) 1–2B models that run frame-by-frame on one consumer GPU (Waypoint-1/1.5, Self-Forcing/LongLive/Causal Forcing 1.3B, LingBot-World 2.0 1.3B, FastFrames-S) and (b) 5–28B models that are "real time" only on 4–8 datacenter GPUs (Matrix-Game 3.0, WorldPlay, LingBot 14B, StreamDiffusionV2 14B). A car-computer-class target sits in tier (a).
- Matrix-Game 4.0 and Zing-0.5 (5B) are in between: single-GPU real time at 480p, but on an RTX 5090-class card.
- The "Wan 2.x + Self-Forcing/DMD" recipe is the de-facto open standard: nearly every open real-time model (Self-Forcing, LongLive, Krea, StreamDiffusionV2, Matrix-Game 3/4, LingBot, WorldPlay-5B, FastFrames) is a Wan2.1/2.2 distillation.
- Licences matter for any product: Apache-2.0 options are Waypoint-1.5, Self-Forcing, LongLive, Krea, StreamDiffusionV2, Zing-0.5, Matrix-Game 4.0, LingBot-World v1, SANA-WM weights; non-commercial ones are LingBot-World 2.0, FastFrames weights, and (probably) HY-WorldPlay.
- The user's mention of "a startup that will open-source a very strong world model" most likely refers to World Labs' Atlas (open weights planned early 2027) — out of this note's scope, covered by another researcher — [Crypto Briefing](https://cryptobriefing.com/world-labs-atlas-technical-report-open-source/).

### Gaps
- DIAMOND, Lucid, MineWorld, Genie-style replications (e.g., GameNGen-like open code) and Hunyuan World Voyager: not verified in this session (budget); from background knowledge they are older (2024–2025), lower-resolution or not real-time, and are superseded by the models above — treat as unverified.
- MotionStream (Adobe), Rolling Forcing, SkyReels-V2, MAGI-1 and other 2025 streaming methods were not re-checked.
- The 2026 WBench-Long entrants WorldCrafter, Alaya-EVOKE, AlayaWorld, Echo-WM, HelixWorld, ABot-World-0, Lyra 2.0, DreamX-World, SolarWM, WorldPlay2, Matrix-Game 3.5 were not individually researched (size, FPS, licence unknown here); they include the benchmark's best performers on memory and drift, so they deserve a follow-up.
- Hunyuan-GameCraft-2 weight release and its 16 FPS hardware are unconfirmed; Self-Forcing++ weight release status not confirmed.
- No independent latency (input-to-photon) measurements exist for most open models; most report FPS/throughput only.

---

## 2. Which techniques make video diffusion real time

### Takeaway
Real-time comes from stacking five things: (1) causal/autoregressive attention with a rolling KV cache, (2) few-step distillation (DMD, consistency distillation) trained on the model's own rollouts (Self/Causal Forcing, diffusion-forcing pretraining), (3) drift control (attention sinks, KV re-cache, memory retrieval, long self-rollout DMD), (4) a tiny or pruned decoder (TAEHV, ConvNeXt pixel decoders, pruned VAE) since the full video VAE can cost more than the DiT, and (5) systems work (torch.compile/CUDA graphs, INT8/FP8/NVFP4, pipeline parallelism, async decode).

### Cited Findings
- **Causal attention + KV cache, frame-by-frame**: Waypoint-1 uses a causal mask so each frame attends only to itself and earlier frames, with a static rolling KV cache implemented with Flex Attention — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- **Diffusion forcing pretraining → self forcing (DMD) post-training**: Waypoint-1's recipe; self forcing aligns training with frame-by-frame inference and enables one-pass CFG and few-step denoising — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- **DMD distillation bidirectional→causal**: CausVid distils a 50-step model into a 4-step causal generator — [arXiv 2412.07772](https://arxiv.org/abs/2412.07772)
- **Self Forcing**: train on own rollouts with KV cache, holistic video loss, stochastic gradient truncation, rolling KV cache — [arXiv 2506.08009](https://arxiv.org/abs/2506.08009)
- **Causal teacher / consistency distillation**: Causal Forcing initialises from an AR teacher; Causal Forcing++ uses causal consistency distillation for frame-wise 2-step generation with lower first-frame latency — [arXiv 2602.02214](https://arxiv.org/abs/2602.02214); [arXiv 2605.15141](https://arxiv.org/abs/2605.15141)
- **Consistency distillation then DMD over long self-rollouts** to cut steps and drift (LingBot-World 2.0) — [HF paper 2607.07534](https://huggingface.co/papers/2607.07534.md)
- **Multi-segment AR DMD + INT8 attention projections + pruned VAE decoder** (Matrix-Game 3.0) — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- **Context Forcing + memory** (WorldPlay): aligns memory context between memory-augmented bidirectional teacher and causal student; 4 steps vs 100 NFE — [WorldPlay arXiv](https://arxiv.org/html/2512.14614v1)
- **Long-horizon tricks**: attention sink, KV-recache, streaming long tuning, KV-cache relative RoPE, TriAttention KV compression (LongLive) — [GitHub NVlabs/LongLive](https://github.com/NVlabs/LongLive); KV-cache recomputation and attention bias (Krea) — [HF Krea](https://huggingface.co/krea/krea-realtime-video); Self-Forcing++ guidance on segments of self-generated long videos — [arXiv 2510.02283](https://arxiv.org/abs/2510.02283v1)
- **Tiny decoders**: TAEHV decodes 61 frames of 512×320 in ~0.5 s vs 2–3 s for the full VAE, < 0.5 GB vs 6–9 GB (GH200, fp16); Wan2.1 checkpoint taew2_1.pth; StreamingTAEHV wrapper for live/world-model use — [GitHub madebyollin/taehv](https://github.com/madebyollin/taehv); Waypoint-1.5 uses a TAEHV variant (taehv1_5) as its main autoencoder — [HF Waypoint-1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- FastFrames' ConvNeXt pixel decoder (adversarially trained with DINOv3 discriminator) takes 0.9 ms vs 147 ms for the Wan VAE — the VAE alone otherwise exceeds a 50 ms frame budget — [Neurohive](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)
- A 19M-parameter TAEHV-style Wan-compatible decoder vs the 555M Wan decoder shows slightly lower PSNR / higher LPIPS — [ZYT-World paper (search summary)](https://arxiv.org/pdf/2609.21712)
- **Systems**: AdaLN feature caching, fused QKV, torch.compile max-autotune fullgraph (WorldEngine) — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1); SLO-aware batching, pipeline parallelism across steps/layers, TensorRT option — [arXiv 2511.07399](https://arxiv.org/abs/2511.07399), [GitHub StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2); NVFP4 on GB200 (45.7 FPS LongLive 2.0) — [GitHub LongLive](https://github.com/NVlabs/LongLive); asynchronous VAE decode on a separate GPU (Matrix-Game 3.0, 8+1) — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2); w8a8 quantization gives Waypoint-1.5 56→72 FPS on RTX 5090 — [HF Waypoint-1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Decart attributes MirageLSD's < 40 ms/frame to mega-kernels and architecture-aware pruning on Hopper GPUs — [Decart Mirage](https://decart.ai/publications/mirage)
- **Fewer tokens per frame**: Waypoint-1 uses 256 tokens per frame — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- **Linear attention**: SANA-WM uses a hybrid linear-attention DiT for minute-scale generation with 36× higher throughput than open baselines (not streaming/interactive) — [arXiv 2605.15178](https://arxiv.org/html/2605.15178v1)

### Inferences
- The decoder is a first-class bottleneck: at 1–2B, a full Wan VAE decode (~147 ms) costs more than several DiT steps; a Tesla-style system almost certainly uses a tiny/custom decoder, and any reproduction should plan to distil one (TAEHV or FastFrames-style) on its own domain (AlayaRenderer-Flash needed to).
- 1–2 denoising steps per frame is now the norm for the fastest systems (Waypoint 2-step, Matrix-Game 4.0 1–2 steps, Causal Forcing++ frame-wise 2-step, StreamDiffusionV2 1–4 steps).
- Tesla's described scheme (noise the previous output, denoise with conditioning) is close to the SDEdit-like "strength" mode of streaming V2V models (Krea strength 0.3, StreamDiffusionV2 noise controller) combined with a causal KV-cached backbone.

### Gaps
- No public ablation found that isolates how much each trick contributes on consumer GPUs.
- Exact denoising step counts and per-frame latency are missing for several models (Matrix-Game 3.0, LingBot 2.0, Zing GPU type).

---

## 3. How far can a ~1B model go on a consumer GPU or a Mac (Apple Silicon) today

### Takeaway
On a single consumer NVIDIA GPU a ~1B frame-causal model can already do 720p at 56–72 FPS (RTX 5090) or 30 FPS (RTX 3090, w8a8) — Waypoint-1.5 is the proof point; Wan-1.3B Self-Forcing-type models reach ~10 FPS at 480p on an RTX 4090 out of the box and far more with FastFrames-style decoder/cache tricks. On Apple Silicon there is no published measured FPS for any interactive world model as of Dec 2026; Overworld only targets Macs with its 360p model.

### Cited Findings
- Waypoint-1.5 1.2B, 720p: 56 FPS (RTX 5090, 4-step, unquantized), 72 FPS (RTX 5090, w8a8), 30 FPS (RTX 3090, w8a8) — [HF Waypoint-1.5-1B](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Waypoint-1-Small 2.3B (360p): 30 FPS at 4 steps, 60 FPS at 2 steps on RTX 5090 — [HF blog Waypoint-1](https://huggingface.co/blog/waypoint-1)
- Self-Forcing 1.3B, 480p: ~10 FPS on one RTX 4090 with optimizations, ~16 FPS on H100, ~0.8 s latency — [self-forcing.github.io](https://self-forcing.github.io/); requires ≥ 24 GB VRAM — [GitHub Self-Forcing](https://github.com/guandeh17/Self-Forcing)
- FastFrames-S 1.3B: 36 ms/response (~28/s) on one B200 at ~480p; H100 25–50% slower — [Neurohive](https://neurohive.io/en/state-of-the-art/fastframes-real-time-video-generation/)
- Matrix-Game 4.0 (Wan2.2-5B Fun Control) on RTX 5090 at 480p: ~83 FPS (1 step) / ~57 FPS (2 steps) claimed, ~38–39 FPS measured in online sessions per GitHub table, ~18.5 GiB VRAM — [Pandaily](https://pandaily.com/skywork-matrix-game-4-open-source-game-engine-real-time-neural-rendering-rtx-5090)
- Zing-0.5 5B: 24 FPS at 832×480 on a single GPU (type not found) — [aiweekly](https://aiweekly.co/alerts/zing-05-ships-5b-playable-world-model-at-24-fps-with-joint-keyboard-and-text)
- Yume1.5: 12 FPS at 540p on one A100 — [arXiv 2512.22096](https://arxiv.org/html/2512.22096v1)
- Apple Silicon: Waypoint-1.5 360p model is "designed around local real-time generation on Nvidia laptop GPUs, and (soon) Apple Silicon" — [HF Waypoint-1.5-1B-360P](https://huggingface.co/Overworld/Waypoint-1.5-1B-360P)
- mlx-video runs Wan2.1/2.2 and LTX-2 text-to-video on Apple Silicon (no real-time FPS reported) — [GitHub Blaizzy/mlx-video](https://github.com/Blaizzy/mlx-video)
- Best documented real-time diffusion on a Mac is image-to-image: 22.7 FPS with SDXS-512 via CoreML on an M3 Ultra — [alphaXiv 2605.16259](https://www.alphaxiv.org/abs/2605.16259)
- A deployment report runs a 20B video DiT (MiniMax H3) on Apple Silicon with MLX (not real time; no FPS in excerpt) — [arXiv 2611.00843](https://arxiv.org/pdf/2611.00843)

### Inferences
- A ~1B frame-causal model at 360–480p with a tiny decoder and 1–2 steps is realistically real time on an RTX 3090/4090-class GPU today; 720p real time needs RTX 5090-class plus INT8.
- For a Mac, expect 360p-class real time at best near term (Overworld's stated target); an M-series Max/Ultra has far less low-precision matmul throughput than an RTX 5090 (inference from general hardware knowledge, not measured here).
- Tesla's ~1B at real time on an in-car computer is consistent with these consumer-GPU data points, especially if resolution is modest and a custom decoder is used.

### Gaps
- No measured Apple Silicon FPS for Waypoint-1.5-360P, Self-Forcing or any world model was found.
- No independent RTX 4090 numbers for LingBot-World 2.0 1.3B (the RTX 3060 / 60 FPS claim is informal and unverified).

---

## 4. Which could realistically be repurposed and conditioned on camera / perception features to render a car's surroundings

### Takeaway
The closest open blueprints are (1) Matrix-Game 4.0 — engine low-poly view → causal 1–2-step photoreal renderer, Apache-2.0, already includes a driving game — which is structurally the same as "perception features → photoreal view"; (2) Waypoint-1.5 (1.2B, Apache-2.0, frame-by-frame, fastest on consumer GPUs) as a backbone whose keyboard/mouse action module could be swapped for perception/camera features; (3) streaming video-to-video models (StreamDiffusionV2, Krea Realtime) that already do "noised previous/input frame → denoised output" in real time; and (4) camera-pose-conditioned models (LingBot-World v1 Apache, SANA-WM, Matrix-Game 3.0 memory) for ego-motion consistency. G-buffer renderers (FrameDiffuser, AlayaRenderer-Flash) show the conditioning pattern (geometry buffers + previous output) works autoregressively.

### Cited Findings
- Matrix-Game 4.0 renders an engine's low-poly structural view into detailed frames with a causal few-step model trained on paired UE5 low-poly/detailed frames; conditioning includes structural view, text captions, memory reference images, recent history; ships a "City Racing" driving game; Apache-2.0 — [Pandaily](https://pandaily.com/skywork-matrix-game-4-open-source-game-engine-real-time-neural-rendering-rtx-5090); [HF card](https://huggingface.co/OxBee/Matrix-Game-4.0)
- FrameDiffuser conditions on G-buffers plus its own previous output (ControlNet for structure, ControlLoRA for temporal coherence), stable over hundreds–thousands of frames — [arXiv 2512.16670](https://arxiv.org/abs/2512.16670v1)
- AlayaRenderer-Flash: G-buffer streams + text → stylized RGB at 31.54 FPS from engine-exported world states — [arXiv 2607.18703](https://arxiv.org/abs/2607.18703)
- RGBX-Next estimates G-buffers from real videos to create paired training data (relevant: a car can estimate depth/normals/semantics from cameras) — [arXiv 2608.13929](https://arxiv.org/pdf/2608.13929)
- StreamDiffusionV2 is built for live video-to-video with a motion-aware noise controller and < 0.5 s first frame — [arXiv 2511.07399](https://arxiv.org/abs/2511.07399); Krea Realtime supports streaming webcam/video input with strength ~0.3 — [HF Krea](https://huggingface.co/krea/krea-realtime-video)
- Camera-pose conditioning exists in open models: LingBot-World Base (Cam) uses intrinsics + poses (can be estimated with ViPE), Apache-2.0 — [GitHub lingbot-world](https://github.com/robbyant/lingbot-world); SANA-WM 6-DoF per-frame camera-to-world + intrinsics, Apache-2.0 weights — [arXiv 2605.15178](https://arxiv.org/html/2605.15178v1); Matrix-Game 3.0 retrieves memory by camera pose / FoV overlap with Plücker encoding — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2); WorldPlay injects continuous camera pose via PRoPE — [WorldPlay arXiv](https://arxiv.org/html/2512.14614v1)
- Matrix-Game 3.0 training data already includes real-world walking/city footage (OmniWorld-CityWalk, SpatialVid-HD, DL3DV-10K) — [arXiv 2604.08995](https://arxiv.org/html/2604.08995v2)
- Waypoint-1.5 accepts a starting image/video and keyboard/mouse; Apache-2.0; 1.2B; 720p 56–72 FPS on RTX 5090 — [HF Waypoint-1.5](https://huggingface.co/Overworld/Waypoint-1.5-1B)
- Domain caveat: pretrained TAEHV weights did not reconstruct game-domain content well enough for AlayaRenderer-Flash, requiring decoder re-distillation — [arXiv 2607.18703](https://arxiv.org/pdf/2607.18703)
- Long-horizon caveat: in WBench-Long, even the best model's revisit success falls from 82.52% (< 2 min) to 19.39% (> 10 min), and 6 of 9 hour-long models drift in rotation — [WBench-Long](https://arxiv.org/abs/2612.05396)

### Inferences
- A Reality-View-like system is better framed as a **conditioned neural renderer** (like Matrix-Game 4.0 / FrameDiffuser) than a free-running world model: per-frame perception features (depth, semantics, boxes, lanes, ego pose) anchor the geometry, so long-horizon drift — the main weakness of open world models — matters much less.
- Practical recipe sketch from open parts: Wan2.1-1.3B or Waypoint-1.5 causal backbone → add a ControlNet/adapter branch for perception maps (Wan "Fun Control" variants show this works, used by Matrix-Game 4.0) → Self-Forcing/Causal-Forcing DMD distillation to 1–2 steps → TAEHV or FastFrames-style decoder distilled on driving-like imagery → INT8/FP8 + torch.compile. Paired training data can be built from real videos by estimating depth/semantics/poses (RGBX-Next idea; ViPE for poses), so no simulator is strictly required.
- Licence-wise, Waypoint-1.5, Matrix-Game 4.0, Self-Forcing, LongLive, StreamDiffusionV2 and Krea (all Apache-2.0) are usable for a prototype; LingBot-World 2.0 and FastFrames weights are research-only.

### Gaps
- No open model found that is already conditioned on automotive perception outputs (occupancy, 3D boxes, lanes) in real time — that is the driving-specific area covered by another researcher.
- Matrix-Game 4.0's real-world (non-UE5) photorealism and its exact parameter count / step count are not documented in the sources found.
- Whether Wan2.1/2.2 base licences (believed Apache-2.0 from background knowledge) carry any extra restrictions was not verified in this session.
