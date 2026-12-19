# World Labs (now part of AMD): the planned open-source world model (Atlas), RTFM, Marble, and whether they could power a live car "reality view" (state as of 19 Dec 2026)

## 1. What exactly was announced about open-sourcing, and is it out?

### Takeaway
On 8 Dec 2026 World Labs, now owned by AMD, said it will open-source **Atlas**, its 14B-parameter model for reconstructing and generating 3D worlds. The weights (and, per the project page, the code) are due in **"early 2027"**. **Nothing has been released yet**: no exact date, no licence, and no mention of training code. Today the only artefacts are the technical report (arXiv 2612.12474) and a paid closed API and web app. AMD's ownership appears to be the *reason* for the release ("AMD's open ecosystem commitment"), not an obstacle to it. No source mentions a ROCm-first release.

### Cited Findings
- On 8 Dec 2026 @theworldlabs posted: "As part of @AMD, we're supporting an open model ecosystem for researchers, developers and partners. Today, we're sharing a full technical report on Atlas, our model for reconstructing + generating 3D worlds. In early 2027, we'll open-source the model weights for anyone to use." — [World Labs on X](https://x.com/theworldlabs/status/2130362451237748764)
- The project page for the paper (dated 8 Dec 2026) says: "We plan to release the code and model weights in early 2027." It also says World Labs and AMD are "committed to building an open AI ecosystem with widely accessible open models." No licence is stated. — [worldlabs.ai/blog/atlas-paper](https://worldlabs.ai/blog/atlas-paper)
- Secondary coverage words it as "Model weights and code will be open-sourced in early 2027 under AMD's open ecosystem commitment" and says nothing of training code or licence. — [AlphaSignal, 8 Dec 2026](https://alphasignal.ai/news/world-labs-atlas-merges-3d-reconstruction-and-world-generation-into-one-14b)
- Fei-Fei Li said the team "worked our butts off to build Atlas" and would "soon be open-sourcing Atlas!" — quoted in [Digg](https://digg.com/tech/tfado56x) (her original post, [x.com/drfeifei/status/2130364010222797031](https://x.com/drfeifei/status/2130364010222797031), was not fetchable: HTTP 402)
- One article cautions that "for anyone to use" should not be read as confirming commercial-use or redistribution rights, because the licence terms are unpublished. — [Digg](https://digg.com/tech/tfado56x)
- Another report says no distribution date or licensing terms have been disclosed. — [Digital Today](https://www.digitaltoday.co.kr/en/view/137312/amd-world-labs-to-release-atlas-3d-generative-ai-weights-source-code-in-early-2027)
- The arXiv abstract page for "Atlas: Autoregressive View Synthesis from Reconstruction to Generation" (submitted 8 Dec 2026) links no code repository. The paper itself carries the standard arXiv non-exclusive licence, which says nothing about the model weights. — [arXiv 2612.12474](https://arxiv.org/abs/2612.12474)
- Per the coordinator's reading of @theworldlabs on 15 Dec 2026 (not independently fetched): the account called the Atlas weights its "first contribution to the open model ecosystem", quoting a Fei-Fei Li article titled "Could You Patent the Sun? Why AI Must Remain an Open Science, Especially Now". (See Gaps.)
- AMD announced the acquisition on 28 Sep 2026: $8.2B, all-stock. — [CNBC](https://www.cnbc.com/2026/09/28/amd-fei-fei-li-world-labs.html), [AMD Newsroom](https://newsroom.amd.com/news/amd-acquire-world-labs/)
- The deal closed on 16 Nov 2026. Fei-Fei Li became AMD EVP and Chief Scientist, reporting to Lisa Su. The release speaks only of "the open AI ecosystem" and contains no explicit open-weights commitment. It mentions neither ROCm, nor Instinct GPUs, nor Atlas or Marble. — [AMD IR press release](https://ir.amd.com/news-events/press-releases/detail/1306/amd-completes-acquisition-of-world-labs)
- Co-founders Justin Johnson and Ben Mildenhall continue to lead World Labs alongside Li. — [Yahoo Finance](https://finance.yahoo.com/technology/ai/articles/amd-completes-world-labs-acquisition-161224025.html)
- A commentator asked how well Atlas will run on non-AMD hardware. That question had not been answered as of the search. — [search summary of reactions, see explainx.ai](https://explainx.ai/blog/world-labs-atlas-technical-report-14b-open-weights-early-2027-amd-december-2026)
- World Labs' only *already open* item found is Spark, its 3D Gaussian-splat rendering engine (sparkjs.dev, "Spark 2.0"). It is a renderer, not a world model. — [Wikipedia: World model (AI)](https://en.wikipedia.org/wiki/World_model_(artificial_intelligence)); Spark is linked as a developer resource on [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)

### Inferences
- The release should include inference code and weights for the 14B model (probably the base model and/or the 8-step distilled student). Whether Atlas-3D (the splat/depth variant) or the speed-tuned Frameboy variant will be included is **not stated**.
- The paper's experiments were timed on an NVIDIA B200 (see section 2), so the weights will very likely run on NVIDIA. AMD's involvement makes ROCm support likely, but there is no evidence of an AMD-only release.
- Plan around "Q1–Q2 2027, licence unknown". Until the licence is published, don't count on commercial use.

### Gaps
- No exact release date, licence (Apache/MIT/custom/non-commercial?), or list of released checkpoints was found. Training code is not mentioned anywhere.
- I could not locate Fei-Fei Li's article "Could You Patent the Sun? Why AI Must Remain an Open Science, Especially Now". A search for the title returned only an unrelated 2021 ACS Central Science editorial by Benjamin G. Davis ([PubMed](https://pubmed.ncbi.nlm.nih.gov/34056081/)). The 15 Dec World Labs post therefore rests on the coordinator's direct reading of X.
- No GitHub or Hugging Face repository for Atlas was found.

## 2. Technical profile of Atlas (architecture, size, inputs and outputs, speed, hardware, consistency, quality)

### Takeaway
Atlas is a **14B framewise autoregressive diffusion transformer**, trained from scratch. It generates **one 1280×720 view at a time**, conditioned on all previous views. Those views can be camera-posed images, depth maps and timestamps, with optional text. Its native context is **128 views** (about 460K tokens). It spans the range from **reconstruction** (many input photos) to **generation** (a single image or text). It can output novel views, depth, point clouds and, via the Atlas-3D variant, **3D Gaussian splats**. The web product also exports meshes. **Out of the box it is not real-time or interactive.** A speed-optimised variant (Frameboy) streams at **up to 15 fps from cloud GPUs**. Quality claims are strong but almost all self-reported.

### Cited Findings
**Architecture and size**
- "Multimodal autoregressive diffusion transformer", an "omni world model for spatial intelligence" that handles text, images, video and 3D in one shared spatial context. Announced 1 Sep 2026. — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- The final model has 14B parameters (ablations use 5B). Native context is "460K tokens (128 views at 1280×720)". It is trained "from scratch on large-scale image and video data". — [arXiv HTML 2612.12474](https://arxiv.org/html/2612.12474)
- Components: **FLUX.2 VAE** (an image VAE, not a video VAE) and the **Qwen3-4B-FP8** text encoder. Blocks are "dense single-stream blocks with parallel attention", with SwiGLU and GQA. Positions use RoPE over time, rows and columns, plus the **RICE camera encoding**. — [arXiv HTML](https://arxiv.org/html/2612.12474); [project page](https://worldlabs.ai/blog/atlas-paper)
- Block-causal attention allows KV caching. The model is trained with teacher forcing, which beat diffusion forcing at matched compute (LPIPS 0.311 vs 0.319). It is distilled to an **8-step student** with guidance baked in, using "self-gradient forcing". — [project page](https://worldlabs.ai/blog/atlas-paper); [AlphaSignal](https://alphasignal.ai/news/world-labs-atlas-merges-3d-reconstruction-and-world-generation-into-one-14b)
- The core model represents a scene as an ordered sequence of posed images and needs no NeRF or splats. Explicit geometry is recovered afterwards. — [AlphaSignal](https://alphasignal.ai/news/world-labs-atlas-merges-3d-reconstruction-and-world-generation-into-one-14b)
- Training used HSDP with Ulysses sequence parallelism, BF16 attention, MXFP8 matmuls and custom kernels. Data is "internal images and videos" plus DL3DV, RE10K and web-scale video in the ablations. Training videos are posed by "an internal structure-from-motion pipeline". No driving dataset is named as training data; KITTI appears only in the references. — [arXiv HTML](https://arxiv.org/html/2612.12474)

**Inputs and outputs**
- Inputs: text, images, depth maps, timestamps and camera poses. Cameras are optional and can be encoded as missing. Optional "scale anchors" (depth on selected pixels) resolve scale. — [project page](https://worldlabs.ai/blog/atlas-paper)
- **Atlas takes camera poses as input but does not predict them.** For unposed inputs the paper uses VGGT-Ω to supply the poses (the "Atlas-3D†" setting). — [arXiv HTML](https://arxiv.org/html/2612.12474)
- Outputs: novel views, depth maps, point clouds (fused depth), and 3D Gaussian splats via Atlas-3D. — [project page](https://worldlabs.ai/blog/atlas-paper)
- Product outputs: camera-controlled video, splats, and textured meshes or simplified colliders for game engines. Up to 64 photos are accepted in Viewfinder. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)
- Marketing claims: "up to 1 minute of video at 1440p", and "faithful reconstructions with as few as two or three images". — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- **Non-pinhole cameras:** RICE handles fisheye and barrel distortion. Models trained only on 256×256 pinhole images generalised to fisheye. — [project page](https://worldlabs.ai/blog/atlas-paper); [AlphaSignal](https://alphasignal.ai/news/world-labs-atlas-merges-3d-reconstruction-and-world-generation-into-one-14b)
- **Dynamic scenes:** timestamps are encoded independently of pose, so scenes can be static or dynamic, with time frozen, slowed, reversed or looped. Benchmarks: Cam×Time and NVDynScene (reconstruction LPIPS 0.189 and 0.236), DyCheck and AnyViewBench (generation). — [project page](https://worldlabs.ai/blog/atlas-paper); [arXiv HTML](https://arxiv.org/html/2612.12474)
- The launch page says Atlas "reframes" footage from 3–5 cameras, predicts per-frame depth for video of real spaces, and supports Real-to-Sim workflows for robotics. — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)

**Persistence and consistency**
- Hierarchical rollout: keyframes are generated first and cached, then in-between views are generated in parallel. This produces **2,048 consistent views from 8 input images** (LPIPS 0.219, vs 0.839 for a sliding window). — [project page](https://worldlabs.ai/blog/atlas-paper); [AlphaSignal](https://alphasignal.ai/news/world-labs-atlas-merges-3d-reconstruction-and-world-generation-into-one-14b)
- The keyframe-first approach **needs the camera route in advance**. The report says "As presented here, Atlas is not interactive" and does not study real-time responses to actions. — [Digg summary of the report](https://digg.com/tech/tfado56x); [unite.ai/agentspulse summary via search](https://agentspulse.github.io/tutorials/atlas-world-model-architecture/)

**Speed and hardware**
- Per-view timings in the paper were measured on **a single NVIDIA B200 "after warm-up"**. The figure itself could not be extracted (the PDF is >10 MB, and the HTML appendix with timings was truncated). — [project page](https://worldlabs.ai/blog/atlas-paper)
- The paper's limitations section says: "Autoregressive drift on long rollouts frustrates streaming inference; hierarchical sampling and distillation with self-gradient forcing reduce but do not eliminate it." and "Videos generated at high FPS flicker between frames, perhaps because we use an image VAE instead of a video VAE." — [arXiv HTML](https://arxiv.org/html/2612.12474)
- **Frameboy** (5 Nov 2026) is a research-preview demo. It streams a "highly optimized" Atlas variant "from cloud GPUs to your browser at up to 15 fps" with pixel-perfect camera control and colour plus depth per frame. It "must run on a powerful GPU server in the cloud", "is not cheap compared to local rendering methods", and offers only a curated list of scenes. Neither GPU count nor resolution is disclosed. — [worldlabs.ai/blog/atlas-realtime](https://worldlabs.ai/blog/atlas-realtime); [World Labs on X](https://x.com/theworldlabs/status/2118424455873741028)
- Splats reconstructed by Atlas "render on-device at high resolution and frame rates". — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)

**Quality versus others (mostly self-reported)**
- Sparse Mip-NeRF 360 with 2 views: LPIPS 0.437, vs 0.469 for GenRec. With all views it nearly matches Zip-NeRF (0.143 vs 0.135). — [project page](https://worldlabs.ai/blog/atlas-paper)
- Depth with Atlas-3D given poses: AbsRel 25.5×10⁻³, vs 29.1×10⁻³ for the next best. Without poses (VGGT poses): 33.8 vs 34.3, which the authors call within noise. — [project page](https://worldlabs.ai/blog/atlas-paper)
- Generation (Orbia): 85.8 vs 80.9 for WorldCrafter-Fast. This is World Labs' own evaluation. The same evaluation reportedly shows text-conditioned models leading on visual quality and 3D consistency. — [project page](https://worldlabs.ai/blog/atlas-paper); [Digg](https://digg.com/tech/tfado56x)
- On the third-party Rapidata leaderboard, Atlas led 19 video and world models at following camera-movement instructions (76.7% head-to-head win rate). — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)
- Human-preference charts on the launch page show Atlas preferred over MiniMax H3, Gemini Omni Flash, Happy Horse 1.1, FLUX 3 and Seedance 2.5 (about 75–94%). — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- No direct comparison with Genie 3 or Genie 4 was found. The Batch treats Genie 4 (DeepMind) and GWM Worlds 2 (Runway) as impressive interactive world models with very restricted access, and contrasts them with Atlas's "price list and an export button". — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)

**Access and pricing today (closed)**
- Public since 12 Nov 2026 through the web apps (Viewfinder, Chisel, Relight, Splats-to-Mesh) and the API. API prices: $0.04 for the first frame, then $0.008 per frame at 720p (the API maximum). Refining views into splats costs $5. Free-tier outputs cannot be used commercially. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)

### Inferences
- Atlas resembles a "generative multi-view reconstructor" (a scaled-up RTFM plus generation) more than a Genie-style action-conditioned game world model.
- A 14B diffusion transformer at 720p, even distilled to 8 steps, reaches about 15 fps only with an undisclosed, highly optimised variant on datacenter GPUs. A consumer GPU or an in-car computer would be far below real time unless the model is heavily distilled or shrunk.

### Gaps
- The exact seconds-per-view on a B200 (base and 8-step models), and Frameboy's GPU type, count and resolution, were not found.
- Training compute, layer count and hidden size were not found (they are in the paper's Appendix C, which was not readable).
- No independent reproduction exists. The Batch (12 Nov) noted that no paper or model card existed then. The 8 Dec paper since fixes the paper part, but results are still unreproduced until the weights ship.

## 3. RTFM, Marble, 2026 successors, and what is part of the open release

### Takeaway
**RTFM** (Oct 2025) was a smaller real-time frame model: one H100, no explicit 3D, posed frames as spatial memory, research preview, closed. **Marble** is World Labs' 3D-world generator (Gaussian splats), released commercially about a year before Atlas. **Atlas** (Sep 2026) is the explicit successor that "builds on RTFM's concepts and scales them up" and shares Marble's splat format. Only **Atlas** has been announced for open-weights release. No source says RTFM or Marble will be open-sourced.

### Cited Findings
- RTFM (16 Oct 2025) is "an autoregressive diffusion transformer operating on sequences of frames". It is trained end-to-end on video, uses no explicit 3D representation, uses posed frames as spatial memory, and uses "context juggling" (retrieving nearby posed frames) to keep large worlds persistent. It runs at "interactive framerates" on "just a single H100 GPU" (no fps figure) and was "available today as a research preview". It can render real scenes from short videos or multiple views, and can be paired with Marble to start from a single image. Its page makes no open-source statement and implies static worlds ("We can augment it to model dynamic worlds"). — [worldlabs.ai/blog/rtfm](https://www.worldlabs.ai/blog/rtfm)
- The Frameboy post says RTFM "was primarily designed for interpolating between a preexisting set of viewpoints", whereas Atlas builds on RTFM's concepts, scales them up, and can also generate scenes from scratch. — [worldlabs.ai/blog/atlas-realtime](https://worldlabs.ai/blog/atlas-realtime)
- Marble is World Labs' earlier world model, made public a year before Atlas and later offered through an API. Atlas uses the same 3D splat format. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives); [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- 2026 products built on Atlas: Atlas launch and early access (1 Sep), Frameboy real-time preview (5 Nov), public release with Viewfinder, Chisel and API (12 Nov), and the technical report (8 Dec). — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas); [worldlabs.ai/blog/atlas-realtime](https://worldlabs.ai/blog/atlas-realtime); [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives); [arXiv](https://arxiv.org/abs/2612.12474)
- Per the coordinator's reading of @theworldlabs: Darkroom and Splat Lens are live in the Atlas web app (11 Dec). Atlas Viewfinder (4 Dec) does spatial outpainting from one image and exports a 3D Gaussian splat plus collider mesh viewable in three.js/WebGPU. (Not independently fetched.)

### Inferences
- The open release will be "Atlas weights + code". Nothing indicates that Frameboy's real-time variant, RTFM, or Marble's pipeline will be released. Real-time serving would remain something you build yourself.

### Gaps
- Whether the open release will include Atlas-3D (the splat-producing variant) and the distilled 8-step student is unknown.

## 4. Reactions from researchers: state of the art? limits?

### Takeaway
Reactions are enthusiastic: open weights for a frontier-class 3D world model are seen as a big deal. Martin Casado reportedly called Atlas the "opus 4.5" of 3D, and Thomas Wolf (Hugging Face) amplified the post. The Batch praised its practicality (price list, exports). Every benchmark is still self-reported or from preference leaderboards. The authors themselves list drift, flicker, no interactivity, and no pose estimation as limits.

### Cited Findings
- Thomas Wolf (Hugging Face) reposted the open-weights announcement. — [Thomas Wolf on X](https://x.com/Thom_Wolf/status/2130601869663998240)
- One developer called open weights for a 3D world model "huge", and Martin Casado reportedly called Atlas the "opus 4.5" of 3D. Casado is an a16z partner and appears in the paper's author list, so he is not independent. — search summary of [explainx.ai](https://explainx.ai/blog/world-labs-atlas-technical-report-14b-open-weights-early-2027-amd-december-2026) and [doomers.ai](https://doomers.ai/launches/world-labs-part-supporting-open); author list from [arXiv](https://arxiv.org/abs/2612.12474)
- The Batch's view: Atlas stands out because it has "a price list and an export button" while rival models are hard to access. Its caveats are accuracy claims resting mostly on World Labs' own tests and the non-commercial free tier. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)
- Limits relayed from the report: "As presented here, Atlas is not interactive". Long generations need camera paths specified in advance. Drift is reduced but not eliminated, and high-fps output flickers. Atlas takes poses rather than predicting them. Views generated from one image are plausible completions, "not evidence of what was there". — [Digg](https://digg.com/tech/tfado56x); [arXiv HTML](https://arxiv.org/html/2612.12474)
- The World Labs researcher Gowthami Somepalli summarised the core idea: "reconstruction and generation are two ends of the same spectrum". — [Digg](https://digg.com/tech/tfado56x)

### Inferences
- On camera-controlled novel-view synthesis and sparse-view reconstruction, Atlas appears state of the art among models with announced open weights. "State of the art versus Genie 3/4" cannot be established, because those models do different things (action-conditioned interactive worlds) and no head-to-head exists.

### Gaps
- No critical third-party technical review was found (e.g. from academic 3D-vision researchers or independent benchmarks after the paper). That is expected, since the weights are not out.

## 5. Usefulness for our use case: a live "reality view" of real surroundings from car cameras

### Takeaway
Atlas is **conceptually the closest open-to-be model** to what we want. It conditions on **real posed camera images and video**, handles **fisheye and multi-camera** footage, models **dynamic scenes with timestamps**, outputs **colour plus depth plus splats**, and is ranked first on camera control. It **is not a drop-in live system**:
- It needs camera poses from an external SLAM or SfM system.
- The open version is a 14B offline model.
- The real-time variant reaches only ~15 fps on undisclosed cloud GPUs and is not announced for release.
- Streaming suffers from drift.
- It was not trained or evaluated on driving data.

The realistic path is a **hybrid**:
- **Online:** fast reconstruction of the street, either Gaussian splats rendered in real time (e.g. with Spark or another splat renderer), or a small distilled Atlas-style student that renders the virtual "behind/above" camera from the last N posed car frames.
- **Offline or in the cloud:** Atlas fills in unseen regions and generates training data.

### Cited Findings
- **Real camera input is supported:** "Spatial reconstruction" works from one to dozens of images (over a hundred possible). Atlas reframes footage from 3–5 cameras and predicts per-frame depth on videos of real spaces. — [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- "The more it sees, the less it imagines": with overlapping photos it reconstructs, with one photo it generates. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives)
- **Poses must be provided:** Atlas does not predict camera poses. The paper uses VGGT-Ω for unposed inputs, and training data was posed by an internal SfM pipeline. — [arXiv HTML](https://arxiv.org/html/2612.12474)
- **Car-style optics:** RICE supports fisheye and barrel distortion. — [project page](https://worldlabs.ai/blog/atlas-paper)
- **Dynamic content** (other cars, pedestrians): timestamps are modelled independently of pose, with results on dynamic novel-view benchmarks (Cam×Time, NVDynScene). — [project page](https://worldlabs.ai/blog/atlas-paper)
- **Streaming is the weak point:** "Autoregressive drift on long rollouts frustrates streaming inference". Long rollouts rely on keyframes along a camera path known in advance. — [arXiv HTML](https://arxiv.org/html/2612.12474); [Digg](https://digg.com/tech/tfado56x)
- **Real-time exists only as a closed cloud demo:** Frameboy reaches up to 15 fps from cloud GPUs, is "not cheap", and shows curated scenes only. — [worldlabs.ai/blog/atlas-realtime](https://worldlabs.ai/blog/atlas-realtime)
- **Explicit 3D is fast to render:** "Explicit 3D predictions are useful for fast rendering" (paper). Atlas splats render on-device at high frame rates. — [arXiv HTML](https://arxiv.org/html/2612.12474); [worldlabs.ai/blog/atlas](https://worldlabs.ai/blog/atlas)
- **No driving focus:** driving and autonomous vehicles are not mentioned on the launch or paper pages, and no driving dataset is named as training data. — [project page](https://worldlabs.ai/blog/atlas-paper); [arXiv HTML](https://arxiv.org/html/2612.12474)
- **Cost of the closed API** for experiments: $0.008 per 720p frame after the first ($0.04). At 15 fps that is about $0.12 per second of video, before any licence question. Free-tier outputs are non-commercial. — [The Batch](https://www.deeplearning.ai/the-batch/amds-world-model-arrives) (the per-second figure is my arithmetic)

### Inferences
- **What we could do with the weights in 2027:**
  1. Feed the last K frames from the car's surround cameras, with poses from visual-inertial odometry or SLAM (or from VGGT-style models), and render a virtual chase or bird's-eye camera. The task is "reconstruction with small extrapolation", Atlas's strongest regime.
  2. Use Atlas-3D to produce Gaussian splats of the street and render them at 60+ fps locally, refreshing them periodically.
  3. Distil a much smaller student for latency, following Frameboy's precedent, which shows World Labs could do it at 15 fps.
- **Main risks:**
  - Latency and compute: a 14B model is not in-car hardware.
  - Hallucinated content in unseen regions, which is a safety issue for a driver-facing view.
  - Drift on long drives.
  - Fast ego-motion plus many moving actors, which is out of distribution because there is no driving data.
  - An unknown licence.
- For a demo or prototype on a desktop GPU or in the cloud, with recorded (not live) drives, Atlas weights should be usable relatively soon after release. A true live in-car system would need substantial distillation or a different, splat-first architecture.

### Gaps
- No public latency or throughput numbers exist for Atlas on any GPU, so it is unclear whether even an RTX 5090 or a single MI300X/MI355X could reach interactive rates.
- No evaluation on driving data (Waymo, nuScenes, etc.) or on large forward ego-motion was found.
- It is unclear whether the open release will include the dynamic/timestamp-conditioned capabilities and the Atlas-3D splat head.
