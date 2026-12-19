# Tesla FSD v15 "Reality View", Tesla's neural world simulator, and closed competitors (state as of 19 Dec 2026)

Source-quality note: Musk's X posts (status IDs 2124458557525397780, 2124459444620628193, 2124475458150334900) could not be fetched directly (x.com / xcancel returned HTTP 451). Every Musk statement below comes from news outlets that quote or paraphrase those posts: Electrek, Wccftech, Dataconomy, Not a Tesla App, Teslarati. Where outlets agree word for word, the quote is probably accurate. Tesla's official release notes were also seen only through secondary write-ups.

## 1. Architecture of Reality View: conditioning, size, steps, resolution, frame rate, latency, hardware

### Takeaway
Reality View is a separate generative model of about 1B parameters. It branches off the same Universal Vision Encoder (UVE) features that feed the ~3B-parameter driving model. It generates the next frames from the previous Reality View frame, which it noises and then denoises, conditioned on the UVE features. Musk calls it a "conditional mean-flow" diffusion transformer. It outputs 8-frame chunks at 36 fps, at the car's UI resolution, on half of one of the three TRIP accelerators on SoC B of the AI4 computer. Latency is admittedly high: reported as "a fraction of a second" by one outlet and "about one second" by another. Musk says a 35% cut is coming. The number of sampling steps, the exact resolution and the exact latency have not been published.

### Cited Findings
**Pipeline and conditioning**
- The FSD vision encoder turns camera input into features for the driving model. Reality View branches off from that same data into a separate model of about 1 billion parameters. That model takes the previous Reality View frame, adds noise and denoises it into the next frame. The last frame of each batch becomes the input for the next batch. (Source: Musk, per [Not a Tesla App, 23 Nov 2026](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video).)
- The Tesla Universal Vision Encoder (UVE) shares its features with two models: a separate 3B-parameter driving model that outputs actions, and the ~1B Reality View model. Reality View runs alongside the network that produces driving actions, not inside it. — [Dataconomy, 25 Nov 2026](https://dataconomy.com/2026/11/25/tesla-begins-fsd-v15-rollout-with-ai-generated-reality-view/); [Teslarati, 23 Nov 2026](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/)
- Musk described Reality View as a ~1B-parameter diffusion model using vision-encoder features that also feed a 3B driving model. Source: Musk's [X post 2124458557525397780](https://x.com/elonmusk/status/2124458557525397780), as quoted by [Electrek, 23 Nov 2026](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/).
- Musk describes the in-car model as a "conditional mean-flow" model. It is a much smaller relative of a "nearly pixel-perfect world model" that Tesla has had since 2025, used mainly for synthetic-data generation. — [Wccftech, 24 Nov 2026](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/); [Dataconomy](https://dataconomy.com/2026/11/25/tesla-begins-fsd-v15-rollout-with-ai-generated-reality-view/)
- Not a Tesla App reports Musk's wording as "pixel-perfect world model since last year", and says the in-car version is "much smaller". — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- **Distillation:** no outlet whose page I read quotes Musk or Tesla using the word "distilled". One secondary report surfaced in search calls the in-car model a "highly distilled derivative built on UVE", but I could not attribute that wording to a primary source. TechRadar, via TNW, describes it as "a shrunken version of one of Tesla's world models combined with a diffusion model". — [The Next Web, 23 Nov 2026](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety)
- **Planned conditioning change:** Musk said "we have ways to interleave newer UVE features along the diffusion transformer layers to cut roughly 35% of the latency." The fix needs no new hardware: fresher encoder features are injected deeper into the denoising process, instead of relying only on earlier features. This confirms that the backbone is a diffusion transformer (DiT). — [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/); [Not a Tesla App #5078](https://www.notateslaapp.com/news/5078/improvements-coming-to-fsd-v15-lower-latency-for-reality-view-santa-mode-more)
- **Source conflict on "separate model" vs "end-to-end":**
  - Crypto Briefing reports that the visualization "comes straight out of the driving model". It says Ashok Elluswamy backed the claim of better image quality at lower compute. — [Crypto Briefing](https://cryptobriefing.com/tesla-ai4-trip-real-time-ai-video/)
  - Tesla's release notes say Reality View replaces several separate model signals with a single end-to-end visualization that uses less compute. — [Electrek, 21 Nov 2026](https://electrek.co/2026/11/21/tesla-fsd-v15-rollout-25x-safety-reality-view/)
  - Musk's technical description is a separate ~1B branch on shared UVE features. — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)

**Output format, frame rate, resolution**
- Each cycle produces a chunk of 8 images at 36 fps, "matching the resolution of the vehicle UI". The UVE runs at 18 Hz, and the computation is spread across four processing cycles. — [Dataconomy](https://dataconomy.com/2026/11/25/tesla-begins-fsd-v15-rollout-with-ai-generated-reality-view/); [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/); [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/)
- The virtual camera sits above and behind the car. The image is generated video, not a feed from any physical camera. — [TeslaNorth, 11 Dec 2026](https://teslanorth.com/2026/12/11/tesla-reality-view-how-it-works); [The Next Web](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety)
- Users can drag a finger on the screen to change the perspective. That interaction shows input lag. — [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/)

**Latency (conflicting figures)**
- Musk: "Currently, the latency is a bit high due to compute constraints." — [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/); [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/)
- Teslarati: the view trails the windshield view "by a fraction of a second". — [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/). TechRadar, via TNW: about one second behind the road. — [The Next Web](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety)
- As of 11 Dec 2026, the 35% latency cut was not confirmed to be in owners' cars. — [TeslaNorth](https://teslanorth.com/2026/12/11/tesla-reality-view-how-it-works)

**Hardware and compute**
- Musk: "real-time AI video generation (no gaming engine!) using just half of one AI4 TRIP accelerator". After a decoder was moved into SRAM, "we only have half a TRIP out of three on SoC B, for this reality visualizer". — [Electrek, 23 Nov 2026](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/), quoting [X post 2124459444620628193](https://x.com/elonmusk/status/2124459444620628193)
- TRIP, Tesla's NPU, handles mainly 8-bit integer operations. Softmax has to be emulated in 28 steps, which makes transformer generation hard. — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/); [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/)
- AI4 has two SoCs, each with 3 NPU (TRIP) cores. Estimates of AI4 compute conflict:
  - SemiAnalysis: ~121.65 TOPS (three NPUs at 2.2 GHz). — [SemiAnalysis](https://newsletter.semianalysis.com/p/tesla-ai-capacity-expansion-h100)
  - Electrek: ~100–150 TOPS across both chips. — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/)
  - Not a Tesla App: "about 500 TOPS and 32GB RAM". — [Not a Tesla App, 4 Dec 2026](https://notateslaapp.com/news/5133/musk-ai4-is-now-10x-more-efficient-ai5-can-wait)
  - Tesla has published no official per-chip TOPS figure.
- A secondary site says Reality View runs on "just 20 TOPS of an AI4 TRIP accelerator". The figure is unattributed and comes with no derivation. — [BestHub, 24 Nov 2026](https://www.besthub.dev/articles/tesla-fsd-v15-reality-view-end-to-end-ai-generates-photorealistic-3a-game-world-in-real-time-on-20-tops-5de6d1d36f69)
- **Hardware eligibility:**
  - The initial rollout went to AI4 (HW4) cars only. — [TeslaNorth](https://teslanorth.com/2026/12/11/tesla-reality-view-how-it-works); [The Next Web](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety)
  - By 17 Dec 2026, v15.1.1 had reached Model 3/Y and Cybertruck. — [Not a Tesla App, 17 Dec 2026](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything)
  - No HW3 support has been announced. — [thetesries](https://www.thetesries.com/en/content/38941/how-does-tesla-reality-view-in-fsd-v15-turn-camera-footage-into-a-3d-world)
- **AI5:**
  - Musk says AI5 has "roughly 12X more compute", but "It's going to Optimus. Cars will remain at AI4." — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/), quoting [X post 2124475458150334900](https://x.com/elonmusk/status/2124475458150334900)
  - At the 2026 shareholder meeting, Musk said cars will move to AI5, AI6 or AI7 "several years from now". — [Not a Tesla App](https://notateslaapp.com/news/5133/musk-ai4-is-now-10x-more-efficient-ai5-can-wait)
  - Not a Tesla App also says Reality View "should improve further with AI5". — [Not a Tesla App](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- **Redundancy concern:** Musk's description shows SoC B running the decoder and the visualizer instead of idling as a failover backup. — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/)

**Release context**
- FSD (Supervised) v15.0.1 began rolling out on 21 Nov 2026. — [Electrek](https://electrek.co/2026/11/21/tesla-fsd-v15-rollout-25x-safety-reality-view/)
- Software build: 2026.38.6.11. — [Jalopnik](https://jalopnik.com/2326951/tesla-reality-view-ai-fsd)
- Wide release was tied to the Holiday Update. — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/); [TeslaNorth](https://teslanorth.com/2026/12/11/tesla-reality-view-how-it-works)
- The feature is called "Reality View" in Tesla's X announcement and "Tesla Augmented Reality" in the release notes. — [Electrek](https://electrek.co/2026/11/21/tesla-fsd-v15-rollout-25x-safety-reality-view/)
- Tesla's announcement post: [x.com/Tesla/status/2124222447855743019](https://x.com/Tesla/status/2124222447855743019). Release-notes post: [x.com/teslasi/status/2124229673056113100](https://x.com/teslasi/status/2124229673056113100). (Both via [The Next Web](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety).)
- Musk on 11 Dec 2026: "Only gets better from here". — [TeslaNorth](https://teslanorth.com/2026/12/11/tesla-reality-view-how-it-works), linking [X post 2131450825201356907](https://x.com/elonmusk/status/2131450825201356907)
- v15 claims a 10x larger model than v14. Electrek notes that the 3B figure is well below a 10x jump, and that Musk did not say whether 3B covers the whole stack. — [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/)

### Inferences
- **The timing is internally consistent.** 8 frames at 36 fps cover 222 ms of video. The UVE runs at 18 Hz (55.6 ms per cycle), so 4 UVE cycles also last 222 ms. The model most likely produces one 8-frame chunk every 4 encoder cycles. Playback at 36 fps is continuous, while the conditioning is updated only about every 0.22 s. That alone puts a floor of roughly 0.2–0.45 s of lag before any other delay. It fits both "a fraction of a second" and, with buffering and display, the "about 1 s" reports. This is my calculation, not a Tesla figure.
- **Mean flow suggests 1–2 sampling steps.** "Mean flow" refers to the MeanFlow family of methods (Geng et al., 2025), which learn an average velocity field so that sampling takes one or very few steps. So the in-car model probably uses 1 to a few denoising steps per chunk, not 20–50. Neither Tesla nor Musk has published a step count.
- **The "20 TOPS" figure roughly matches half a TRIP.** Take SemiAnalysis's estimate of ~121.65 TOPS per SoC with 3 TRIPs. Half of one TRIP is ~20 INT8 TOPS, so the unattributed 20 TOPS number is plausible. Treat it as an estimate, not a spec.
- **Practical target spec for open-source comparison:** about 1B-parameter DiT; conditioned on a frozen vision encoder's multi-camera features plus the previous output frame; autoregressive 8-frame chunks; 36 fps at screen resolution; roughly 20 INT8 TOPS; latency of a few hundred ms to about 1 s; novel viewpoint (above and behind the car) that no physical camera provides. A real-time open-source equivalent would need about 36 fps at around 1080p-class resolution, with few-step sampling, on consumer GPUs. Those GPUs have much more compute than half a TRIP, but run FP16 instead of INT8.

### Gaps
- No official figures for output resolution (only "UI resolution"), number of denoising steps, latent space or VAE, DiT depth or width, or end-to-end latency in ms.
- The original Musk posts could not be read (HTTP 451). The quotes rely on news-outlet transcription.
- Whether the 35% latency cut shipped in v15.1.x is not confirmed as of 19 Dec 2026.
- HW3 eligibility is not officially stated. Nothing suggests HW3 support.

## 2. How Reality View is likely trained, and what Tesla has said publicly

### Takeaway
Tesla has published nothing about how Reality View is trained. The only official hints are three. Musk says the in-car model is a much smaller relative of a "nearly pixel-perfect" world model that Tesla has used since 2025 for synthetic data. At ICCV 2025, Elluswamy showed a neural world simulator and a "Generative Gaussian Splatting" method, both trained on fleet multi-camera data, and the splatting can be trained jointly with the end-to-end model. Ground truth for a virtual above/behind camera most plausibly comes from 3D reconstruction (generative Gaussian splats) or world-simulator renders of fleet clips. That remains speculation.

### Cited Findings
- Musk: Tesla has had a "nearly pixel-perfect world model since 2025, primarily for synthetic data generation". The production car runs a smaller conditional mean-flow model. — [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/); [Dataconomy](https://dataconomy.com/2026/11/25/tesla-begins-fsd-v15-rollout-with-ai-generated-reality-view/)
- The v15 vision encoder is shared across FSD, Robotaxi and Optimus, and was trained on "millions of internet videos" according to the release notes. — [Electrek](https://electrek.co/2026/11/21/tesla-fsd-v15-rollout-25x-safety-reality-view/); [The Next Web](https://thenextweb.com/news/tesla-fsd-v15-reality-view-25x-safety)
- **Generative Gaussian Splatting (ICCV 2025), per the QbitAI write-up:**
  - It generalizes well and models dynamic objects without initialization.
  - It can be trained jointly with the end-to-end model.
  - All Gaussians are generated from the cameras of production cars.
  - Source: [QbitAI via BAAI Hub, 28 Oct 2025](https://hub.baai.ac.cn/view/49860)
- Teslarati says Generative Gaussian Splatting reconstructs 3D scenes "in milliseconds". — [Teslarati, 24 Oct 2025](https://www.teslarati.com/?p=295899). Another write-up says about 220 ms. That figure comes from a search-result summary of Chinese coverage (TMTPost) that I could not verify. — [TMTPost](https://www.tmtpost.com/7792223.html)
- In a thread summarizing the talk, Bradford Ferguson describes Tesla's splatting variant as "ridiculously fast", working with limited camera views, and needing no COLMAP. — [Bradford Ferguson thread, 25 Oct 2025](https://threadreaderapp.com/thread/1982161471644545387)
- Not a Tesla App's explainer: camera footage is "mapped onto 3D shapes", and a ~1B generative model "fills in gaps". An object rendered in 3D probably means FSD detected something. Flat elements such as crosswalks and traffic lights may be pure video texture. — [Not a Tesla App #5068](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video); [Not a Tesla App #5211](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything). This is the outlet's interpretation, not Tesla's.
- **Community reconstruction (not Tesla):** YouTuber "vogel" reconstructed a drive from 6 Model 3 cameras. Details:
  - About 13 minutes of footage, processed with Gaussian splatting in an optimization loop that took about 3 hours, so not real time.
  - The cameras were out of sync by up to 8.7 ms.
  - Moving cars were removed and replaced with 3D models.
  - Pure diffusion "failed" in his tests. He speculates that Tesla does 3D reconstruction plus diffusion for the "last 10%" of realism.
  - His project is open source on GitHub.
  - Source: [Not a Tesla App #5068](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- Tesla has not confirmed that Gaussian splatting is the main rendering method. — [thetesries, 25 Nov 2026](https://www.thetesries.com/en/content/38941/how-does-tesla-reality-view-in-fsd-v15-turn-camera-footage-into-a-3d-world)
- **Data scale stated at ICCV 2025:**
  - The fleet collects the equivalent of 500 years of driving per day.
  - Example input context: 7 cameras × 36 fps × 5 MP × 30 s, plus navigation, 100 Hz kinematics and 48 kHz audio, totals about 2B tokens.
  - A small reasoning model already ships in FSD v14.x.
  - Source: [QbitAI via BAAI Hub](https://hub.baai.ac.cn/view/49860)
- No primary video or slides of the ICCV 2025 talk were found. Elluswamy's related X post: [x.com/aelluswamy/status/1981644831790379245](https://x.com/aelluswamy/status/1981644831790379245) (via [Teslarati](https://www.teslarati.com/?p=295899)).

### Inferences
- **Most plausible training recipe (speculation, consistent with the clues above):**
  1. Run the big world simulator, or generative Gaussian-splat reconstruction, on fleet multi-camera clips.
  2. Render "chase-cam" target views from above and behind the ego car. Real cars have no such camera, so supervision has to be synthetic or reconstructed.
  3. Train or distill a small conditional mean-flow DiT that maps (UVE features, previous rendered frame) to the next 8 frames, using the large model as teacher or as the source of targets.
- Training on noisy previous frames, which matches the "takes previous frame, adds noise" description, is a standard way to make autoregressive video models robust to their own errors (a diffusion-forcing / noise-augmentation style).
- Because the generator is conditioned on the driving encoder's features, not on raw pixels, the training target is probably a joint "perception-to-render" objective. That would explain why Musk presents it as using less compute than the old separate-model visualization: it reuses the existing features.

### Gaps
- No Tesla paper, blog post or talk specifically on Reality View training, its data, its loss, or its teacher-student distillation was found.
- The ICCV 2025 talk was available to me only through secondary write-ups (Chinese and English). Specific numbers such as 220 ms could not be verified against the original.

## 3. Known failure modes and criticism

### Takeaway
Reported problems fall into five groups:
- **Latency:** the main complaint, acknowledged by Musk.
- **Hallucinations:** a phantom car in rain.
- **Omissions:** a missing light pole, cars missing beyond the lead vehicle, a raised drawbridge shown as open road.
- **No object permanence:** objects are forgotten once they leave the cameras' view.
- **Visual artifacts:** a purple tint at night; broken paint colors, wraps and Santa/Halloween modes.

The main conceptual criticism (Jalopnik, Electrek, Not a Tesla App) is that a photorealistic generated image no longer tells the driver what FSD actually detected. I found no formal expert study of Reality View itself.

### Cited Findings
- **Latency:** Musk admits it is "a bit high". Reviewers note input lag when dragging the view. Electrek calls it "visibly laggy". — [Teslarati](https://www.teslarati.com/tesla-fsd-v15s-reality-drive-one-complaint-musk-solution/); [Electrek](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/)
- **Phantom car:** Dirty Tesla (@DirtyTesLa) reported a phantom car in front of the SUV ahead at a rainy intersection on v15.0.2, calling it "the craziest hallucination" he had seen from Reality View. — [Not a Tesla App, 17 Dec 2026](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything)
- **Missing pole:** In a parking lot, a light pole next to the car did not appear. Owner Devin Olsen: "It's not reality, but people are treating it like it is." — [Not a Tesla App #5211](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything)
- **Missing vehicles:** In Chuck Cook's drive, vehicles beyond the car directly ahead were not rendered until the lead cars turned. — [Tesla Oracle, 29 Nov 2026](https://teslaoracle.com/2026/11/29/users-note-quirks-and-flaws-in-the-fsd-v15-tesla-reality-view)
- **Drawbridge:** At a Jacksonville, FL drawbridge, the raised span was not shown and the display drew an open road. — [Tesla Oracle](https://teslaoracle.com/2026/11/29/users-note-quirks-and-flaws-in-the-fsd-v15-tesla-reality-view); [Tom's Hardware Italia](https://www.tomshw.it/automotive/tesla-reality-view-sbaglia-un-ponte-alzato-appare-come-strada-libera)
- **Display disappears:** Reality View vanished from the screen during Actually Smart Summon. — [Tesla Oracle](https://teslaoracle.com/2026/11/29/users-note-quirks-and-flaws-in-the-fsd-v15-tesla-reality-view), citing [x.com/DirtyTesLa/status/2124909739100328414](https://x.com/DirtyTesLa/status/2124909739100328414)
- **Memory and blind spots:**
  - No object permanence: objects are not remembered after they leave the cameras' view.
  - Objects right against the bumper, such as parking blocks, are invisible. This is worse on cars without a front bumper camera.
  - Source: [Not a Tesla App #5211](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything)
- **Purple tint:** A purple haze appears at night and in dark areas. Tesla engineer Shahan Neda said a fix is in progress. — [Not a Tesla App #5078](https://www.notateslaapp.com/news/5078/improvements-coming-to-fsd-v15-lower-latency-for-reality-view-santa-mode-more)
- **Broken customization:** Santa and Halloween modes, custom wraps and accurate paint colors broke. A Tesla UI engineer said the team is "working on it". — [Not a Tesla App #5078](https://www.notateslaapp.com/news/5078/improvements-coming-to-fsd-v15-lower-latency-for-reality-view-santa-mode-more)
  - By v15.1.1, a "Santa Mode Reality View" was listed as a feature. — [Not a Tesla App #5211](https://www.notateslaapp.com/news/5211/teslas-reality-view-is-great-for-parking-but-it-doesnt-see-everything)
- **Reflections and flat features:** Reflections are just image content. Crosswalks and traffic lights may be video texture rather than detections. Unlike the old visualization, which showed only detected objects, Reality View moves away from showing exactly what FSD reacts to. — [Not a Tesla App #5068](https://www.notateslaapp.com/news/5068/how-teslas-fsd-v15-reality-view-actually-works-video)
- **Jalopnik (Amber DaSilva, 24 Nov 2026):**
  - The images are "not replacements for the actual data visualization that FSD used to supply".
  - The feature "genuinely appears to make the user experience of FSD worse".
  - It notes "odd glitches and scale issues".
  - Source: [Jalopnik](https://jalopnik.com/2326951/tesla-reality-view-ai-fsd)
- **Electrek:** influencer clips do not prove driving performance. The 25x critical-intervention claim comes with no baseline. Running the visualizer on SoC B raises failover and redundancy questions. — [Electrek, 23 Nov 2026](https://electrek.co/2026/11/23/tesla-fsd-v15-ai4-last-shot-compute-limit/); [Electrek, 21 Nov 2026](https://electrek.co/2026/11/21/tesla-fsd-v15-rollout-25x-safety-reality-view/)
- **Safety framing:** Reality View is a generated visualization and "does not establish autonomous-driving performance". FSD remains supervised. — [Dataconomy](https://dataconomy.com/2026/11/25/tesla-begins-fsd-v15-rollout-with-ai-generated-reality-view/)
- **Expert quotes:** the only one surfaced is Missy Cummings's general remark that wherever there is a neural net, hallucination is possible. It predates Reality View and is about FSD and robotaxis in general. — [InsideEVs](https://insideevs.com/news/736711/tesla-robotaxi-doubt-science-fsd/)

### Inferences
- **Two error types matter for any open-source copy:**
  - Conditioning dropout: objects in the encoder features that the generator fails to draw, such as the pole, the drawbridge and the far cars.
  - Prior-driven hallucination: the generator invents plausible content, such as the phantom car in rain.
  - Both are typical of conditional autoregressive video diffusion. Grounding the output on explicit 3D detections or occupancy would reduce them.
- **No object permanence** suggests the model has no persistent 3D memory beyond the previous frame plus the current features.

### Gaps
- No quantitative failure rate, no academic or independent expert evaluation, and no Tesla statement about hallucination handling were found.
- It is unclear whether the latency reduction or the night-tint fix shipped in v15.1.1.

## 4. Tesla's big neural world simulator

### Takeaway
Ashok Elluswamy presented it at ICCV 2025 (talk around 22–24 Oct 2025). It is a learned, action-conditioned neural simulator trained on Tesla's fleet data. It synthesizes the next multi-camera state from the current state plus an action, and plugs into the driving policy for closed-loop evaluation, reinforcement learning, replay of past failures, and adversarial scenario injection. Tesla says the same approach extends to Optimus.

Several specs come only from a fan thread, not from Tesla: all 8 cameras, about 5 MP, real time with reduced test-time compute, steerable like a game. Musk's Nov 2026 description, a "nearly pixel-perfect world model since 2025", is the official confirmation that it exists and is used for synthetic data. It is not released.

### Cited Findings
- The simulator synthesizes the next state from the current state and the next action. It can be connected to a policy model and run closed-loop. It is trained on the same curated fleet dataset as FSD. Uses: closed-loop evaluation, large-scale RL, adversarial scenarios (for example a car cutting across two lanes), placing the AI in existing scenes, playing it as a game, and Optimus. Camera count, resolution, fps and rollout length are not stated in this write-up. — [QbitAI via BAAI Hub, 28 Oct 2025](https://hub.baai.ac.cn/view/49860)
- Teslarati describes it as generating "high-resolution, causal responses in real time", used by engineers to test new driving models in realistic virtual environments. — [Teslarati, 24 Oct 2025](https://www.teslarati.com/?p=295899)
- **Fan thread (Bradford Ferguson, interpretation, not Tesla):**
  - 8 simultaneous camera views at 5 MP per stream.
  - Runs in real time with lower test-time compute.
  - Responds to steering, brake and throttle.
  - Rollout length given inconsistently: "over a minute" in one place, "6+ minutes" in another.
  - Quotes attributed to the talk: "any kind of trash driving is good enough" (on training data) and "let the car drive and verify that it doesn't collide with anything for a very long time".
  - Source: [threadreaderapp, 25 Oct 2025](https://threadreaderapp.com/thread/1982161471644545387)
- Musk in Nov 2026: a "nearly pixel-perfect world model since 2025, primarily for synthetic data generation". — [Wccftech](https://wccftech.com/tesla-is-running-a-1-billion-parameter-ai-model-inside-its-cars-to-generate-real-time-visuals-at-36-fps/)
- Secondary coverage says Tesla's own framing is that generated video and real video "look exactly the same". That is an unverified company claim. — search summary of [iTiger/Deep News](https://www.itiger.com/news/1146546403)
- The "500 years of driving per day" figure appears in QbitAI's account of the talk. — [QbitAI via BAAI Hub](https://hub.baai.ac.cn/view/49860)

### Inferences
- Reality View is effectively the first consumer-facing spin-off of this simulator. The simulator renders the cameras' own views, and the in-car model renders a third-person view. Both are conditioned on encoder state.
- The simulator's real-time behaviour, if true, would run on datacenter hardware, not in the car.

### Gaps
- No primary video or slides of the ICCV 2025 talk were available. Exact resolution, fps, latency, parameter count, rollout horizon and architecture (diffusion vs autoregressive tokens) have not been published.
- Whether the "8 cameras, 5 MP, real time" claim reflects Elluswamy's words or the thread author's interpretation could not be verified.

## 5. Closed competitors doing similar things (as of Dec 2026)

### Takeaway
No competitor has been reported to ship an in-car, real-time generative visualization like Reality View. Competitors' world models are cloud or datacenter simulation and evaluation tools, all closed:
- Wayve GAIA-3: offline evaluation.
- Waymo World Model: built on Genie 3, camera plus lidar, with an efficient variant described as "real-time".
- XPeng X-World 1.6: interactive, drivable with a steering wheel and pedals.
- Li Auto MindSim and Huawei World Engine: cloud training.
- DeepMind Genie 4: a general interactive, real-time world model in research preview.

comma.ai trains openpilot inside a world model, but does not visualize with it.

### Cited Findings
- **Wayve GAIA-3:**
  - Announced 2 Dec 2025.
  - 15B-parameter generative world model, about 2x GAIA-2, with a 2x larger video tokenizer and about 10x more training data.
  - Aimed at evaluation and validation: safety-critical scenario generation, embodiment transfer across vehicle rigs, controlled visual diversity.
  - Wayve reports a 5x reduction in synthetic-test rejection, which is a company claim.
  - Partnered with the University of Warwick on DriveSafeSim.
  - Not open. I found no real-time claim.
  - Sources: search summary of [S&P AutoTechInsight](https://autotechinsight.spglobal.com/news/5285434/wayve-unveils-gaia-3-to-enhance-autonomous-driving-ai-evaluation) and [Automotive World](https://www.automotiveworld.com/news/wayve-unveils-gaia-3-for-autonomous-driving-tests/)
  - GAIA-2 paper (multi-view controllable): [arXiv 2503.20523](https://arxiv.org/html/2503.20523v1)
- **Waymo World Model:**
  - Announced 6 Feb 2026, built on DeepMind's Genie 3.
  - Generates camera and lidar (4D point clouds).
  - Three kinds of control: driving actions, scene layout, and language (weather, time of day).
  - Can convert dashcam or phone videos into simulations.
  - A more efficient variant simulates longer scenes with a "dramatic reduction in compute". One caption calls it "real-time", with no figures.
  - Internal tool, not released. — [Waymo blog](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation)
  - No benchmarks or independent evaluations were shared. — [The Decoder](https://the-decoder.com/waymo-taps-google-deepminds-genie-3-to-simulate-driving-scenarios-its-cars-have-never-seen/)
- **Google DeepMind Genie 3 and Genie 4:**
  - Genie 3: August 2025.
  - Project Genie for AI Ultra subscribers: 29 Jan 2026.
  - Genie 4: research preview in Oct 2026, covered on 27 Oct 2026.
  - Genie 4 holds a consistent scene up to about 2 minutes, double Genie 3. It adds real-time audio and text edits of weather or camera angle during a session.
  - Objects still drift and in-world text is illegible.
  - Access: trusted testers, then AI Ultra and Gemini API early-access partners. No public weights. — [TechCrunch](https://techcrunch.com/2026/10/27/googles-genie-4-world-model-adds-audio-more-realistic-worlds-and-real-time-steering/)
- **XPeng X-World:**
  - Controllable multi-view world model built on video diffusion, generating frames autoregressively for real-time interaction. Reported to be built on Wan 2.2. — [CleanTechnica, Apr 2026](https://cleantechnica.com/2026/04/28/xpeng-releases-world-model-technical-report-powering-vla-2-0-model-rd-and-verification/)
  - X-World 1.6 (23 Nov 2026): engineers drive through generated worlds with a steering wheel and pedals. It can generate 7 camera views from a single street image. Trajectory endpoint error is 20.9% lower than X-World 1.0. An arXiv paper and a demo are linked. Open-source status is not stated. — [XPeng pressroom](https://www.xpeng.com/pressroom/news/01a207a6036ba1e838d68a02a2110139)
  - X-Cache, a training-free speedup of 2.7x. — [CleanTechnica, May 2026](https://cleantechnica.com/2026/05/07/xpeng-unveils-the-world-model-accelerator-x-cache-which-requires-no-training-is-plug-and-play-and-boosts-inference-speed-by-2-7-times/)
  - X-Mind (CVPR 2026), using Recurrent Block Diffusion. — [S&P AutoTechInsight](https://autotechinsight.spglobal.com/news/5289202/xpeng-unveils-x-mind-predictive-world-model-for-autonomous-driving)
- **Li Auto:**
  - MindVLA-o1 comes with a multimodal world model called MindSim. It includes a latent "Predictive Latent World Model" and a closed-loop "Neural World Simulator" used as a teacher for RL.
  - Closed. Sources are mostly secondary. — [36Kr](https://eu.36kr.com/en/p/3463098292770179); [China Daily, 3 Dec 2025](https://govt.chinadaily.com.cn/s/202512/03/WS693019bd498e23165e06b500/world-models-new-driver-for-auto-autonomy.html)
- **Huawei ADS 4 (WEWA):**
  - A cloud "World Engine" for training and scenario generation, plus an in-car "World Action" model. One analysis gives 8B total parameters with about 2B active. Shipped from Sept 2025.
  - Closed. — [KrASIA](https://kr-asia.com/what-exactly-is-a-world-model-in-smart-driving); [36Kr](https://eu.36kr.com/en/p/3463098292770179)
- **comma.ai:**
  - openpilot 0.10 (Aug 2025) used a world model for plans, but a reprojective simulator for video.
  - openpilot 0.11 (Mar 2026) is the first comma model trained with both videos and plans generated by a world model. — [comma blog 0.11](https://blog.comma.ai/011release/)
  - Paper: "Learning to Drive from a World Model". — [arXiv 2504.19077](https://arxiv.org/html/2504.19077v1)
  - openpilot is open source, but the world-model training code is not in the repo, which ships only ONNX inference weights (per a third-party analysis). — [kvynlim analysis](https://kvynlim.github.io/industry-research/80-industry-intel/companies/comma-ai/openpilot-codebase-analysis)
  - Not a real-time in-car visualization.

### Inferences
- **On the in-car real-time axis, Tesla stands alone.** Every other driving world model is used offline or in the cloud. XPeng and Waymo claim interactive or "real-time" operation, but on datacenter hardware.
- **On the quality axis, Genie 4 and the Waymo World Model are likely the closest visual-quality references.** Genie 4 is general and interactive. Waymo's adds multi-sensor output. Neither runs in the car or on 20 TOPS.
- **For an open-source effort,** the relevant precedents are XPeng X-World (built on open Wan 2.2) and comma's world-model work (paper public, weights and training code not). They show how far public video-diffusion backbones can be pushed toward interactive driving simulation.

### Gaps
- NVIDIA (Cosmos is open-weight; its closed DRIVE Sim and Omniverse parts) was not researched here.
- Genie 3 and Genie 4 resolution and frame rate were not confirmed in sources fetched this session. Genie 3 is commonly cited as 720p at 24 fps, from DeepMind's Aug 2025 announcement, but this was not re-verified here.
- GAIA-3 resolution, real-time capability and access terms come only from search-result summaries. The primary Wayve page was not fetched (the AVI page returned 403).
- Li Auto and Huawei details rely on secondary Chinese-industry coverage. No primary technical reports were read.
