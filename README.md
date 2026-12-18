# Hi, I'm Wenzhe Wang 👋

I build **RL post-training systems** focused on rollout reliability and reproducible diagnostics across NVIDIA GPUs and Ascend NPUs. I'm an **active committer on the [verl-omni](https://github.com/verl-project/verl-omni) project** and a co-owner of its [trainer module](https://github.com/verl-project/verl-omni/blob/main/docs/community/governance.md#active-committers).

I maintain **[RL RunCheck](https://github.com/WenzheWang/rl-runcheck)**. It traces a weight update from what the actor intended to publish to the weights rollout workers actually used for their first requests. **[Try the BF16 fault-and-repair replay offline](https://github.com/WenzheWang/rl-runcheck/blob/main/docs/quickstart.md#replay-the-bf16-fault-and-repair)** — no GPU required.

## Selected work

### Find where a rollout weight update went wrong

In a controlled A800 experiment, a worker loaded and acknowledged a payload containing a stale BF16 weight. RunCheck found the first mismatch at publication. After republishing the intended weight, all five fixed-token log probabilities matched the healthy control again. [Public receipt and reproduction](https://github.com/WenzheWang/rl-runcheck/tree/main/examples/bf16-rollout-reload) · [v0.2.0rc2 pre-release](https://github.com/WenzheWang/rl-runcheck/releases/tag/v0.2.0rc2)

I compared **2 replicas on 4 Ascend 950DT cards** with **4 replicas on 8 cards**, using TP=2 in both setups. The launcher blocked rollouts when a rank kept a stale weight shard or failed to report its active weight. It admitted requests once the readbacks matched the published weights. The experiment covers one sampled projection and one fixed request, not training throughput. [Experiment](https://github.com/WenzheWang/rl-runcheck/pull/30) · [Public replay receipt](https://github.com/WenzheWang/rl-runcheck/blob/main/examples/publication-roster/ascend-replica-scale.json)

### Compare diffusion rollouts across runs

I added an opt-in probe at the TransferQueue write boundary in verl-omni. It compares latent, timestep, and rollout log-probability digests by row identity and reports write submission order separately. [Merged change and validation](https://github.com/verl-project/verl-omni/pull/1076)

### Make native reward execution observable

I helped land a [shared microbatch executor for native reward scorers](https://github.com/verl-project/verl-omni/pull/924), then added [runtime statistics](https://github.com/verl-project/verl-omni/pull/955) for observed batch sizes, queue wait, and forward time.

**Distributed training in VeOmni:** I enabled [opt-in per-block `torch.compile` for dense Qwen3-VL with FSDP2 on CUDA](https://github.com/ByteDance-Seed/VeOmni/pull/1009) and extended [HSDP replica all-reduce control](https://github.com/ByteDance-Seed/VeOmni/pull/1026) to custom training loops during gradient accumulation.

<details>
<summary>Earlier contributions</summary>

- **verl-omni, reward execution:** [Replica scheduling #677](https://github.com/verl-project/verl-omni/pull/677), [PickScore CPU residency #708](https://github.com/verl-project/verl-omni/pull/708), [CLAP batching #367](https://github.com/verl-project/verl-omni/pull/367), and [PickScore batching #346](https://github.com/verl-project/verl-omni/pull/346).
- **verl-omni, trainer and rollout:** [IPC failure propagation #735](https://github.com/verl-project/verl-omni/pull/735), [adapter transport checks #758](https://github.com/verl-project/verl-omni/pull/758), [Qwen3-Omni Thinker DAPO #456](https://github.com/verl-project/verl-omni/pull/456), [leaner worker batches #430](https://github.com/verl-project/verl-omni/pull/430), and [reject silent fallbacks #429](https://github.com/verl-project/verl-omni/pull/429).
- **[VeOmni](https://github.com/ByteDance-Seed/VeOmni):** [Ascend Triton clamped SwiGLU #1104](https://github.com/ByteDance-Seed/VeOmni/pull/1104), [packed ChunkMBS #898](https://github.com/ByteDance-Seed/VeOmni/pull/898), and [deterministic mapping cycles #1045](https://github.com/ByteDance-Seed/VeOmni/pull/1045).
- **[verl](https://github.com/verl-project/verl):** [FSDP and SkyPilot guide updates #7185](https://github.com/verl-project/verl/pull/7185).
- **[TileLang](https://github.com/tile-ai/tilelang):** [Structured autotuning trial reporting #3393](https://github.com/tile-ai/tilelang/pull/3393) and [T.gemm k_pack validation #3094](https://github.com/tile-ai/tilelang/pull/3094).

</details>

## Research

I have a PhD from Zhejiang University, with a research background in computer vision and computational imaging. My current interests include distributed training systems and vision-language models.

### Selected publications

- **[Dig into Multi-modal Cues for Video Retrieval with Hierarchical Alignment](https://doi.org/10.24963/ijcai.2021/154)** — *IJCAI 2021* (first author)
- **[FlowTrain: Flow-Based Decoupled Training for Industrial-Grade Vision-Language Models](https://arxiv.org/abs/2606.23087)** — *EMNLP 2026* (co-author)
- **[A Siamese Transformer with Hierarchical Refinement for Lane Detection](https://doi.org/10.52202/079017-1293)** — *NeurIPS 2024*
- **[PR-Net: Preference Reasoning for Personalized Video Highlight Detection](https://arxiv.org/abs/2109.01799)** — *ICCV 2021*
- **[Interactive Few-Shot Learning: Limited Supervision, Better Medical Image Segmentation](https://doi.org/10.1109/TMI.2021.3060551)** — *IEEE TMI 2021*

<details>
<summary>More publications</summary>

- **[SinLane: Siamese Visual Transformer via Pyramid Feature Integration for Lane Detection](https://doi.org/10.3233/FAIA240481)** — *ECAI 2024*
- **[IFPNet: Integrated Feature Pyramid Network with Fusion Factor for Lane Detection](https://doi.org/10.1109/ICCVW60793.2023.00203)** — *ICCV Workshop 2023*
- **[Temporal Structured Illumination and Vision-Transformer Enables Large Field-of-View Binary Snapshot Ptychography](https://doi.org/10.1364/OE.504721)** — *Optics Express 2024*
- **[Propagation Dynamics of a Spatiotemporal Vortex Pulse in the Spatial Fractional System](https://doi.org/10.1364/PRJ.529463)** — *Photonics Research 2024*

</details>

[Full publication list on Google Scholar](https://scholar.google.com/citations?user=J4b99-cAAAAJ)

## Tools I work with

Python · C++ · CUDA · PyTorch · FSDP2/HSDP · Ray · Triton · TileLang · Ascend/NPU · Slurm · Docker

## Connect

- Email: w_wenzhe[AT]163.com
- Location: Hangzhou, China
