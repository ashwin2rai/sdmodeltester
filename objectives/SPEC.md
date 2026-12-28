# Stable Diffusion Image Test UI — V1 Specification

The single source of truth for what this repo must do. Owner decisions made during
development are folded in and marked **(owner)**. Progress and learnings: `status.md`.

## 1. Purpose

A deliberately small harness for testing **SD 1.5 and SDXL single-file `.safetensors`
checkpoints** — and **Z-Image Turbo / base** transformer files (BF16 or plain FP8) — on a **Google
Colab NVIDIA L4**. One checkpoint is loaded once, kept resident on
the GPU, and driven from a minimal browser UI exposed through Colab's built-in kernel proxy.
The backend exists to enable that loop, not as a general inference service.

Dominant workflow: generate one image → tweak the prompt → repeat. Secondary: 5–10 variations
of one prompt, truly batched. Optimize warm single-image latency first, batch throughput second.
Inspired by `videomodeltests` (https://github.com/ashwin2rai/videomodeltests) but narrower.

## 2. Scope

**In V1:** one `.safetensors` checkpoint per session with an explicit family (`sd15` | `sdxl` |
`zimage` | `zimage-base`, §4a–4b);
txt2img and img2img; real Diffusers backend + mock backend; CLI (`doctor`, `generate`, `serve`,
`benchmark`); one GPU worker queue; batching (1–10 images) with OOM fallback; six SD samplers (+ flow-match Euler for Z-Image);
`(text:1.2)` weights; one-level `{a | b}` alternatives; negative prompts; seed −1 / sequential
seeds; minimal UI with input upload and output reuse; metadata-free PNGs; clear queue; best-
effort secure clear-all; Colab notebook (built last); HF + Civitai downloads; built-in proxy only.

**Out:** GGUF, Diffusers folders (except Z-Image's own components, §4a), SD 2.x/SD3/Flux, model switching or multiple models, LoRA,
textual-inversion UI, ControlNet, inpainting, upscaling, SDXL refiner, auth, WebSockets/SSE,
multiple GPU workers, mid-generation cancel, queue editing, ngrok/Cloudflare, Docker/RunPod,
generation database, sidecar JSON, prompt metadata in PNGs, family auto-detection.

## 3. Platform & dependencies

- **Colab owns the platform**: Python (3.13 as of 2026-09), CUDA, NVIDIA driver, PyTorch. Never
  upgrade/replace torch in normal setup; `install_requirements` warns if pip changed it.
- `requirements.txt`: app deps only (flask, pillow) — the normal test suite needs no torch,
  diffusers, CUDA or model download. `requirements-inference.txt`: diffusers, transformers,
  accelerate, safetensors, huggingface_hub — **no torch**. Version ranges are chosen only after
  real L4 testing (§13); prompt weighting is in-house, so no extra dependency.
- No xFormers, FlashAttention wheels, bitsandbytes or custom CUDA extensions: FP16 + PyTorch
  SDPA is the baseline; optional acceleration is capability-detected and falls back.
- Behaviour prefers capability checks over version checks. Don't persist compiler caches
  across sessions.
- After real L4 testing, record a known-good snapshot in `compat/known-good-colab.md` (date,
  runtime, Python/torch/CUDA/GPU/VRAM, diffusers/transformers/accelerate versions, SDPA and
  compile status, chosen profile, SD1.5 + SDXL numbers). It is a recovery reference, not an
  installer. When Colab changes: run `doctor`, the mock suite, one SD1.5 + one SDXL checkpoint
  through `benchmark`, then update ranges narrowly and the snapshot.

## 4. Model loading & defaults

- Family is explicit and trusted: `sd15` → `StableDiffusionPipeline`, `sdxl` →
  `StableDiffusionXLPipeline`, both via `from_single_file` (Hub config fetch allowed), FP16 on
  CUDA, no CPU offload. Incompatible checkpoints fail with a clear error.
- SD1.5 safety checker disabled; SDXL invisible watermark disabled (txt2img and img2img).
- img2img reuses the loaded components (`from_pipe`); no second copy of the weights.

| | SD 1.5 | SDXL |
|---|---:|---:|
| size | 512×512 | 1024×1024 |
| steps / CFG | 25 / 7.5 | 25 / 5.0 |
| sampler | DPM++ 2M SDE Karras | DPM++ 2M SDE Karras |
| seed / images | −1 / 1 | −1 / 1 |
| img2img steps / influence | 15 / 5 | 15 / 5 |

Hidden in V1: clip skip (None), SDXL second prompts (reuse main), SDXL size conditioning
(pipeline defaults), refiner, offload, VAE slicing/tiling.

**`from_pipe` dtype:** diffusers' `from_pipe` casts every shared module to its `dtype`
argument, which defaults to float32 — img2img is always built with the pipeline's own dtype
(found 2026-10-17: before that fix, SD/SDXL silently ran in FP32 after load).

## 4a. Z-Image Turbo (`zimage`)

- 6B single-stream DiT + Qwen3-4B text encoder + 16-channel VAE; **BF16** (not FP16);
  `ZImagePipeline` / `ZImageImg2ImgPipeline` (diffusers ≥ 0.42.1, see `requirements-inference.txt`).
- The `.safetensors` file holds **only the transformer**, in the ComfyUI layout the Comfy-Org
  and community releases use; it is loaded with `ZImageTransformer2DModel.from_single_file`.
  Text encoder, VAE, tokenizer, scheduler and configs come from `Tongyi-MAI/Z-Image-Turbo`
  on the Hub (~7.7 GiB, cached; not gated).
- Supported weights, detected from the file header: BF16 (also F16/F32, loaded as BF16) and
  **plain FP8** (`F8_E4M3` / `F8_E5M2`: every tensor cast straight to FP8, same names as BF16).
  FP8 stays FP8 in VRAM via `enable_layerwise_casting` (storage = the file's FP8 type, compute
  BF16; diffusers keeps `t_embedder`/`cap_embedder`/norms in BF16). Memory saving only — not
  faster; no torchao.
- **ComfyUI scaled FP8** (most Civitai "fp8" fine-tunes): per layer `X.weight` (FP8) +
  `X.weight_scale` (F32, scalar or per row) + `X.comfy_quant` (U8 JSON) [+ `X.input_scale`].
  Dequantized once at load (`weight × weight_scale` → BF16, exact), so it needs BF16 VRAM;
  re-casting to plain FP8 would quantize twice. Found 2026-10-17 on a real Civitai file.
- Rejected with a clear error (also by `doctor --model`): int8 / NVFP4 (`weight_scale_2`) /
  other scale layouts (`_weight_scale`, `scale_weight`), Diffusers-layout files (the
  single-file converter expects ComfyUI names), non-Z-Image files.
- img2img is constructed from the loaded components (not `from_pipe`, whose dtype cast would
  undo FP8 storage).
- **img2img (owner, 2026-11-12)**: Diffusers' `int(steps × strength)` truncation snaps strength to
  `steps` levels crowded near pure noise. Instead the backend passes custom sigmas
  `linspace(s, s/steps, steps)` with pipeline strength 1, so every requested step runs and any
  starting noise is reachable. The level comes from the image influence (§7).
- Defaults: 1024×1024, **9 steps** (= 8 transformer passes), **CFG 0** (distilled; CFG > 0
  runs a negative pass), `flow_euler`. Sizes are multiples of **16**.
- L4 estimate (unverified): BF16 ≈ 19.3 GiB resident, FP8 ≈ 13.5 GiB, ~1 s/step at 1024².

## 4b. Z-Image base (`zimage-base`, owner 2026-12-21)

- The undistilled Z-Image (Apache 2.0). Everything in §4a applies (same 453-tensor ComfyUI
  layout, checked against the headers of Comfy-Org's `z_image_bf16.safetensors` and
  `z_image_turbo_bf16.safetensors`; same loader, weight formats, img2img).
- Components come from `Tongyi-MAI/Z-Image`: its text encoder and VAE are byte-identical to
  Turbo's, but its **scheduler uses shift 6** (Turbo 3), so they are not shared (the Hub caches
  per repo: ~7.7 GiB again on first load).
- Real CFG: `ZImagePipeline` runs a negative pass whenever guidance > 0 (`pos + g·(pos − neg)`),
  so negative prompts work, at ~2× the compute and activation memory per step.
- Defaults (model card: 28–50 steps, guidance 3–5): 1024², **28 steps**, **CFG 4**, `flow_euler`.
- Shared rules live in `FamilySpec` (`arch="zimage"`, `components`), not in name checks.


## 5. Samplers

App-owned IDs (never Diffusers class names), each built per job from the checkpoint's scheduler
config with explicit overrides, without reloading weights. Samplers are per family: SD1.5/SDXL
get the six SD samplers, Z-Image only `flow_euler`; others are rejected at enqueue and the UI
lists only the family's samplers:

| ID | Label | Scheduler |
|---|---|---|
| `dpmpp_2m_karras` | DPM++ 2M Karras | DPMSolverMultistep, `dpmsolver++`, Karras |
| `dpmpp_2m_sde_karras` | DPM++ 2M SDE Karras | DPMSolverMultistep, `sde-dpmsolver++`, Karras |
| `euler` | Euler | EulerDiscrete (Karras off) |
| `euler_a` | Euler a | EulerAncestralDiscrete |
| `heun` | Heun | HeunDiscrete (Karras off) |
| `dpm2_karras` | DPM2 Karras | KDPM2Discrete, Karras |
| `flow_euler` | Flow Euler | FlowMatchEulerDiscrete (Z-Image's own config, incl. shift) |

## 6. Prompts

Order: validate braces → choose alternatives per image → weighted embeddings → pipeline.

- **Dynamic** `a man with {white | black} hair`: one brace level; ≥ 2 non-empty, trimmed
  alternatives; several groups allowed; nested, empty or unmatched braces are errors; works in
  positive and negative prompts. Choices use a PRNG seeded from each image's own seed (XOR a
  fixed salt), never the diffusion generator, so they're reproducible per image **(owner:
  images in a fixed-seed job pick independently)**.
- **Weighted** `(white hair:1.2)`: only explicit numeric weights are syntax; other parentheses
  are literal; `\(`/`\)` escape. Implemented in `src/prompting.py` (A1111 "original" emphasis:
  scale token embeddings, restore each chunk's mean); unweighted prompts match diffusers'
  own encoding. Long prompts use 75-token chunks; a batch with different prompts is padded to
  a common length; identical prompts are encoded once. SDXL uses both encoders' penultimate
  states + pooled output; an empty SDXL negative becomes zeros (diffusers behaviour).
- **Z-Image**: its Qwen3 LLM encoder has no weight syntax, so weights are stripped at enqueue
  (`(red:1.2)` → `red`, logged once per job); dynamic alternatives work as usual. The pipeline
  encodes the plain prompts itself (chat template).
- A negative prompt is ignored without CFG (SD/SDXL: CFG ≤ 1; Z-Image: CFG 0); enqueue logs a note.

## 7. Requests, seeds, inputs, outputs

- Seeds: −1 → a unique random seed per image, resolved at enqueue; fixed seed `s` → `s, s+1, …`.
  One generator per image, so an image is identical alone or in a batch.
- Limits (backend-enforced): width/height 256–2048, **rounded to the nearest multiple of 8
  first (owner)** (16 for Z-Image), UI step 64; steps 1–150; CFG 0–30; images 1–10; prompt ≤ 4000 chars; seed −1 or
  0..2³²−1 with no wraparound. Corrections are applied silently and logged.
- **Image influence (owner, 2026-12-24)** replaces strength: 0.1 (almost ignore the image) to 10
  (almost unchanged), default 5, img2img only. Labels: Very low / Low / Balanced / High / Very
  high (every 2 points). A per-architecture curve in `src/influence.py` maps it to the starting
  noise `sigma / (1 + sigma)`, comparable across samplers and models. **(owner, 2026-12-28)** The
  curve is uneven: the range useful for exploring on SDXL (93% to 85% noise) fills 0.5–8, and
  8–10 covers the rest; SD 1.5 and Z-Image follow the same shape, untested. Every requested step
  runs, and every slider position is a distinct setting: SD/SDXL cut the training noise schedule
  off at the wanted level (linspace timesteps, img2img only), Z-Image uses custom sigmas. SD/SDXL
  need ≥ 2 steps (raised and logged). Z-Image reaches any level. Selecting an image switches
  an untouched steps box to the img2img default.
- Input images: EXIF-orient, RGB, resize (LANCZOS) to cover the target, center-crop — never
  stretch. No fit-mode choice.
- Outputs: PNG only, no prompt/parameter metadata, no sidecars. Name
  `20261003_162455_job0007_img01_seed123.png` (collision-safe).

## 8. Backend & performance

- Contract: `load(status)`, `warmup(status)`, `generate(job, output_dir, progress)`; the mock
  and real backends share it and the job loop. Torch/diffusers are imported lazily, only on the
  real path.
- **Batching**: one queued job = one logical result. Use true batches; on CUDA OOM halve the
  micro-batch and retry; remember the size that worked per (mode, width, height) for the
  session. Partial PNGs from a failed job stay on disk but never become the "latest" result.
  Progress via `callback_on_step_end`, e.g. `Batch 1/2 · denoising 14/25`, continuous overall.
- **Mock backend**: no torch/diffusers/network/GPU; same types, seeds, prompts, preprocessing,
  paths; placeholder PNGs showing family/mode/seed (never prompt text); configurable delays, simulated OOM
  and failures.
- **Optimization profiles**: `baseline` (FP16 + SDPA; default until L4 benchmarks decide),
  `compile` (channels_last UNet — or the Z-Image transformer — + `torch.compile(reduce-overhead)`), `compile-max` (+ compiled
  VAE decode, max-autotune). Any failure — at setup or warm-up — falls back to baseline; never
  fatal. New shapes may recompile (logged); no dynamic-shape compile, nightly torch or patched
  model code.
- `PYTORCH_ALLOC_CONF=expandable_segments:True` is set before torch is imported.
- Startup: HTTP server first; the model loads, optimizes and warms up (one batch-1 generation at
  the family default size, no output) in the background; the UI is usable and jobs can queue
  meanwhile.

## 9. Server & HTTP API

Flask + one loader thread + one GPU worker. Backend states: starting, loading, optimizing,
warming, ready, error. A job dequeued before readiness shows as `waiting_for_model`. Bounded
queue of 15 pending jobs (429 when full). A fatal load error fails waiting/pending jobs, rejects
new ones (503) and leaves the UI up for diagnosis.

| Endpoint | Behaviour |
|---|---|
| `GET /` | the UI |
| `GET /api/config` | family, model name, family defaults, samplers, influence labels, few-steps limit |
| `GET /api/status` | backend state/message/error, queue length, current job (id, status, message, progress), latest completed job (id, outputs, seeds, prompts), inputs/outputs mtimes, log lines after `?log_after=N` |
| `GET /api/inputs`, `/api/outputs` | newest-first filenames |
| `GET /inputs/<name>`, `/outputs/<name>` | file (confined to the directory) |
| `POST /api/upload` | multipart image, validated by Pillow, collision-safe name |
| `POST /api/reuse-output` | copy an output PNG's bytes into `inputs/` |
| `POST /api/queue` | enqueue (seeds/prompts resolved now) → `{job_id, seeds}`; 400 / 429 / 503 |
| `DELETE /api/queue` | drop pending jobs; never the active one |
| `DELETE /api/clear-all` | 409 if a job is active or queued; else overwrite-then-unlink files in `inputs/` and `outputs/` (best effort — can't defeat SSD wear levelling, snapshots or cloud copies) |

## 10. UI

One self-contained `index.html` (inline CSS/JS, no build step) in the `videomodeltests` style:
dark 520px card, status pill (Loading/Optimizing/Warming/Ready/Generating/Error/Offline), ~1 s
polling, relative URLs (proxy-safe), `textContent` only for user/server strings.

Sections: input image (None = text-to-image by default, upload, thumbnail, remembered for the
session); positive and negative prompts with a syntax hint; knobs (width, height, steps, CFG,
sampler, seed + randomize, images, and for img2img the influence slider + number (§7)); Generate (usable while loading)
with queue count and Clear queue; latest result (one large image that opens the PNG,
horizontal thumbnail strip, seed + resolved prompt); progress bar; generation log (server lines,
last ~100); previous outputs (**(owner)** a scrolling band of all output thumbnails, newest first — click to preview, reuse as input); danger
zone (confirm, then clear all).

## 11. CLI

`python -m src.cli`: exit codes 0 ok / 1 runtime failure / 2 usage. `--model-family` is
required (no auto); real mode needs an existing `.safetensors` `--model`; `--mock` works
everywhere without torch.
- `doctor [--mock] [--compile-check]`: Python, torch, CUDA, GPU/VRAM (warn if not L4 or T4), FP16 CUDA
  tensor, SDPA, channels_last, torch.compile (+ smoke test), diffusers/transformers/accelerate/
  safetensors, allocator setting, family and checkpoint. Fails only on what the command needs.
- `generate`: unset knobs from family defaults; output paths on stdout, progress on stderr.
- `serve [--host --port --inputs-dir --outputs-dir]`.
- `benchmark [--profiles baseline,compile] [--no-functional]` (§13).

## 12. Colab notebook

**(owner)** A minimal, shareable orchestrator — it clones this public repo and never contains a
second implementation of anything. Four form cells (+ one optional), plain Python, no magics:
1. **Settings** — `MODEL_FAMILY`, `MODEL_URL`, optional `HF_TOKEN` / `CIVITAI_TOKEN`, `PORT`.
2. **Install** — clone to `/content/sdmodeltester` (or `git pull` when rerun), install both
   requirement files on top of Colab's torch, run `doctor` (stop on failure).
3. **Download** — Hugging Face file links via `hf_hub_download`; Civitai version links
   (`?modelVersionId=` or `/api/download/models/<id>`) with the token as `?token=`; stream to a
   `.part` file; the result must be a full-size `.safetensors` file with a valid header. For Z-Image, `doctor --model`
   then checks the weight format.
   Tokens: the value typed in the notebook, else the Colab Secret of the same name; never
   printed, and errors never echo URLs.
4. **Start the UI** — `serve` in the background, UI embedded with
   `serve_kernel_port_as_iframe`; rerunning restarts it.
5. **(owner) Optional: UI in its own tab** — prints the `google.colab.kernel.proxyPort` link,
   with its limitations stated in markdown (notebook must stay open; same browser/account; not
   shareable; needs third-party cookies for `[*.]colab.dev`; Colab may change it).

Both views need third-party cookies allowed for Colab's proxy domains; the intro says so.

**(owner)** The notebook is quiet and "deaf" to the UI: one ✓ line per cell, details only on
failure, no prompts or server log (that goes to `server.log`; the UI shows progress and errors).
Helpers live in `notebooks/colab_utils.py`; neither imports `src/`. No tunnels; Colab's resource
policies apply.

## 13. Verification

- **Local (no GPU)**: `pytest` passes without torch/diffusers. Optional layers: the real backend
  on CPU with tiny random pipelines (`--group inference-cpu`), and browser tests of the UI
  (`--group ui`). GPU-only tests carry `@pytest.mark.gpu` and are excluded by default.
- **L4 (`benchmark`)**: per profile — cold load, compile/warm-up, warm single ×3, batch 5/10,
  a new resolution, img2img, peak VRAM, OOM limits. Functional matrix (first profile): txt2img
  and img2img ×1/×10, all of the family's samplers, seed −1, reproducible fixed seeds, batch
  invariance, weighted (not for Z-Image), dynamic and combined prompts, non-square, no reload between jobs; every image is
  checked for black output. Report `compat/benchmark-<family>-<date>.md` + contact sheet for a
  human quality check. Default profile = fastest warm single image that stayed compiled and
  beats baseline by ≥ 5%; no arbitrary seconds-per-image target.
- **V1 is done when**: the local suite passes; mock `serve` covers every UI flow; the UI works
  during warm-up; real SD1.5 and SDXL checkpoints run txt2img + img2img on an L4 without
  reloading; 10-image jobs batch and fall back on OOM; seeds, weights, dynamic prompts and all
  six samplers work for both families; inputs are never distorted; the viewer, previous-outputs
  and clear-queue/clear-all behave as above; PNGs carry no generation metadata; safety checker
  and watermark are off; the notebook never reinstalls torch and exposes the UI only through
  the built-in proxy; optional acceleration falls back safely; a known-good snapshot and
  benchmark results are committed.

## 14. Security & logging

No app auth (personal tool behind Colab's proxy). Enforce: `secure_filename`, no arbitrary
paths over HTTP, names resolved only inside `inputs/`/`outputs/`, upload type checks, model path
only at startup, tokens never sent to the browser or logged. The server log records state
changes, jobs (settings, seeds), OOM fallbacks, saved files and errors with tracebacks in the terminal.
Resolved prompts appear only in the browser's log, never in the terminal or `server.log`.

## 15. Later (V2 candidates)

GGUF or Diffusers-folder backends, per-model profiles from Civitai metadata, LoRA, ControlNet,
inpainting, model switching, nested dynamic prompts, history/metadata opt-in, Docker/RunPod,
tunnels, a full-tab Colab proxy once Google stabilizes one. Public interfaces (request fields,
sampler IDs, CLI flags, HTTP JSON) stay independent of Diffusers so backends can change.

## 16. References

Diffusers: single-file loading, `torch2.0` optimization, fp16 acceleration, batched inference,
schedulers (incl. the A1111 mapping), weighted prompts, callbacks, pipeline `from_pipe`, SDXL
watermark — https://huggingface.co/docs/diffusers · PyTorch CUDA allocator —
https://docs.pytorch.org/docs/stable/notes/cuda · Colab runtime versions and FAQ —
https://research.google.com/colaboratory/faq.html · Colab kernel-port helpers —
https://github.com/googlecolab/colabtools/blob/main/google/colab/output/_util.py · HF Hub
downloads — https://huggingface.co/docs/huggingface_hub/guides/download · Civitai downloads —
https://github.com/civitai/civitai-developer-docs · NVIDIA L4 —
https://www.nvidia.com/en-us/data-center/l4/
