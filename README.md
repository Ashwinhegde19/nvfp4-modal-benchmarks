# Modal NVFP4 Benchmarks

Benchmarking **NVIDIA NVFP4** quantized models on [Modal](https://modal.com) serverless GPUs using vLLM.

## Goal

Compare real-world throughput, cold-start, and cost of new NVFP4 quantized models on serverless infrastructure vs local hardware claims.

## First Experiment

Model: `nvidia/Qwen3.6-27B-NVFP4` via `--quantization modelopt` in vLLM.

Hardware: A100 80GB on Modal.

## Prerequisites

- Modal account + CLI (`pip install modal && modal setup`)
- HuggingFace token (for gated models): `modal secret create hf-token HF_TOKEN=...`
- Storage volume: `modal volume create nvfp4-cache`

## Usage

```bash
git clone <this-repo>
cd modal-nvfp4-benchmarks
cp configs/qwen3_27b_nvfp4.yaml configs/local.yaml  # edit if needed
modal run modal_app.py --gpu "A100:80gb"
```

Edit `configs/qwen3_27b_nvfp4.yaml` to change prompts, `max_model_len`, or `max_tokens`.

## Results

See `benchmarks/results_a100.md`.

## Repo Structure

```
├── README.md
├── pyproject.toml
├── requirements.txt
├── modal_app.py
├── configs/
│   └── qwen3_27b_nvfp4.yaml
├── benchmarks/
│   └── results_a100.md
├── scripts/
│   └── run_bench.sh
└── .gitignore
```

## Learnings

- NVFP4 loads cleanly with `quantization="modelopt"` in vLLM nightly.
- Cold starts are dominated by model download on first run; Modal volume cache eliminates this on subsequent runs.
- Single A100 80GB can serve this model at reasonable throughput for inference experiments.
- Cost is controllable for short benchmark runs (~$2.50/hr for A100).

## Next Steps

- GLM-5.2-NVFP4 (MoE, needs tensor parallelism)
- H100 comparison
- TTFT measurement via `Benchmark` in vLLM
- Cost per 1M tokens vs cloud providers

## License

MIT
