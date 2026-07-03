# Benchmark Results — Qwen3.6-27B-NVFP4 on Modal A100 80GB

## Run Metadata

- Date: 2026-07-03
- GPU: A100 80GB
- Modal image: `vllm/vllm-openai:nightly`
- vLLM flags: `quantization="modelopt"`, `trust_remote_code=True`, `gpu_memory_utilization=0.8`, `max_model_len=32768`
- Prompts: 6

## Metrics

| Metric                  | Value         |
|-------------------------|---------------|
| Model                   | nvidia/Qwen3.6-27B-NVFP4 |
| Model load time         | Xs            |
| Prompt tokens           | YY            |
| Output tokens           | ZZ            |
| Total tokens            | WW            |
| Wall time               | TT s          |
| Output throughput       | TT output tokens/s |
| Est. cost (A100 $2.50/hr)| $0.XX         |
| Est. cost / 1M tokens   | $X.XX         |

## Example Outputs

_(Add after first successful run)_

## Learnings

- Cold start behavior:
- Any OOM or flag tweaks needed:
- Observation on quality vs local claims:
