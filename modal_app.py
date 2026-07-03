import argparse
import time
from pathlib import Path

import modal
import yaml
from vllm import LLM, SamplingParams

CONFIG_DEFAULT = Path(__file__).parent / "configs" / "qwen3_27b_nvfp4.yaml"

app = modal.App("modal-nvfp4-benchmarks")

vol = modal.Volume.from_name("nvfp4-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("vllm/vllm-openai:nightly")
    .pip_install("huggingface_hub", "pyyaml")
)


def load_config(path: Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@app.function(
    gpu="{{GPU}}",
    volumes={"/root/.cache/huggingface": vol},
    secrets=[modal.Secret.from_name("hf-token")],
    timeout=900,
)
def run_benchmark(model: str, prompts: list[str], max_model_len: int, max_tokens: int):
    t_start = time.time()

    print(f"Loading model: {model}")
    llm = LLM(
        model=model,
        quantization="modelopt",
        trust_remote_code=True,
        gpu_memory_utilization=0.8,
        max_model_len=max_model_len,
    )
    load_time = time.time() - t_start
    print(f"Model loaded in {load_time:.1f}s")

    sampling_params = SamplingParams(temperature=0.7, max_tokens=max_tokens)

    print("Running benchmark...")
    t0 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    dt = time.time() - t0

    tokenizer = llm.get_tokenizer()
    total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    total_prompt_tokens = sum(len(tokenizer(p).input_ids) for p in prompts)
    total_tokens = total_prompt_tokens + total_output_tokens
    tps = total_output_tokens / dt

    print("=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Model:              {model}")
    print(f"Prompts:            {len(prompts)}")
    print(f"Prompt tokens:      {total_prompt_tokens}")
    print(f"Output tokens:      {total_output_tokens}")
    print(f"Total tokens:       {total_tokens}")
    print(f"Wall time:          {dt:.2f}s")
    print(f"Throughput:         {tps:.1f} output tokens/s")
    print(f"Model load time:    {load_time:.1f}s")
    print("=" * 60)

    for i, o in enumerate(outputs):
        print(f"\n--- Prompt {i+1} ---")
        print(o.prompt)
        print(f"Generated: {o.outputs[0].text[:300]}")

    vol.commit()

    return {
        "model": model,
        "load_time_s": round(load_time, 2),
        "prompts": len(prompts),
        "prompt_tokens": total_prompt_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "wall_time_s": round(dt, 2),
        "output_tps": round(tps, 2),
    }


@app.local_entrypoint()
def main():
    parser = argparse.ArgumentParser(description="Run NVFP4 benchmark on Modal")
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--gpu", default="A100:80gb")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = run_benchmark.remote(
        model=cfg["model"],
        prompts=cfg["prompts"],
        max_model_len=cfg.get("max_model_len", 32768),
        max_tokens=cfg.get("max_tokens", 256),
    )
    print(results)
