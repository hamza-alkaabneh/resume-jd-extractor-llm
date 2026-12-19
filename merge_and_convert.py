import argparse
import json
import os
import shutil
import subprocess

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_utils import load_config


def get_path_size_mb(path):
    if os.path.isfile(path):
        return round(os.path.getsize(path) / (1024 ** 2), 2)
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return round(total / (1024 ** 2), 2)


def run_cmd(cmd, cwd=None):
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser(description="Merge winning LoRA adapter and export Q4_K_M GGUF.")
    parser.add_argument("--adapter", default="checkpoints/resume-lora", help="Winning PEFT adapter dir")
    parser.add_argument("--merged-dir", default="merged/resume-16bit", help="Output dir for merged 16-bit model")
    parser.add_argument("--gguf-dir", default="gguf", help="Output dir for GGUF files")
    parser.add_argument("--llama-cpp-dir", default="/content/llama.cpp", help="Path for llama.cpp clone")
    parser.add_argument("--push-to-hub", action="store_true", help="Upload Q4_K_M GGUF to private HF org")
    args = parser.parse_args()

    cfg = load_config()
    p3 = cfg["phase3"]
    base_model = p3["base_model"]

    os.makedirs(args.merged_dir, exist_ok=True)
    os.makedirs(args.gguf_dir, exist_ok=True)
    os.makedirs("results/phase3", exist_ok=True)

    # 1. Merge LoRA adapter into 16-bit base model
    print(f"Loading base model {base_model} in FP16 and merging adapter {args.adapter}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float16, device_map="cpu")
    model = PeftModel.from_pretrained(base, args.adapter)
    merged = model.merge_and_unload()
    merged.save_pretrained(args.merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.merged_dir)

    merged_size_mb = get_path_size_mb(args.merged_dir)
    print(f"Merged 16-bit model saved to {args.merged_dir} ({merged_size_mb} MB)")

    # 2. Clone llama.cpp and build llama-quantize (CPU build for speed)
    if not os.path.exists(args.llama_cpp_dir):
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", args.llama_cpp_dir])

    quantize_bin = os.path.join(args.llama_cpp_dir, "build", "bin", "llama-quantize")
    if not os.path.exists(quantize_bin):
        run_cmd(["cmake", "-B", "build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"], cwd=args.llama_cpp_dir)
        run_cmd(["cmake", "--build", "build", "--target", "llama-quantize", "-j4"], cwd=args.llama_cpp_dir)

    # 3. Convert merged 16-bit HF model -> F16 GGUF -> Q4_K_M GGUF
    f16_gguf = os.path.abspath(os.path.join(args.gguf_dir, "resume-model-f16.gguf"))
    q4_gguf = os.path.abspath(os.path.join(args.gguf_dir, "resume-model-Q4_K_M.gguf"))

    run_cmd([
        "python3",
        os.path.join(args.llama_cpp_dir, "convert_hf_to_gguf.py"),
        os.path.abspath(args.merged_dir),
        "--outfile",
        f16_gguf,
        "--outtype",
        "f16",
    ])
    run_cmd([quantize_bin, f16_gguf, q4_gguf, "Q4_K_M"])

    f16_size_mb = get_path_size_mb(f16_gguf)
    q4_size_mb = get_path_size_mb(q4_gguf)
    compression = round(f16_size_mb / max(q4_size_mb, 1e-6), 2)

    size_report = {
        "base_model": base_model,
        "source_adapter": args.adapter,
        "merged_16bit_mb": merged_size_mb,
        "gguf_f16_mb": f16_size_mb,
        "gguf_q4_k_m_mb": q4_size_mb,
        "compression_ratio_vs_f16": compression,
    }
    with open("results/phase3/gguf_sizes.json", "w", encoding="utf-8") as f:
        json.dump(size_report, f, indent=2)

    print("\n=== GGUF Export Complete ===")
    print(json.dumps(size_report, indent=2))

    # 4. Push Q4_K_M GGUF + Modelfile + Model Card to private HF org
    if args.push_to_hub:
        token = os.environ.get("HF_TOKEN")
        if not token:
            print("HF_TOKEN not set; skipping Hugging Face upload.")
            return

        repo_id = p3["gguf_repo"]
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

        upload_stage = os.path.join(args.gguf_dir, "hf_upload")
        os.makedirs(upload_stage, exist_ok=True)
        shutil.copy(q4_gguf, os.path.join(upload_stage, "resume-model-Q4_K_M.gguf"))
        if os.path.exists("Modelfile"):
            shutil.copy("Modelfile", os.path.join(upload_stage, "Modelfile"))

        fence = "`" * 3
        readme = (
            f"---\n"
            f"base_model: {base_model}\n"
            f"language:\n"
            f"- en\n"
            f"tags:\n"
            f"- gguf\n"
            f"- q4_k_m\n"
            f"- ollama\n"
            f"- resume-extraction\n"
            f"---\n\n"
            f"# {repo_id}\n\n"
            f"Quantized `Q4_K_M` GGUF export of the merged Phase 3 LoRA model (`{p3['lora_repo']}`) for local CPU inference via Ollama.\n\n"
            f"- **Base Model:** `{base_model}`\n"
            f"- **Merged 16-bit Size:** {merged_size_mb} MB\n"
            f"- **F16 GGUF Size:** {f16_size_mb} MB\n"
            f"- **Q4_K_M GGUF Size:** {q4_size_mb} MB ({compression}x smaller than F16)\n\n"
            f"## Run Locally with Ollama\n"
            f"{fence}bash\n"
            f"huggingface-cli download {repo_id} resume-model-Q4_K_M.gguf Modelfile --local-dir .\n"
            f"ollama create resume-model -f Modelfile\n"
            f"ollama run resume-model --verbose\n"
            f"{fence}\n"
        )
        with open(os.path.join(upload_stage, "README.md"), "w", encoding="utf-8") as f:
            f.write(readme)

        api.upload_folder(
            folder_path=upload_stage,
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload Q4_K_M GGUF model and Ollama Modelfile",
        )
        print(f"Uploaded GGUF to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()