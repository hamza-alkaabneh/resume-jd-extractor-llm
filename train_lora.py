import argparse
import json
import math
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import HfApi
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)

from src.data_utils import build_messages, load_config, load_sft_splits


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ChatSFTDataset(Dataset):
    def __init__(self, rows, tokenizer, system_prompt, max_length=1024):
        self.items = []
        for row in rows:
            prompt_msgs = build_messages(row["question"], system_prompt)
            full_msgs = build_messages(row["question"], system_prompt, answer=row["answer"])

            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

            if full_ids[: len(prompt_ids)] != prompt_ids:
                ans_ids = tokenizer(
                    row["answer"] + tokenizer.eos_token, add_special_tokens=False
                )["input_ids"]
                full_ids = prompt_ids + ans_ids

            input_ids = full_ids[:max_length]
            labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids) :])[:max_length]

            self.items.append({
                "input_ids": input_ids,
                "labels": labels,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_collate_fn(pad_token_id):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
            total_loss += out.loss.item()
    model.train()
    return total_loss / max(1, len(loader))


def get_dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += os.path.getsize(os.path.join(root, fname))
    return round(total / (1024 ** 2), 2)


def push_adapter_to_hub(save_dir, repo_id, metrics, base_model, method_label):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN not set; skipping Hugging Face upload.")
        return

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)

    readme = f"""---
base_model: {base_model}
library_name: peft
language:
- en
tags:
- lora
- {method_label.lower()}
- resume-extraction
---

# {repo_id}

{method_label} adapter fine-tuned on `{base_model}` for the Resume & Job Description Extractor project (Phase 3).

- **Method:** {method_label} (`r={metrics['lora_r']}`, `lora_alpha={metrics['lora_alpha']}`, `lora_dropout={metrics['lora_dropout']}`)
- **Train / Val Split:** {metrics['train_pairs']} / {metrics['val_pairs']} SFT pairs (assistant-only loss, `max_length={metrics['max_length']}`)
- **Trainable Parameters:** {metrics['trainable_params']:,} ({metrics['trainable_pct']}%)
- **Best Validation Loss:** {metrics['best_val_loss']} (step {metrics['best_step']})
- **Peak GPU Memory:** {metrics['peak_gpu_memory_gb']} GB
- **Training Time:** {metrics['training_time_sec']} s
- **Adapter Size on Disk:** {metrics['adapter_size_mb']} MB
"""
    with open(os.path.join(save_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)

    api.upload_folder(
        folder_path=save_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload {method_label} best validation adapter",
    )
    print(f"Uploaded adapter to https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Train Phase 3 LoRA (16-bit) or QLoRA (4-bit).")
    parser.add_argument("--use-4bit", action="store_true", help="Load base model in 4-bit NF4 (QLoRA)")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--push-to-hub", action="store_true", help="Push best adapter to private HF org")
    args = parser.parse_args()

    cfg = load_config()
    p3 = cfg["phase3"]
    seed = p3["seed"]
    set_seed(seed)

    method = "qlora" if args.use_4bit else "lora"
    method_label = "QLoRA" if args.use_4bit else "LoRA"
    tag = f"{method}_smoke" if args.max_steps else method
    save_dir = os.path.join("checkpoints", f"resume-{tag}")
    out_dir = os.path.join("results", "phase3")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    base_model = p3["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.use_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb,
            device_map={"": 0},
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=torch.float16,
            device_map={"": 0},
        )
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=p3["lora_r"],
        lora_alpha=p3["lora_alpha"],
        lora_dropout=p3["lora_dropout"],
        target_modules=p3["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    model.print_trainable_parameters()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(100.0 * trainable_params / all_params, 4)

    train_rows, val_rows = load_sft_splits(seed=seed)
    train_ds = ChatSFTDataset(train_rows, tokenizer, p3["system_prompt"], p3["max_length"])
    val_ds = ChatSFTDataset(val_rows, tokenizer, p3["system_prompt"], p3["max_length"])

    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=p3["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=p3["per_device_train_batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )

    grad_accum = p3["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    planned_steps = steps_per_epoch * p3["num_train_epochs"]
    total_steps = min(planned_steps, args.max_steps) if args.max_steps else planned_steps
    warmup_steps = max(1, int(total_steps * p3["warmup_ratio"]))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=p3["learning_rate"],
        weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    init_val_loss = evaluate(model, val_loader, device)
    print(
        f"[{tag.upper()}] Train: {len(train_rows)} | Val: {len(val_rows)} | "
        f"Total steps: {total_steps} | Warmup: {warmup_steps} | Init Val Loss: {init_val_loss:.4f}"
    )

    best_val_loss = init_val_loss
    best_step = 0
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    train_history = []
    val_history = [{"step": 0, "loss": round(init_val_loss, 4)}]
    global_step = 0

    if device == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    model.train()
    stop_early = False
    for epoch in range(1, p3["num_train_epochs"] + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_count = 0
        num_batches = len(train_loader)

        for step_idx, batch in enumerate(train_loader, start=1):
            remaining = num_batches - step_idx + 1
            if accum_count == 0:
                window_size = min(grad_accum, remaining)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                loss = out.loss / window_size

            scaler.scale(loss).backward()
            accum_loss += out.loss.item()
            accum_count += 1

            if accum_count == window_size:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_train_loss = accum_loss / window_size
                train_history.append({"step": global_step, "loss": round(step_train_loss, 4)})
                accum_loss = 0.0
                accum_count = 0

                if global_step % p3["eval_steps"] == 0 or global_step == total_steps:
                    v_loss = evaluate(model, val_loader, device)
                    val_history.append({"step": global_step, "loss": round(v_loss, 4)})
                    print(
                        f"Epoch {epoch} | Step {global_step}/{total_steps} | "
                        f"Train Loss: {step_train_loss:.4f} | Val Loss: {v_loss:.4f}"
                    )
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_step = global_step
                        model.save_pretrained(save_dir)
                        tokenizer.save_pretrained(save_dir)

                if global_step >= total_steps:
                    stop_early = True
                    break

        if stop_early:
            break

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device == "cuda" else 0.0
    adapter_mb = get_dir_size_mb(save_dir)

    metrics = {
        "method": method_label,
        "tag": tag,
        "base_model": base_model,
        "use_4bit": args.use_4bit,
        "seed": seed,
        "lora_r": p3["lora_r"],
        "lora_alpha": p3["lora_alpha"],
        "lora_dropout": p3["lora_dropout"],
        "max_length": p3["max_length"],
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "total_steps": global_step,
        "trainable_params": trainable_params,
        "all_params": all_params,
        "trainable_pct": trainable_pct,
        "peak_gpu_memory_gb": peak_gb,
        "training_time_sec": elapsed_sec,
        "adapter_size_mb": adapter_mb,
        "best_val_loss": round(best_val_loss, 4),
        "best_step": best_step,
        "train_history": train_history,
        "val_history": val_history,
    }

    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(7, 4))
    plt.plot([x["step"] for x in train_history], [x["loss"] for x in train_history], label="Train Loss")
    plt.plot([x["step"] for x in val_history], [x["loss"] for x in val_history], marker="o", label="Val Loss")
    plt.axvline(best_step, color="gray", linestyle="--", label=f"Best Val (step {best_step})")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Answer-Only Loss")
    plt.title(f"Phase 3 {method_label} Loss Curve (SmolLM2-1.7B-Instruct)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{tag}_loss_curve.png"), dpi=150)
    plt.close()

    print(
        f"\n[{tag.upper()} COMPLETE] Best Val Loss: {metrics['best_val_loss']} (step {best_step}) | "
        f"Peak VRAM: {peak_gb} GB | Time: {elapsed_sec}s | Adapter Size: {adapter_mb} MB"
    )

    if args.push_to_hub and not args.max_steps:
        repo_id = p3["qlora_repo"] if args.use_4bit else p3["lora_repo"]
        push_adapter_to_hub(save_dir, repo_id, metrics, base_model, method_label)


if __name__ == "__main__":
    main()