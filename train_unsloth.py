import json
import math
import os
import random
import time

import unsloth  # Must be imported before transformers/peft/torch
from unsloth import FastLanguageModel

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.data_utils import load_config, load_sft_splits
from train_lora import ChatSFTDataset, evaluate, get_dir_size_mb, make_collate_fn


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    cfg = load_config()
    p3 = cfg["phase3"]
    seed = p3["seed"]
    set_seed(seed)

    tag = "unsloth"
    save_dir = os.path.join("checkpoints", "resume-unsloth")
    out_dir = os.path.join("results", "phase3")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    base_model = p3["base_model"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=p3["max_length"],
        dtype=torch.float16,
        load_in_4bit=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=p3["lora_r"],
        target_modules=p3["target_modules"],
        lora_alpha=p3["lora_alpha"],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    model.config.use_cache = False

    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.to(torch.float32)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_pct = round(100.0 * trainable_params / all_params, 4)
    print(f"trainable params: {trainable_params:,} || all params: {all_params:,} || trainable%: {trainable_pct}")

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
    total_steps = steps_per_epoch * p3["num_train_epochs"]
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
        f"[UNSLOTH] Train: {len(train_rows)} | Val: {len(val_rows)} | "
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

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = round(time.perf_counter() - t_start, 2)
    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if device == "cuda" else 0.0
    adapter_mb = get_dir_size_mb(save_dir)

    metrics = {
        "method": "Unsloth QLoRA",
        "tag": tag,
        "base_model": base_model,
        "use_4bit": True,
        "seed": seed,
        "lora_r": p3["lora_r"],
        "lora_alpha": p3["lora_alpha"],
        "lora_dropout": 0.0,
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

    with open(os.path.join(out_dir, "unsloth_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(7, 4))
    plt.plot([x["step"] for x in train_history], [x["loss"] for x in train_history], label="Train Loss")
    plt.plot([x["step"] for x in val_history], [x["loss"] for x in val_history], marker="o", label="Val Loss")
    plt.axvline(best_step, color="gray", linestyle="--", label=f"Best Val (step {best_step})")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Answer-Only Loss")
    plt.title("Phase 3 Unsloth QLoRA Loss Curve (SmolLM2-1.7B-Instruct)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "unsloth_loss_curve.png"), dpi=150)
    plt.close()

    print(
        f"\n[UNSLOTH COMPLETE] Best Val Loss: {metrics['best_val_loss']} (step {best_step}) | "
        f"Peak VRAM: {peak_gb} GB | Time: {elapsed_sec}s | Adapter Size: {adapter_mb} MB"
    )


if __name__ == "__main__":
    main()