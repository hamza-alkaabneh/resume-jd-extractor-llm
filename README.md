# Resume & Job Description Extractor

**Course:** Special Topics in Data Science — Building LLM Systems: From Models to Production

## Overview
This project builds an LLM pipeline for technical recruiters to extract structured candidate qualifications from anonymized resumes, verify mandatory Job Description constraints, and refuse out-of-scope or sensitive queries.

- **Corpus:** 60 anonymized resumes (`CV_01`–`CV_60`) and 15 technical job descriptions (`JD_01`–`JD_15`) in `data/cpt/`, plus 340 verified QA and refusal pairs in `data/sft_pairs.jsonl` (expanded into 536 training and 76 validation rows for Phase 3).
- **Evaluation Benchmark:** 30 held-out test questions covering easy, medium, hard, and refusal cases (`eval/seed_test_set.md` and `tests/test_questions.csv`).

## Setup
```bash
# Core / Phase 2 dependencies
pip install torch transformers pyyaml matplotlib pandas huggingface_hub

# Additional Phase 3 dependencies (LoRA, QLoRA, Unsloth)
pip install peft bitsandbytes accelerate
# Optional for Part B (GPU): pip install unsloth
```

## Phase 2: Continued Pretraining & Supervised Fine-Tuning (`gpt2`)
Trained weights are hosted privately on Hugging Face (with `read` access granted to `a-mustafa`):
- **CPT Model:** https://huggingface.co/hamza-university-projects/resume-cpt
- **SFT Model:** https://huggingface.co/hamza-university-projects/resume-sft

### Reproduce Training
```bash
python train_cpt.py
python train_sft.py
```

### Reproduce Evaluation
1. Authenticate with a Hugging Face token that has read access (`HF_TOKEN`).
2. Download the private Phase 2 checkpoints:
```bash
huggingface-cli download hamza-university-projects/resume-cpt --local-dir checkpoints/gpt2-cpt
huggingface-cli download hamza-university-projects/resume-sft --local-dir checkpoints/gpt2-sft
```
3. Checkout the `phase-2` tag to run the Phase 2 scoring script:
```bash
git checkout phase-2
python score.py
```

See `SCOREBOARD.md` and `results/phase2/` for full metrics, error breakdowns, and loss curves.

## Phase 3: LoRA, QLoRA, Unsloth & Local Deployment (`SmolLM2-1.7B-Instruct`)
Trained adapters and quantized GGUF weights are hosted privately on Hugging Face (with `read` access granted to `a-mustafa`):
- **16-bit LoRA Adapter:** https://huggingface.co/hamza-university-projects/resume-lora
- **4-bit QLoRA Adapter:** https://huggingface.co/hamza-university-projects/resume-qlora
- **Quantized GGUF (`Q4_K_M`, 1.01 GB):** https://huggingface.co/hamza-university-projects/resume-gguf

### Reproduce Training & GGUF Conversion (GPU)
Set `HF_TOKEN` before passing `--push-to-hub` (optional smoke test: add `--max-steps 60` to `train_lora.py`):
```bash
# Part A: 16-bit LoRA and 4-bit QLoRA
python train_lora.py --push-to-hub
python train_lora.py --use-4bit --push-to-hub

# Part B: 4-bit QLoRA with Unsloth
python train_unsloth.py

# Part C: Merge winning 16-bit LoRA adapter and quantize to Q4_K_M GGUF
python merge_and_convert.py --adapter checkpoints/resume-lora --push-to-hub
```

### Reproduce Evaluation (GPU)
```bash
python score.py --mode hf --tag baseline_zeroshot
python score.py --mode hf --tag baseline_3shot --few-shot 3
python score.py --mode hf --tag lora --adapter hamza-university-projects/resume-lora
python score.py --mode hf --tag qlora --adapter hamza-university-projects/resume-qlora --load-in-4bit
python score.py --mode hf --tag unsloth --adapter checkpoints/resume-unsloth --load-in-4bit
python score.py --mode hf --tag merged_16bit --model merged/resume-16bit
```

### Reproduce Local Deployment (Ollama CPU)
1. Install [Ollama](https://ollama.com/download) and download the quantized GGUF into the repository root next to `Modelfile` (keep `Modelfile` in Unix `LF` line endings):
```bash
huggingface-cli download hamza-university-projects/resume-gguf resume-model-Q4_K_M.gguf --local-dir .
```
2. Build and test the local model:
```bash
ollama create resume-model -f Modelfile
ollama run resume-model --verbose "What is Candidate CV_01's cumulative GPA?"
```
3. Score all 30 test questions through Ollama's OpenAI-compatible API:
```bash
python score.py --mode api --tag ollama_q4km --model resume-model --api-url http://localhost:11434/v1
```

See `SCOREBOARD.md` and `results/phase3/` for the cumulative Phase 2–3 scoreboard, loss curves, metrics JSONs, GGUF sizes, and per-model result CSVs.

## Repository Structure
- `config.yaml` — Phase 2 and Phase 3 training and decoding configuration
- `train_cpt.py` — Phase 2 Stage 1: Continued pretraining
- `train_sft.py` — Phase 2 Stage 2: Supervised fine-tuning (answer-only loss)
- `train_lora.py` — Phase 3 Part A: 16-bit LoRA and 4-bit QLoRA (`--use-4bit`) fine-tuning
- `train_unsloth.py` — Phase 3 Part B: Unsloth 4-bit QLoRA fine-tuning
- `merge_and_convert.py` — Phase 3 Part C: 16-bit adapter merge and `Q4_K_M` GGUF conversion
- `Modelfile` — Ollama ChatML prompt template and greedy decoding settings (`LF` line endings)
- `score.py` — Evaluation and scoreboard script (`--mode hf` and `--mode api`)
- `SCOREBOARD.md` — Cumulative Phase 2 and Phase 3 model comparison scoreboard
- `src/` — Shared data preparation and ChatML formatting utilities
- `data/` — Raw CSV sources, `cpt/` domain corpus, `samples/`, and `sft_pairs.jsonl`
- `eval/seed_test_set.md` & `tests/test_questions.csv` — 30-question held-out benchmark
- `results/phase2/` — Phase 2 loss curves, metrics JSONs, and per-model result CSVs
- `results/phase3/` — Phase 3 loss curves, metrics JSONs, GGUF sizes, and per-model result CSVs
- `docs/` — Phase 1 project proposal and data card