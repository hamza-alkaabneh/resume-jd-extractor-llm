# Resume & Job Description Extractor

**Course:** Special Topics in Data Science — Building LLM Systems: From Models to Production

## Overview
This project builds an LLM pipeline for technical recruiters to extract structured candidate qualifications from anonymized resumes, verify mandatory Job Description constraints, and refuse out-of-scope or sensitive queries.

- **Corpus:** 60 anonymized resumes (`CV_01`–`CV_60`) and 15 technical job descriptions (`JD_01`–`JD_15`) in `data/cpt/`, plus 340 verified QA and refusal pairs in `data/sft_pairs.jsonl`.
- **Evaluation Benchmark:** 30 held-out test questions covering easy, medium, hard, and refusal cases (`eval/seed_test_set.md` and `tests/test_questions.csv`).

## Setup
```bash
pip install torch transformers pyyaml matplotlib pandas huggingface_hub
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
3. Run the scoring script:
```bash
python score.py
```

See `SCOREBOARD.md` and `results/phase2/` for full metrics, error breakdowns, and loss curves.

## Repository Structure
- `config.yaml` — Training and decoding configuration
- `train_cpt.py` — Phase 2 Stage 1: Continued pretraining
- `train_sft.py` — Phase 2 Stage 2: Supervised fine-tuning (answer-only loss)
- `score.py` — Evaluation and scoreboard script
- `SCOREBOARD.md` — Model comparison scoreboard
- `data/` — Raw CSV sources, `cpt/` domain corpus, `samples/`, and `sft_pairs.jsonl`
- `eval/seed_test_set.md` & `tests/test_questions.csv` — 30-question held-out benchmark
- `results/phase2/` — Phase 2 loss curves, metrics JSONs, and per-model result CSVs
- `docs/` — Phase 1 project proposal and data card