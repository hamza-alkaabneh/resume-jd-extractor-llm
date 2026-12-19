# Project Scoreboard ? Resume & JD Extractor LLM

**Test Set:** 30 fixed domain questions (`tests/test_questions.csv`) | **Decoding:** Greedy (`temperature = 0`, `max_new_tokens = 64`)

## Cumulative Scoreboard (Phases 2 & 3)

| Phase | Model | Method | Accuracy | Refusal Accuracy | Peak GPU Memory | Training Time | Avg. Latency / Speed |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 2 | `gpt2` (124M), base | No training | 0.0% | 0.0% | not recorded | not recorded | 0.84 s |
| 2 | `gpt2` (124M) + CPT | Full fine-tuning | 0.0% | 0.0% | not recorded | not recorded | 0.70 s |
| 2 | `gpt2` (124M) + CPT + SFT | Full fine-tuning | 21.7% | 75.0% | not recorded | not recorded | 0.74 s |
| 3 | `SmolLM2-1.7B-Instruct`, zero-shot | No training | 15.0% | 0.0% | ? | ? | 1.25 s (37.85 tok/s, T4) |
| 3 | `SmolLM2-1.7B-Instruct`, 3-shot prompt | No training | 13.3% | 0.0% | ? | ? | 1.40 s (37.15 tok/s, T4) |
| 3 | `SmolLM2-1.7B-Instruct` + SFT | LoRA (16-bit base) | **76.7%** | **75.0%** | 4.57 GB | 500.26 s | 2.05 s (16.54 tok/s, T4) |
| 3 | `SmolLM2-1.7B-Instruct` + SFT | QLoRA (4-bit NF4 base) | 73.3% | **75.0%** | **2.93 GB** | 688.01 s | 2.91 s (11.31 tok/s, T4) |
| 3 | `SmolLM2-1.7B-Instruct` + SFT | QLoRA with Unsloth | 73.3% | **75.0%** | 3.61 GB | **320.63 s** (2.15?) | 2.91 s (11.25 tok/s, T4) |
| 3 | Merged 16-bit (from LoRA) | Merged FP16 (verification) | **76.7%** | **75.0%** | ? | ? | **0.87 s (38.83 tok/s, T4)** |
| 3 | Best model, `Q4_K_M` GGUF on laptop | Local deployment (Ollama CPU) | **76.7%** | 50.0% | 1.5 GB RAM (CPU) | ? | 5.39 s (6.66 tok/s, CPU) |

### Published Hugging Face Artifacts (`hamza-university-projects`)
- **16-bit LoRA Adapter:** https://huggingface.co/hamza-university-projects/resume-lora
- **4-bit QLoRA Adapter:** https://huggingface.co/hamza-university-projects/resume-qlora
- **Quantized GGUF (`Q4_K_M`, 1.01 GB):** https://huggingface.co/hamza-university-projects/resume-gguf
