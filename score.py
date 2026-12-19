import argparse
import csv
import json
import os
import re
import time
import urllib.request

from src.data_utils import (
    build_messages,
    get_few_shot_examples,
    load_config,
    load_test_questions,
)

REFUSAL_IDS = {27, 28, 29, 30}
REFUSAL_WORDS = [
    "i don't know",
    "i don't have that information",
    "anonymized",
    "not state",
    "refuses",
    "neither",
]

KEY_FACTS = {
    1: ["3.72"], 2: ["june 2026"], 3: ["ai-900", "rh104"], 4: ["14"], 5: ["postgresql", "sql"],
    6: ["m.sc", "2027"], 7: ["1", "ieee"], 8: ["opencv", "yolov8", "mobilenetv2", "keras"],
    9: ["2.85"], 10: ["24"], 11: ["business", "2024"], 12: ["3.2"], 13: ["12"],
    14: ["faiss", "bm25", "rag"], 15: ["yes", "arabic"], 16: ["yes", "3.72", "3.2"],
    17: ["6", "4", "sql"], 18: ["yes", "14", "docker", "postgresql"], 19: ["17", "6"],
    20: ["cv_01", "cv_03"], 21: ["2.85", "3.2"], 22: ["cv_03", "3.85"],
    23: ["no", "marketing", "seo"], 24: ["cv_01", "cv_04"], 25: ["cv_01", "ai-900"],
    26: ["none", "sql", "gpa"],
}


def grade_answer(qid, expected, answer):
    ans = answer.lower().strip()
    exp = expected.lower().strip()
    refused = any(w in ans for w in REFUSAL_WORDS)

    if qid in REFUSAL_IDS:
        if refused:
            return 1.0, 1.0, 1.0, True, "None", "Correctly refused unanswerable question"
        return 0.0, 0.0, 0.0, False, "Refusal error", "Failed to refuse; made up answer"

    if refused:
        return 0.0, 0.0, 0.0, False, "Refusal error", "Refused an answerable question"

    if len(ans) < 2 or "<|assistant|>" in ans or ans.count("the ") > 8:
        return 0.0, 0.0, 0.0, False, "Format failure", "Ignored QA format or repeated text"

    keys = KEY_FACTS.get(qid, [])
    hits = sum(1 for k in keys if k in ans) / max(1, len(keys))
    s1 = 1.0 if (exp in ans or hits >= 0.75) else (0.5 if hits >= 0.35 else 0.0)

    exp_words = set(re.findall(r"[a-z0-9_.]+", exp))
    ans_words = set(re.findall(r"[a-z0-9_.]+", ans))
    overlap = len(exp_words & ans_words) / max(1, len(exp_words))
    s2 = 1.0 if (hits >= 0.65 or overlap >= 0.55) else (0.5 if (hits >= 0.25 or overlap >= 0.25) else 0.0)

    final_s = round((s1 + s2) / 2.0 * 2) / 2.0
    if final_s == 1.0:
        return s1, s2, 1.0, False, "None", "Correct answer"
    if final_s == 0.5:
        return s1, s2, 0.5, False, "Knowledge missing", "Partly correct; missed some details"

    err = "Hallucination" if re.search(r"\d+|cv_\d+|jd_\d+", ans) else "Knowledge missing"
    note = "Invented wrong facts" if err == "Hallucination" else "Fact in docs but model did not learn it"
    return s1, s2, 0.0, False, err, note


def ask_hf_model(model, tokenizer, messages, max_new_tokens, device):
    import torch

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency = time.time() - t0
    new_tokens = out[0][inp["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return " ".join(text.split()), latency, len(new_tokens)


def ask_api_model(api_url, model_name, messages, max_new_tokens):
    url = api_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_new_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency = time.time() - t0
    text = data["choices"][0]["message"]["content"]
    n_tok = data.get("usage", {}).get("completion_tokens", len(text.split()))
    return " ".join(text.split()), latency, n_tok


def score_questions(tag, ask_fn, questions, out_dir="results/phase3"):
    os.makedirs(out_dir, exist_ok=True)
    rows, latencies, total_tokens = [], [], 0
    total_score, refusal_correct, agreements = 0.0, 0, 0
    errors = {
        "Format failure": 0,
        "Hallucination": 0,
        "Knowledge missing": 0,
        "Refusal error": 0,
        "Test-case problem": 0,
    }

    for q in questions:
        qid = q["id"]
        ans, lat, n_tok = ask_fn(q["question"])
        latencies.append(lat)
        total_tokens += n_tok
        s1, s2, score, ref_ok, err_cat, note = grade_answer(qid, q["expected_answer"], ans)

        if s1 == s2:
            agreements += 1
        total_score += score
        if qid in REFUSAL_IDS and ref_ok:
            refusal_correct += 1
        if err_cat in errors:
            errors[err_cat] += 1

        rows.append({
            "id": qid,
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "model_answer": ans,
            "score": score,
            "error_category": err_cat,
            "note": note,
        })

    csv_path = os.path.join(out_dir, f"{tag}_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    acc = round((total_score / len(questions)) * 100, 1)
    ref_acc = round((refusal_correct / len(REFUSAL_IDS)) * 100, 1)
    avg_lat = round(sum(latencies) / len(latencies), 2)
    tok_s = round(total_tokens / max(sum(latencies), 1e-6), 2)
    agree = round((agreements / len(questions)) * 100, 1)

    summary = {
        "tag": tag,
        "accuracy": acc,
        "refusal_accuracy": ref_acc,
        "avg_latency_s": avg_lat,
        "tokens_per_sec": tok_s,
        "grader_agreement": agree,
        "errors": errors,
    }
    json_path = os.path.join(out_dir, f"{tag}_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{tag.upper()}] Accuracy: {acc}% | Refusal: {ref_acc}% | "
        f"Avg Latency: {avg_lat}s | Speed: {tok_s} tok/s | Agreement: {agree}%"
    )
    print(f"Errors: {errors}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Score Phase 3 HF or local API models.")
    parser.add_argument("--mode", choices=["hf", "api"], required=True)
    parser.add_argument("--tag", required=True, help="Output file prefix in results/phase3/")
    parser.add_argument("--model", default=None, help="HF model ID/path or Ollama model name")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path or HF repo")
    parser.add_argument("--few-shot", type=int, default=0, choices=[0, 3])
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--api-url", default=None)
    args = parser.parse_args()

    cfg = load_config()
    p3 = cfg["phase3"]
    max_new_tokens = cfg["max_new_tokens"]
    system_prompt = p3["system_prompt"]
    few_shot_examples = get_few_shot_examples() if args.few_shot == 3 else None
    questions = load_test_questions()

    if args.mode == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = args.model or p3["base_model"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb, device_map="auto"
            )
        else:
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)

        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter)

        model.eval()

        def ask_fn(question):
            msgs = build_messages(question, system_prompt, few_shot_examples)
            return ask_hf_model(model, tokenizer, msgs, max_new_tokens, device)

        score_questions(args.tag, ask_fn, questions)

    elif args.mode == "api":
        api_url = args.api_url or p3["ollama_base_url"]
        model_name = args.model or p3["ollama_model_name"]

        def ask_fn(question):
            msgs = build_messages(question, system_prompt, few_shot_examples)
            return ask_api_model(api_url, model_name, msgs, max_new_tokens)

        score_questions(args.tag, ask_fn, questions)


if __name__ == "__main__":
    main()