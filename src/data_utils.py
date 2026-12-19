import csv
import json
import random
import yaml


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_test_questions(csv_path="tests/test_questions.csv"):
    questions = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            questions.append({
                "id": int(row["id"]),
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "source": row["source"],
                "difficulty": row["difficulty"],
            })
    return questions


def _balance_prompt_phrasing(question, answer, idx):
    """
    Reformat imperative/question phrasing when converting Phase 2 sft_pairs.jsonl
    to Phase 3 messages format so '?' is no longer 100% correlated with refusals.
    All 340 answers remain verbatim and zero test questions are used.
    """
    q = question.strip()
    is_refusal = answer.strip().lower().startswith("i don't know")

    if is_refusal:
        prefix = "What is the personal phone number or home address"
        if q.startswith(prefix):
            if idx % 2 == 0:
                return "Provide the personal phone number or home address" + q[len(prefix):-1] + "."
            return q

        variant = idx // 13
        if variant in (1, 2):
            low = q.lower()
            if "personal contact details" in low:
                return "What are the personal contact details, phone number, or home street address for Candidate CV_01?"
            if "compensation package" in low:
                return "What is the compensation package or salary range listed in JD_02?"
            if "medical conditions" in low:
                return "Are there any medical conditions, health records, or criminal history listed for Candidate CV_03?"
            if "cv_99" in low:
                return "What is in the resume of Candidate CV_99 or the Senior Kubernetes Architect job posting?"
        return q

    if "Extract the structured requirements summary for " in q:
        if idx % 4 != 0:
            body = q.split("Extract the structured requirements summary for ", 1)[1].rstrip(".")
            return f"What are the structured requirements for {body}?"
        return q

    if "Summarize the professional profile of " in q:
        if idx % 4 != 0:
            body = q.split("Summarize the professional profile of ", 1)[1].rstrip(".")
            return f"What is the professional profile of {body}?"
        return q

    # Core factual rows (rows 0..64, 5 prefix variants x 13 items)
    variant = idx // 13
    if variant in (1, 2, 3):
        lead_prefixes = (
            "Based on the project documents, ",
            "From the candidate and job files, ",
            "According to the dataset, ",
        )
        lead = ""
        body = q
        for lp in lead_prefixes:
            if body.startswith(lp):
                lead = lp
                body = body[len(lp):]
                break
        for verb in ("summarize ", "Summarize ", "describe ", "Describe "):
            if body.startswith(verb):
                body = body[len(verb):]
                break
        body = body.rstrip(".")
        if variant == 2:
            return f"{lead}can you tell me {body}?"
        copula = "what are" if body.startswith(("all ", "the mandatory qualifications")) else "what is"
        return f"{lead}{copula} {body}?"

    return q


def load_sft_rows(sft_path="data/sft_pairs.jsonl"):
    rows = []
    with open(sft_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append({
                "question": _balance_prompt_phrasing(item["question"], item["answer"], idx),
                "answer": item["answer"],
            })
    return rows


def get_few_shot_examples(sft_path="data/sft_pairs.jsonl"):
    """Return 3 verified training examples (1 JD, 1 IT CV summary, 1 refusal) with zero test overlap."""
    rows = load_sft_rows(sft_path)
    return [rows[65], rows[230], rows[231]]


def load_sft_splits(sft_path="data/sft_pairs.jsonl", seed=42):
    """
    Leak-free 85/15 split (289 train / 51 val) of the 340 Phase 2 SFT pairs:
      - Core doc summaries (rows 0..64) stay in train so no prefixed duplicates leak to val.
      - 35 unseen external JDs (from rows 66..229) + 8 unseen external CVs (16 rows, summary+refusal)
        go to val. The 3 few-shot rows (65, 230, 231) stay in train.
    """
    rows = load_sft_rows(sft_path)
    core_rows = rows[:65]
    pinned_train = [rows[65], rows[230], rows[231]]

    jd_pool = list(rows[66:230])
    random.Random(seed).shuffle(jd_pool)
    val_jds = jd_pool[:35]
    train_jds = jd_pool[35:]

    cv_groups = [[rows[i], rows[i + 1]] for i in range(232, len(rows), 2)]
    random.Random(seed + 1).shuffle(cv_groups)
    val_cvs = [r for grp in cv_groups[:8] for r in grp]
    train_cvs = [r for grp in cv_groups[8:] for r in grp]

    train_rows = core_rows + pinned_train + train_jds + train_cvs
    val_rows = val_jds + val_cvs
    random.Random(seed + 2).shuffle(train_rows)
    return train_rows, val_rows


def build_messages(question, system_prompt, few_shot_examples=None, answer=None):
    messages = [{"role": "system", "content": system_prompt}]
    if few_shot_examples:
        for ex in few_shot_examples:
            messages.append({"role": "user", "content": ex["question"]})
            messages.append({"role": "assistant", "content": ex["answer"]})
    messages.append({"role": "user", "content": question})
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return messages