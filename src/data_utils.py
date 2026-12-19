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


def load_sft_rows(sft_path="data/sft_pairs.jsonl"):
    with open(sft_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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