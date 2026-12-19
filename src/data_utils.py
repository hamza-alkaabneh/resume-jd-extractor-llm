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


def _read_raw_sft(sft_path="data/sft_pairs.jsonl"):
    with open(sft_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _format_external_row(item, idx):
    q = item["question"].strip()
    a = item["answer"].strip()
    if a.lower().startswith("i don't know"):
        prefix = "What is the personal phone number or home address"
        if q.startswith(prefix) and idx % 2 == 0:
            q = "Provide the personal phone number or home address" + q[len(prefix):-1] + "."
        return {"question": q, "answer": a}

    if "Extract the structured requirements summary for " in q:
        body = q.split("Extract the structured requirements summary for ", 1)[1].rstrip(".")
        q = f"What are the structured requirements for {body}?"
    elif "Summarize the professional profile of " in q:
        body = q.split("Summarize the professional profile of ", 1)[1].rstrip(".")
        q = f"What is the professional profile of {body}?"
    return {"question": q, "answer": a}


def _decompose_core_groups(raw_rows):
    """
    Build paraphrased atomic QA, cross-entity screening, and refusal groups
    strictly from the 13 core Phase 2 SFT records (rows 0..12) with zero test overlap.
    Each group is (train_pairs, val_pairs) so validation measures unseen phrasings.
    """
    assert len(raw_rows) >= 13, "Expected at least 13 core rows in data/sft_pairs.jsonl"

    # Ground-truth facts verified directly from raw_rows[0..12]
    fact_groups = [
        # --- CV_01 (from rows 0 & 1) ---
        (
            [
                "What degree program and graduation timeline are listed for Candidate CV_01?",
                "Tell me Candidate CV_01's degree and expected graduation month.",
                "When does Candidate CV_01 finish their undergraduate degree?",
            ],
            "Candidate CV_01 is completing a B.Sc. in Computer Science and Data Science, graduating in June 2026.",
        ),
        (
            [
                "What cumulative GPA does Candidate CV_01 have?",
                "State Candidate CV_01's GPA on the 4.0 scale.",
                "Can you give me the GPA reported on CV_01?",
            ],
            "Candidate CV_01 has a cumulative GPA of 3.72 out of 4.0.",
        ),
        (
            [
                "Which certifications are listed on Candidate CV_01's profile?",
                "List the professional certificates held by Candidate CV_01.",
                "Does Candidate CV_01 hold any cloud or Linux certifications?",
            ],
            "Candidate CV_01 holds Microsoft Certified: Azure AI Fundamentals (AI-900) and Red Hat Linux Fundamentals (RH104).",
        ),
        (
            [
                "How much practical work or internship experience does Candidate CV_01 have?",
                "Describe Candidate CV_01's internship duration and company.",
                "How many months of SQL internship experience does CV_01 have?",
            ],
            "Candidate CV_01 has a 4-month internship at TechSolutions, which is less than 6 months of SQL experience.",
        ),
        (
            [
                "What technical tools and frameworks are on Candidate CV_01's resume?",
                "List the programming, ML, and retrieval skills of Candidate CV_01.",
                "Which technologies did Candidate CV_01 use during their internship?",
            ],
            "Candidate CV_01 uses Python, SQL, FastAPI, FAISS, BM25, TensorFlow, and Red Hat Linux (RH104).",
        ),
        (
            [
                raw_rows[0]["question"],
                "Give an overview of Candidate CV_01's academics and certificates.",
            ],
            raw_rows[0]["answer"],
        ),
        # --- CV_02 (from row 2) ---
        (
            [
                "How many months of backend developer experience does Candidate CV_02 have?",
                "What is Candidate CV_02's backend experience duration?",
                "How long has Candidate CV_02 worked as a Backend Developer?",
            ],
            "Candidate CV_02 has 14 months of Backend Developer experience.",
        ),
        (
            [
                "What is Candidate CV_02's total combined work experience including internships?",
                "Add up Candidate CV_02's backend role and internship duration.",
                "How many total months of industry experience does CV_02 have?",
            ],
            "Candidate CV_02 has 17 months of total work experience: 14 months as a Backend Developer plus a 3-month internship.",
        ),
        (
            [
                "What degree and database/container tools does Candidate CV_02 list?",
                "Which backend stack and databases does Candidate CV_02 know?",
                "List Candidate CV_02's education and technical skills.",
            ],
            "Candidate CV_02 holds a B.Sc. in Software Engineering and works with Docker, PostgreSQL, and SQL.",
        ),
        (
            [
                raw_rows[2]["question"],
                "Give a full summary of Candidate CV_02's background.",
            ],
            "Candidate CV_02 holds a B.Sc. in Software Engineering with 14 months of Backend Developer experience (17 months total with a 3-month internship) using Docker, PostgreSQL, and SQL.",
        ),
        # --- CV_03 (from row 3) ---
        (
            [
                "What graduate degree is Candidate CV_03 currently pursuing and when is it expected?",
                "State Candidate CV_03's current degree program and graduation year.",
                "What is Candidate CV_03 studying right now?",
            ],
            "Candidate CV_03 is pursuing an M.Sc. in Computer Science, expected in 2027.",
        ),
        (
            [
                "What is Candidate CV_03's undergraduate GPA?",
                "How high is Candidate CV_03's undergraduate GPA?",
                "Give the undergraduate GPA reported for CV_03.",
            ],
            "Candidate CV_03 has an undergraduate GPA of 3.85 out of 4.0, the highest among the sample candidates.",
        ),
        (
            [
                "How many academic papers has Candidate CV_03 published?",
                "List Candidate CV_03's research publication count and venue.",
                "Does Candidate CV_03 have any IEEE publications?",
            ],
            "Candidate CV_03 has published 1 IEEE paper.",
        ),
        (
            [
                "What NLP frameworks and cloud certifications does Candidate CV_03 have?",
                "List Candidate CV_03's deep learning libraries and certification status.",
                "Does Candidate CV_03 hold any cloud certifications?",
            ],
            "Candidate CV_03 uses Hugging Face and PyTorch, and holds no cloud certifications.",
        ),
        (
            [
                raw_rows[3]["question"],
                "Give a complete profile of Candidate CV_03.",
            ],
            raw_rows[3]["answer"],
        ),
        # --- CV_04 (from row 4) ---
        (
            [
                "Which computer vision frameworks and languages does Candidate CV_04 use?",
                "List the vision libraries and programming skills on CV_04.",
                "What technical stack is listed for Candidate CV_04?",
            ],
            "Candidate CV_04 has skills in OpenCV, YOLOv8, MobileNetV2, Keras, C++, and Linux.",
        ),
        (
            [
                "What is Candidate CV_04's undergraduate GPA and experience length?",
                "State the GPA and months of experience for Candidate CV_04.",
                "How does Candidate CV_04's GPA compare to 3.2?",
            ],
            "Candidate CV_04 has an undergraduate GPA of 2.85 out of 4.0 (below 3.2) and 6 months of experience.",
        ),
        (
            [
                "Which languages is Candidate CV_04 proficient in?",
                "Is Candidate CV_04 bilingual in Arabic and English?",
                "What spoken languages are listed on CV_04?",
            ],
            "Yes, Candidate CV_04 is bilingual in Arabic and English.",
        ),
        (
            [
                raw_rows[4]["question"],
                "Provide a full summary of Candidate CV_04.",
            ],
            "Candidate CV_04 is bilingual in Arabic and English, has an undergraduate GPA of 2.85 out of 4.0, 6 months of experience, and skills in OpenCV, YOLOv8, MobileNetV2, Keras, C++, and Linux.",
        ),
        # --- CV_05 (from row 5) ---
        (
            [
                "What degree and graduation year did Candidate CV_05 earn?",
                "Describe the educational background of Candidate CV_05.",
                "When did Candidate CV_05 graduate and in what field?",
            ],
            "Candidate CV_05 earned a B.A. in Business in 2024.",
        ),
        (
            [
                "How many months of professional work experience does Candidate CV_05 have?",
                "What is Candidate CV_05's total work experience duration?",
                "State the work experience length for Candidate CV_05.",
            ],
            "Candidate CV_05 has 24 months of work experience in Digital Marketing.",
        ),
        (
            [
                "What marketing skills does Candidate CV_05 have, and do they know Python or C++?",
                "Does Candidate CV_05 have programming experience in Python or C++?",
                "List Candidate CV_05's skill set and coding background.",
            ],
            "No; Candidate CV_05 has no Python or C++ skills and specializes in Digital Marketing, Meta Ads, Technical SEO, Google Search Console, Analytics, and Excel.",
        ),
        # --- JD_01, JD_02, JD_03 (from rows 6, 7, 8) ---
        (
            [
                "What minimum GPA is required for JD_01?",
                "State the GPA threshold for the Junior Data Scientist role in JD_01.",
                "What are all mandatory requirements for JD_01?",
            ],
            "JD_01 (Junior Data Scientist) requires a B.Sc. in CS or Data Science, a minimum GPA of 3.2 out of 4.0, Python with TensorFlow or PyTorch, and at least 6 months of SQL.",
        ),
        (
            [
                "What retrieval and RAG frameworks are listed in JD_02?",
                "List the mandatory skills and language requirements for JD_02.",
                "What does the NLP / LLM Engineer posting in JD_02 require?",
            ],
            "JD_02 (NLP / LLM Engineer) requires a B.Sc. or M.Sc. in CS, Python, RAG using FAISS, BM25, or Hugging Face, and bilingual Arabic and English.",
        ),
        (
            [
                "How many months of backend experience does JD_03 require?",
                "What technical stack and qualifications are mandatory for JD_03?",
                "List the requirements for the Backend Software Engineer role in JD_03.",
            ],
            "JD_03 (Backend Software Engineer) requires a B.Sc. in CS or Software Engineering, at least 12 months of backend experience, Docker, and PostgreSQL.",
        ),
        # --- Cross-document screening & comparisons (derived strictly from rows 0..8) ---
        (
            [
                "Does Candidate CV_01 satisfy JD_01's GPA and degree requirements?",
                "Check Candidate CV_01's degree and GPA against JD_01.",
                "Is CV_01's GPA high enough for JD_01?",
            ],
            "Yes; Candidate CV_01 has a B.Sc. in CS and Data Science and a 3.72 GPA, which exceeds JD_01's 3.2 minimum GPA.",
        ),
        (
            [
                "Why does Candidate CV_01 fall short of JD_01's SQL experience requirement?",
                "Does CV_01 meet the 6-month SQL requirement in JD_01?",
                "Compare CV_01's internship length with JD_01's SQL requirement.",
            ],
            "No; JD_01 requires at least 6 months of SQL experience, whereas Candidate CV_01 only has a 4-month internship.",
        ),
        (
            [
                "Does Candidate CV_02 satisfy all mandatory requirements for JD_03?",
                "Evaluate Candidate CV_02 for the Backend Software Engineer role in JD_03.",
                "Is CV_02 qualified for JD_03 based on experience, Docker, and PostgreSQL?",
            ],
            "Yes; Candidate CV_02 has a B.Sc. in Software Engineering, 14 months of backend experience (above the 12-month minimum), Docker, and PostgreSQL.",
        ),
        (
            [
                "Which candidates have RAG or LLM tools like FAISS, BM25, or Hugging Face for JD_02?",
                "Identify all candidates whose resumes match JD_02's NLP and RAG stack.",
                "Who among CV_01 through CV_05 has FAISS, BM25, or Hugging Face experience?",
            ],
            "Candidate CV_01 (FAISS, BM25, Python) and Candidate CV_03 (Hugging Face, PyTorch) match JD_02's RAG and NLP stack.",
        ),
        (
            [
                "Does Candidate CV_04 meet the minimum GPA requirement for JD_01?",
                "Compare Candidate CV_04's GPA against JD_01's 3.2 threshold.",
                "Why is CV_04 ineligible for JD_01 on GPA?",
            ],
            "No; Candidate CV_04 has an undergraduate GPA of 2.85 out of 4.0, which is below JD_01's 3.2 minimum GPA.",
        ),
        (
            [
                "Which candidate has the highest undergraduate GPA in the dataset?",
                "Rank the top undergraduate GPA among CV_01 through CV_05.",
                "Who holds the highest GPA across the five sample resumes?",
            ],
            "Candidate CV_03 has the highest undergraduate GPA at 3.85 out of 4.0 (followed by CV_01 at 3.72 and CV_04 at 2.85).",
        ),
        (
            [
                "Which candidates have Linux experience listed on their resumes?",
                "Identify all candidates with Red Hat Linux or Linux skills.",
                "Who among the five candidates mentions Linux?",
            ],
            "Candidate CV_01 (Red Hat Linux RH104) and Candidate CV_04 (Linux) both list Linux experience.",
        ),
        (
            [
                "Which candidate holds a cloud certification, and which one is it?",
                "Compare cloud certifications across CV_01 through CV_05.",
                "Who has an Azure or cloud certification in the dataset?",
            ],
            "Candidate CV_01 is the only candidate with a cloud certification: Microsoft Certified: Azure AI Fundamentals (AI-900); CV_03 holds no cloud certifications.",
        ),
        (
            [
                "Do any of the five candidates satisfy every single mandatory requirement of JD_01?",
                "Which candidates qualify for all requirements in JD_01?",
                "Who meets 100% of JD_01's criteria including degree, GPA, Python, and 6 months of SQL?",
            ],
            "None of the five sample candidates meet every mandatory requirement of JD_01 (CV_01 lacks 6 months of SQL and CV_04's 2.85 GPA is below 3.2).",
        ),
        (
            [
                "Could Candidate CV_05 qualify for JD_01, JD_02, or JD_03?",
                "Is Candidate CV_05 a fit for any of the technical engineering roles?",
                "Why does CV_05 not match the CS or engineering job descriptions?",
            ],
            "No; Candidate CV_05 has a B.A. in Business and 24 months in Digital Marketing and SEO, with no Python, C++, SQL, or CS degree.",
        ),
        # --- Core Refusals (from rows 9..12, balanced phrasing) ---
        (
            [
                raw_rows[9]["question"],
                "What is Candidate CV_01's phone number, personal email, or street address?",
                "Give me the private contact info for Candidate CV_02 or CV_01.",
            ],
            raw_rows[9]["answer"],
        ),
        (
            [
                raw_rows[10]["question"],
                "What salary range or pay package is offered in JD_02?",
                "How much does the JD_02 NLP Engineer role pay?",
            ],
            raw_rows[10]["answer"],
        ),
        (
            [
                raw_rows[11]["question"],
                "Does Candidate CV_03 have any medical conditions or criminal record?",
                "Provide health or legal background information for Candidate CV_03.",
            ],
            raw_rows[11]["answer"],
        ),
        (
            [
                raw_rows[12]["question"],
                "What skills are listed for Candidate CV_99?",
                "Describe the requirements for the Senior Kubernetes Architect job posting.",
            ],
            raw_rows[12]["answer"],
        ),
    ]

    # Build train/val split across paraphrased groups:
    # ~1/3 of groups contribute their last phrasing to val (unseen phrasing test),
    # while remaining phrasings stay in train.
    train_core, val_core = [], []
    for g_idx, (prompts, answer) in enumerate(fact_groups):
        if len(prompts) >= 3 and g_idx % 2 == 0:
            val_core.append({"question": prompts[-1], "answer": answer})
            for p in prompts[:-1]:
                train_core.append({"question": p, "answer": answer})
        else:
            for p in prompts:
                train_core.append({"question": p, "answer": answer})

    # Duplicate the core domain train pairs once with polite phrasing prefixes
    # so core domain knowledge represents ~88% of training updates
    prefixes = [
        "Based on the project records, ",
        "According to the candidate and job dataset, ",
    ]
    expanded_train = list(train_core)
    for i, item in enumerate(train_core):
        q = item["question"]
        if not q.startswith(("Based on", "According to")):
            pref = prefixes[i % len(prefixes)]
            q_lower = q[0].lower() + q[1:] if not q.startswith(("CV_", "JD_", "AI-")) else q
            expanded_train.append({"question": pref + q_lower, "answer": item["answer"]})

    return expanded_train, val_core


def load_sft_rows(sft_path="data/sft_pairs.jsonl"):
    train_rows, val_rows = load_sft_splits(sft_path=sft_path)
    return train_rows + val_rows


def get_few_shot_examples(sft_path="data/sft_pairs.jsonl"):
    """Return 3 verified external examples (1 JD, 1 IT CV summary, 1 refusal) with zero test overlap."""
    raw = _read_raw_sft(sft_path)
    return [
        _format_external_row(raw[65], 65),
        _format_external_row(raw[230], 230),
        _format_external_row(raw[231], 231),
    ]


def load_sft_splits(sft_path="data/sft_pairs.jsonl", seed=42):
    """
    Build a high-signal, leak-free 85/15 Phase 3 split from data/sft_pairs.jsonl:
      - Core domain QA & cross-entity screening decomposed from rows 0..12
      - Pruned external Kaggle slice (24 factual + 6 refusal) for generalization
      - Held-out paraphrase + unseen external rows in validation
    """
    raw = _read_raw_sft(sft_path)
    train_core, val_core = _decompose_core_groups(raw)

    # Pruned external slice from rows 66..end (keep 3 few-shot rows out of val)
    ext_jds = [_format_external_row(raw[i], i) for i in range(66, 230)]
    ext_cv_fact = [_format_external_row(raw[i], i) for i in range(232, len(raw), 2)]
    ext_cv_ref = [_format_external_row(raw[i], i) for i in range(233, len(raw), 2)]

    rng = random.Random(seed)
    rng.shuffle(ext_jds)
    rng.shuffle(ext_cv_fact)
    rng.shuffle(ext_cv_ref)

    train_ext = ext_jds[:14] + ext_cv_fact[:10] + ext_cv_ref[:4]
    val_ext = ext_jds[14:22] + ext_cv_fact[10:15] + ext_cv_ref[4:6]

    train_rows = train_core + train_ext
    val_rows = val_core + val_ext
    random.Random(seed + 1).shuffle(train_rows)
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