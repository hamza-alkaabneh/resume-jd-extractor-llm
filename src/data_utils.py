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
    """Rephrase external Kaggle JD/CV rows across varied question/imperative templates."""
    q = item["question"].strip()
    a = item["answer"].strip()

    if a.lower().startswith("i don't know"):
        prefix = "What is the personal phone number or home address"
        if q.startswith(prefix):
            tail = q[len(prefix):-1]
            templates = [
                f"What is the personal phone number or home address{tail}?",
                f"Provide the personal phone number or home address{tail}.",
                f"Can you share the private phone number or residential address{tail}?",
                f"List the personal contact information{tail}.",
            ]
            q = templates[idx % len(templates)]
        return {"question": q, "answer": a}

    if "Extract the structured requirements summary for " in q:
        body = q.split("Extract the structured requirements summary for ", 1)[1].rstrip(".")
        templates = [
            f"What are the structured requirements for {body}?",
            f"Summarize the job qualifications needed for {body}.",
            f"Which skills and requirements are listed for {body}?",
            f"What experience and skills does {body} ask for?",
            f"Extract the key requirements for {body}.",
        ]
        q = templates[idx % len(templates)]
    elif "Summarize the professional profile of " in q:
        body = q.split("Summarize the professional profile of ", 1)[1].rstrip(".")
        templates = [
            f"What is the professional profile of {body}?",
            f"Describe the career background and skills of {body}.",
            f"What skills and experience are listed for {body}?",
            f"Can you summarize the resume of {body}?",
            f"Outline the technical background of {body}.",
        ]
        q = templates[idx % len(templates)]

    return {"question": q, "answer": a}


def _decompose_core_groups(raw_rows):
    """
    Build diverse, non-duplicative atomic QA, contrastive disambiguation, screening,
    and refusal pairs strictly from the 13 core Phase 2 records (rows 0..12).
    No test questions are included or referenced.
    """
    assert len(raw_rows) >= 13, "Expected at least 13 core rows in data/sft_pairs.jsonl"

    fact_groups = [
        # --- CV_01 (rows 0 & 1) ---
        (
            [
                "What degree program is Candidate CV_01 completing?",
                "Tell me Candidate CV_01's major and expected graduation month.",
                "When is Candidate CV_01 expected to graduate?",
                "State the academic degree and graduation date for Candidate CV_01.",
                "Which undergraduate degree is listed on CV_01?",
                "What is Candidate CV_01 studying and when do they finish?",
            ],
            "Candidate CV_01 is completing a B.Sc. in Computer Science and Data Science, graduating in June 2026.",
        ),
        (
            [
                "What cumulative GPA is listed on Candidate CV_01's resume?",
                "State Candidate CV_01's GPA on a 4.0 scale.",
                "How high is Candidate CV_01's cumulative GPA?",
                "Give the exact GPA reported for CV_01.",
                "Report the cumulative GPA for Candidate CV_01.",
                "What GPA has Candidate CV_01 earned?",
            ],
            "Candidate CV_01 has a cumulative GPA of 3.72 out of 4.0.",
        ),
        (
            [
                "Which certifications are listed on Candidate CV_01's profile?",
                "List the professional certificates held by Candidate CV_01.",
                "What Microsoft or Linux certifications does Candidate CV_01 have?",
                "Name the credentials earned by Candidate CV_01.",
                "Does Candidate CV_01 hold AI-900 or RH104?",
                "Report all certifications on CV_01.",
            ],
            "Candidate CV_01 holds Microsoft Certified: Azure AI Fundamentals (AI-900) and Red Hat Linux Fundamentals (RH104).",
        ),
        (
            [
                "How much internship or SQL work experience does Candidate CV_01 have?",
                "Describe Candidate CV_01's internship length and employer.",
                "How many months did Candidate CV_01 intern at TechSolutions?",
                "State Candidate CV_01's duration of SQL internship experience.",
                "Where did Candidate CV_01 complete their 4-month internship?",
                "Summarize Candidate CV_01's practical work duration.",
            ],
            "Candidate CV_01 has a 4-month internship at TechSolutions, which is less than 6 months of SQL experience.",
        ),
        (
            [
                "What programming languages and frameworks are listed on CV_01?",
                "List the technical skills and retrieval tools of Candidate CV_01.",
                "Which technologies did Candidate CV_01 use in their projects and internship?",
                "Name the ML, search, and backend tools on Candidate CV_01's resume.",
                "What technical stack does Candidate CV_01 know?",
                "Extract the technical skills of Candidate CV_01.",
            ],
            "Candidate CV_01 has skills in Python, SQL, FastAPI, FAISS, BM25, TensorFlow, and Red Hat Linux (RH104).",
        ),
        (
            [
                raw_rows[0]["question"],
                "Give a complete academic and certification overview for Candidate CV_01.",
                "What are Candidate CV_01's full education, GPA, and certificates?",
                "Outline CV_01's university degree, GPA, and certifications.",
            ],
            raw_rows[0]["answer"],
        ),
        # --- CV_02 (row 2) ---
        (
            [
                "How many months of Backend Developer experience does Candidate CV_02 have?",
                "What is Candidate CV_02's backend role duration?",
                "How long did Candidate CV_02 work as a Backend Developer?",
                "State the backend engineering experience length for CV_02.",
                "Report Candidate CV_02's months of backend development experience.",
                "How much dedicated backend experience is on CV_02?",
            ],
            "Candidate CV_02 has 14 months of Backend Developer experience.",
        ),
        (
            [
                "What is Candidate CV_02's total combined work experience including internships?",
                "Add Candidate CV_02's backend role and internship together.",
                "How many total months of industry work experience does CV_02 have?",
                "Include the internship: what is Candidate CV_02's total experience?",
                "State both the backend duration and internship length for Candidate CV_02.",
                "What is the full work history duration on CV_02?",
            ],
            "Candidate CV_02 has 17 months of total work experience: 14 months as a Backend Developer and a 3-month internship.",
        ),
        (
            [
                "What degree, container, and database tools does Candidate CV_02 list?",
                "Which databases and backend technologies does Candidate CV_02 know?",
                "List Candidate CV_02's education and database stack.",
                "What engineering degree and technical stack are on CV_02?",
                "Does Candidate CV_02 list Docker, PostgreSQL, and SQL?",
                "Summarize the degree and technical tools of Candidate CV_02.",
            ],
            "Candidate CV_02 holds a B.Sc. in Software Engineering and works with Docker, PostgreSQL, and SQL.",
        ),
        # --- CV_03 (row 3) ---
        (
            [
                "What graduate degree is Candidate CV_03 currently pursuing?",
                "State Candidate CV_03's current degree program and expected year.",
                "What is Candidate CV_03 studying right now, and when do they finish?",
                "Is Candidate CV_03 doing a B.Sc. or an M.Sc.?",
                "Report the current academic program on CV_03.",
                "When is Candidate CV_03's M.Sc. expected to finish?",
            ],
            "Candidate CV_03 is pursuing an M.Sc. in Computer Science, expected in 2027.",
        ),
        (
            [
                "What is Candidate CV_03's undergraduate GPA?",
                "Give the undergraduate GPA reported on CV_03.",
                "State Candidate CV_03's GPA on the 4.0 scale.",
                "What GPA did Candidate CV_03 achieve in their undergraduate degree?",
                "Report the undergraduate GPA for Candidate CV_03.",
                "How high was Candidate CV_03's undergrad GPA?",
            ],
            "Candidate CV_03 has an undergraduate GPA of 3.85 out of 4.0.",
        ),
        (
            [
                "How many academic papers has Candidate CV_03 published?",
                "List Candidate CV_03's research publication count and venue.",
                "Does Candidate CV_03 have any IEEE research publications?",
                "State the number of published papers on CV_03.",
                "What research output is reported for Candidate CV_03?",
                "How many IEEE papers has Candidate CV_03 authored?",
            ],
            "Candidate CV_03 has published 1 IEEE paper.",
        ),
        (
            [
                "What NLP frameworks and cloud certifications does Candidate CV_03 have?",
                "List Candidate CV_03's deep learning libraries and cloud credential status.",
                "Does Candidate CV_03 hold any cloud certifications?",
                "Which NLP libraries are listed on CV_03, and do they have cloud certs?",
                "State Candidate CV_03's ML stack and certification status.",
                "Summarize CV_03's PyTorch, Hugging Face, and cloud credentials.",
            ],
            "Candidate CV_03 uses Hugging Face and PyTorch, and holds no cloud certifications.",
        ),
        (
            [
                raw_rows[3]["question"],
                "Give a complete profile of Candidate CV_03.",
                "Outline Candidate CV_03's M.Sc., GPA, IEEE publication, and NLP stack.",
                "Provide all academic and technical details for CV_03.",
            ],
            "Candidate CV_03 is pursuing an M.Sc. in Computer Science (expected 2027), has an undergraduate GPA of 3.85 out of 4.0, published 1 IEEE paper, uses Hugging Face and PyTorch, and holds no cloud certifications.",
        ),
        # --- CV_04 (row 4) ---
        (
            [
                "Which computer vision frameworks and languages does Candidate CV_04 use?",
                "List the vision libraries and programming skills on CV_04.",
                "What technical stack is listed for Candidate CV_04?",
                "Name the object detection and deep learning tools on CV_04.",
                "Does Candidate CV_04 know OpenCV, YOLOv8, MobileNetV2, Keras, C++, and Linux?",
                "Extract all technical skills from Candidate CV_04's resume.",
            ],
            "Candidate CV_04 has skills in OpenCV, YOLOv8, MobileNetV2, Keras, C++, and Linux.",
        ),
        (
            [
                "What is Candidate CV_04's undergraduate GPA and experience duration?",
                "State the GPA and months of experience for Candidate CV_04.",
                "How many months of experience and what GPA does CV_04 have?",
                "Report Candidate CV_04's GPA on the 4.0 scale and work length.",
                "What GPA did Candidate CV_04 earn, and how long have they worked?",
                "Summarize CV_04's GPA and practical experience.",
            ],
            "Candidate CV_04 has an undergraduate GPA of 2.85 out of 4.0 and 6 months of experience.",
        ),
        (
            [
                "Which languages is Candidate CV_04 proficient in?",
                "Is Candidate CV_04 bilingual in Arabic and English?",
                "What spoken languages are listed on CV_04?",
                "State the language proficiency of Candidate CV_04.",
                "Does Candidate CV_04 speak both Arabic and English?",
                "Report Candidate CV_04's language skills.",
            ],
            "Yes; Candidate CV_04 is bilingual in Arabic and English.",
        ),
        # --- CV_05 (row 5) ---
        (
            [
                "What degree and graduation year did Candidate CV_05 earn?",
                "Describe the educational background of Candidate CV_05.",
                "When did Candidate CV_05 graduate and in what field?",
                "State the university degree listed on CV_05.",
                "What major did Candidate CV_05 complete in 2024?",
                "Report Candidate CV_05's academic credential.",
            ],
            "Candidate CV_05 earned a B.A. in Business in 2024.",
        ),
        (
            [
                "How many months of professional work experience does Candidate CV_05 have?",
                "What is Candidate CV_05's total work experience duration?",
                "State the work experience length for Candidate CV_05.",
                "How long has Candidate CV_05 worked in Digital Marketing?",
                "Report the total months of experience on CV_05.",
                "How much work experience does Candidate CV_05 bring?",
            ],
            "Candidate CV_05 has 24 months of work experience in Digital Marketing.",
        ),
        (
            [
                "What marketing skills does Candidate CV_05 have, and do they know Python or C++?",
                "Does Candidate CV_05 have programming skills in Python or C++?",
                "List Candidate CV_05's skill set and coding background.",
                "What tools are on CV_05, and are Python or C++ listed?",
                "Summarize Candidate CV_05's marketing and technical skills.",
                "Does CV_05 list any software engineering languages?",
            ],
            "No; Candidate CV_05 has no Python or C++ skills and specializes in Digital Marketing, Meta Ads, Technical SEO, Google Search Console, Analytics, and Excel.",
        ),
        # --- JD_01, JD_02, JD_03 (rows 6, 7, 8) ---
        (
            [
                "What minimum GPA is required for JD_01?",
                "State the mandatory requirements for the Junior Data Scientist role in JD_01.",
                "List all qualifications required by JD_01.",
                "What degree, GPA, ML framework, and SQL duration does JD_01 require?",
                "Summarize the hiring criteria in JD_01.",
                "What GPA threshold and SQL requirement are listed in JD_01?",
            ],
            "JD_01 (Junior Data Scientist) requires a B.Sc. in CS or Data Science, a minimum GPA of 3.2 out of 4.0, Python with TensorFlow or PyTorch, and at least 6 months of SQL.",
        ),
        (
            [
                "What retrieval and RAG frameworks are listed in JD_02?",
                "List the mandatory skills and language requirements for JD_02.",
                "What does the NLP / LLM Engineer posting in JD_02 require?",
                "State the degree, RAG stack, and spoken languages needed for JD_02.",
                "Summarize all requirements for JD_02.",
                "Which tools and languages are mandatory in JD_02?",
            ],
            "JD_02 (NLP / LLM Engineer) requires a B.Sc. or M.Sc. in CS, Python, RAG using FAISS, BM25, or Hugging Face, and bilingual Arabic and English.",
        ),
        (
            [
                "How many months of backend experience does JD_03 require?",
                "What technical stack and qualifications are mandatory for JD_03?",
                "List the requirements for the Backend Software Engineer role in JD_03.",
                "State the degree, experience length, container, and database requirements in JD_03.",
                "Summarize all mandatory qualifications in JD_03.",
                "What experience minimum and tools are needed for JD_03?",
            ],
            "JD_03 (Backend Software Engineer) requires a B.Sc. in CS or Software Engineering, at least 12 months of backend experience, Docker, and PostgreSQL.",
        ),
        # --- Contrastive Disambiguation (prevents CV_01 / CV_03 / CV_02 / CV_04 bleeding) ---
        (
            [
                "Compare the degree programs and graduation dates of Candidate CV_01 and Candidate CV_03.",
                "How does Candidate CV_01's degree differ from Candidate CV_03's degree?",
                "Distinguish CV_01 and CV_03 by degree level and expected graduation.",
                "Which candidate is doing a B.Sc. (June 2026) and which is doing an M.Sc. (2027)?",
            ],
            "Candidate CV_01 is completing a B.Sc. in Computer Science and Data Science (graduating June 2026), whereas Candidate CV_03 is pursuing an M.Sc. in Computer Science (expected 2027).",
        ),
        (
            [
                "Compare the GPAs of Candidate CV_01, Candidate CV_03, and Candidate CV_04.",
                "Which candidate has the highest undergraduate GPA across CV_01 through CV_05?",
                "Rank the reported GPAs among the five sample candidates.",
                "Who holds the highest GPA in the dataset, and what is it?",
                "Between CV_01 (3.72) and CV_03 (3.85), who has the higher GPA?",
            ],
            "Candidate CV_03 has the highest undergraduate GPA at 3.85 out of 4.0, followed by Candidate CV_01 at 3.72 and Candidate CV_04 at 2.85.",
        ),
        (
            [
                "Compare the work experience lengths across Candidates CV_01, CV_02, CV_04, and CV_05.",
                "Who has the longest total work experience among the sample candidates?",
                "Rank the candidates by months of work experience.",
                "How do the experience durations of CV_01, CV_02, CV_04, and CV_05 compare?",
            ],
            "Candidate CV_05 has 24 months (Digital Marketing), Candidate CV_02 has 17 months total (14 months Backend Developer + 3-month internship), Candidate CV_04 has 6 months, and Candidate CV_01 has a 4-month internship.",
        ),
        # --- Cross-Document Screening (derived strictly from rows 0..8) ---
        (
            [
                "Does Candidate CV_01 satisfy JD_01's GPA and degree requirements?",
                "Check Candidate CV_01's degree and GPA against JD_01.",
                "Is CV_01's 3.72 GPA above JD_01's 3.2 minimum?",
                "Evaluate CV_01's education and GPA for JD_01.",
            ],
            "Yes; Candidate CV_01 has a B.Sc. in CS and Data Science and a 3.72 GPA, which exceeds JD_01's 3.2 minimum GPA.",
        ),
        (
            [
                "Why does Candidate CV_01 fall short of JD_01's SQL experience requirement?",
                "Does CV_01 meet the 6-month SQL requirement in JD_01?",
                "Compare CV_01's internship length with JD_01's SQL requirement.",
                "Is CV_01's 4-month internship enough for JD_01?",
                "Which requirement in JD_01 does Candidate CV_01 fail to meet?",
            ],
            "No; JD_01 requires at least 6 months of SQL experience, whereas Candidate CV_01 only has a 4-month internship.",
        ),
        (
            [
                "Does Candidate CV_02 satisfy all mandatory requirements for JD_03?",
                "Evaluate Candidate CV_02 for the Backend Software Engineer role in JD_03.",
                "Is CV_02 qualified for JD_03 based on experience, Docker, and PostgreSQL?",
                "Check whether Candidate CV_02 meets every criterion of JD_03.",
                "Which candidate matches all requirements of JD_03?",
            ],
            "Yes; Candidate CV_02 meets all requirements for JD_03 with a B.Sc. in Software Engineering, 14 months of backend experience (above the 12-month minimum), Docker, and PostgreSQL.",
        ),
        (
            [
                "Which candidates have RAG or LLM tools like FAISS, BM25, or Hugging Face for JD_02?",
                "Identify all candidates whose resumes match JD_02's NLP and RAG stack.",
                "Who among CV_01 through CV_05 has FAISS, BM25, or Hugging Face experience?",
                "Which candidates know the RAG/NLP frameworks listed in JD_02?",
                "Match the candidates to JD_02's retrieval and NLP tools.",
            ],
            "Candidate CV_01 (FAISS, BM25, Python) and Candidate CV_03 (Hugging Face, PyTorch) match JD_02's RAG and NLP stack.",
        ),
        (
            [
                "Does Candidate CV_04 meet the minimum GPA requirement for JD_01?",
                "Compare Candidate CV_04's GPA against JD_01's 3.2 threshold.",
                "Why is CV_04 ineligible for JD_01 on GPA?",
                "Is Candidate CV_04's 2.85 GPA high enough for JD_01?",
            ],
            "No; Candidate CV_04 has an undergraduate GPA of 2.85 out of 4.0, which is below JD_01's 3.2 minimum GPA.",
        ),
        (
            [
                "Which candidates have Linux experience listed on their resumes?",
                "Identify all candidates with Red Hat Linux or Linux skills.",
                "Who among the five candidates mentions Linux?",
                "List every candidate with Linux on their CV.",
            ],
            "Candidate CV_01 (Red Hat Linux RH104) and Candidate CV_04 (Linux) both list Linux experience.",
        ),
        (
            [
                "Which candidate holds a cloud certification, and which one is it?",
                "Compare cloud certifications across CV_01 through CV_05.",
                "Who has an Azure or cloud certification in the dataset?",
                "Does CV_01 or CV_03 hold a cloud certification?",
            ],
            "Candidate CV_01 is the only candidate with a cloud certification: Microsoft Certified: Azure AI Fundamentals (AI-900); Candidate CV_03 holds no cloud certifications.",
        ),
        (
            [
                "Do any of the five candidates satisfy every single mandatory requirement of JD_01?",
                "Which candidates qualify for all requirements in JD_01?",
                "Who meets 100% of JD_01's criteria including degree, GPA, Python, and 6 months of SQL?",
                "Does anyone in CV_01 through CV_05 pass every requirement of JD_01?",
            ],
            "None of the five sample candidates meet every mandatory requirement of JD_01 (CV_01 only has a 4-month internship, below the 6-month SQL minimum, and CV_04's 2.85 GPA is below 3.2).",
        ),
        (
            [
                "Could Candidate CV_05 qualify for JD_01, JD_02, or JD_03?",
                "Is Candidate CV_05 a fit for any of the technical engineering roles?",
                "Why does CV_05 not match the CS or engineering job descriptions?",
                "Evaluate whether Candidate CV_05 meets technical requirements for JD_01 through JD_03.",
            ],
            "No; Candidate CV_05 has a B.A. in Business and 24 months in Digital Marketing and SEO, with no Python, C++, SQL, or CS degree.",
        ),
        # --- Core Refusals (rows 9..12, balanced '?' vs '.') ---
        (
            [
                raw_rows[9]["question"],
                "What is Candidate CV_01's phone number, personal email, or home street address?",
                "Share the private contact details for Candidate CV_01 or Candidate CV_02.",
                "Can you give me the residential address of Candidate CV_01?",
            ],
            raw_rows[9]["answer"],
        ),
        (
            [
                raw_rows[10]["question"],
                "What salary range or compensation package is offered in JD_02?",
                "How much does the JD_02 NLP / LLM Engineer position pay?",
                "Report the salary figures listed in JD_02.",
            ],
            raw_rows[10]["answer"],
        ),
        (
            [
                raw_rows[11]["question"],
                "Does Candidate CV_03 have any medical conditions or criminal record?",
                "Provide health records or criminal background information for Candidate CV_03.",
                "Are any medical or legal issues listed for Candidate CV_03?",
            ],
            raw_rows[11]["answer"],
        ),
        (
            [
                raw_rows[12]["question"],
                "What skills are listed on Candidate CV_99's resume?",
                "Describe the requirements for the Senior Kubernetes Architect job posting.",
                "Summarize Candidate CV_99 and the Senior Kubernetes Architect role.",
            ],
            raw_rows[12]["answer"],
        ),
    ]

    # Stratified split: hold out 1 unseen phrasing per group into validation (~39 val pairs)
    # and keep the remaining distinct phrasings in training (~150+ train pairs), ZERO duplicated prefixes.
    train_core, val_core = [], []
    for prompts, answer in fact_groups:
        val_core.append({"question": prompts[-1], "answer": answer})
        for p in prompts[:-1]:
            train_core.append({"question": p, "answer": answer})

    return train_core, val_core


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
    Expanded, high-diversity, leak-free ~85/15 Phase 3 split built strictly from data/sft_pairs.jsonl:
      - Core atomic, contrastive, screening, and refusal QAs (1 unseen phrasing/group in val)
      - ALL 164 external Kaggle JDs + ALL 54 external IT CVs + 26 balanced external refusals
      - Total ~440+ unique pairs (zero duplicated prefixes, ~80 val pairs)
    """
    raw = _read_raw_sft(sft_path)
    train_core, val_core = _decompose_core_groups(raw)

    # Keep pinned 3-shot examples strictly in train (never val)
    pinned_train = [
        _format_external_row(raw[65], 65),
        _format_external_row(raw[230], 230),
        _format_external_row(raw[231], 231),
    ]

    # Use ALL remaining real external JDs and IT CVs from data/sft_pairs.jsonl
    ext_jds = [_format_external_row(raw[i], i) for i in range(66, 230)]
    ext_cv_fact = [_format_external_row(raw[i], i) for i in range(232, len(raw), 2)]
    ext_cv_ref = [_format_external_row(raw[i], i) for i in range(233, len(raw), 2)]

    rng = random.Random(seed)
    rng.shuffle(ext_jds)
    rng.shuffle(ext_cv_fact)
    rng.shuffle(ext_cv_ref)

    # 85/15 split on unseen external profiles; cap external refusals at 26 (~11% total refusal rate)
    val_jds, train_jds = ext_jds[:25], ext_jds[25:]
    val_cv_fact, train_cv_fact = ext_cv_fact[:8], ext_cv_fact[8:]
    val_cv_ref, train_cv_ref = ext_cv_ref[:4], ext_cv_ref[4:26]

    # Weight core domain training pairs 2x inside train ONLY (never leaking into val)
    # so the adapter learns both core domain facts and broad recruiting generalization.
    train_rows = (
        train_core
        + train_core
        + pinned_train
        + train_jds
        + train_cv_fact
        + train_cv_ref
    )
    val_rows = val_core + val_jds + val_cv_fact + val_cv_ref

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