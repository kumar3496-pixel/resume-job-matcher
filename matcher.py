#!/usr/bin/env python3
"""
Resume-to-Job Matcher
----------------------
Scores how well a resume matches a job description using TF-IDF +
cosine similarity, and reports which required skills/keywords from the
job description are missing from the resume.

Fully offline: uses scikit-learn's TF-IDF vectorizer (no pretrained
embedding downloads required).

Usage:
    python matcher.py --resume resume.txt --job job_description.txt
    python matcher.py --resume resume.txt --job job_description.txt --top-missing 15
"""

import argparse
import re
import sys
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# A small built-in skills vocabulary used to bias keyword extraction toward
# meaningful technical/professional terms rather than generic English words.
COMMON_SKILL_HINTS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "sql", "nosql",
    "react", "node", "django", "flask", "fastapi", "aws", "azure", "gcp",
    "docker", "kubernetes", "git", "linux", "machine learning", "deep learning",
    "nlp", "computer vision", "pandas", "numpy", "pytorch", "tensorflow",
    "scikit-learn", "data analysis", "data engineering", "etl", "rest api",
    "microservices", "agile", "scrum", "ci/cd", "testing", "communication",
    "leadership", "project management", "embedded systems", "signal processing",
    "matlab", "verilog", "vhdl", "firmware", "iot", "html", "css",
]


def read_text(path: str) -> str:
    p = Path(path)
    if not p.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    return p.read_text(encoding="utf-8", errors="ignore")


def tokenize_lower(text: str):
    return set(re.findall(r"[a-zA-Z\+\#\.\-]{2,}", text.lower()))


def compute_similarity(resume_text: str, job_text: str) -> float:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform([resume_text, job_text])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return round(float(score) * 100, 1)


def extract_missing_skills(resume_text: str, job_text: str, top_n: int = 15):
    resume_tokens = tokenize_lower(resume_text)
    job_tokens = tokenize_lower(job_text)

    # Skills explicitly in our hint list that appear in the JD
    jd_lower = job_text.lower()
    hinted_present = [s for s in COMMON_SKILL_HINTS if s in jd_lower]
    missing_hinted = [s for s in hinted_present if s not in resume_text.lower()]

    # Additional generic keyword gap: words/bigrams in JD not in resume,
    # ranked by TF-IDF weight within the JD itself.
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=200)
    tfidf = vectorizer.fit_transform([job_text])
    scores = tfidf.toarray()[0]
    vocab = vectorizer.get_feature_names_out()
    ranked = sorted(zip(vocab, scores), key=lambda x: -x[1])

    extra_missing = []
    resume_lower = resume_text.lower()
    for term, score in ranked:
        if score <= 0:
            continue
        if term in resume_lower:
            continue
        if term in missing_hinted:
            continue
        extra_missing.append(term)
        if len(missing_hinted) + len(extra_missing) >= top_n:
            break

    return (missing_hinted + extra_missing)[:top_n]


def main():
    parser = argparse.ArgumentParser(description="Score resume-to-job-description match")
    parser.add_argument("--resume", required=True, help="Path to resume text file")
    parser.add_argument("--job", required=True, help="Path to job description text file")
    parser.add_argument("--top-missing", type=int, default=15, help="Number of missing keywords to show")
    args = parser.parse_args()

    resume_text = read_text(args.resume)
    job_text = read_text(args.job)

    score = compute_similarity(resume_text, job_text)
    missing = extract_missing_skills(resume_text, job_text, args.top_missing)

    print(f"\nMatch score: {score}%")
    if score >= 75:
        verdict = "Strong match"
    elif score >= 50:
        verdict = "Moderate match — consider tailoring your resume"
    else:
        verdict = "Weak match — significant gaps to address"
    print(f"Verdict: {verdict}\n")

    if missing:
        print(f"Keywords in the job description but missing from your resume (top {len(missing)}):")
        for m in missing:
            print(f"  - {m}")
    else:
        print("No obvious keyword gaps found.")
    print()


if __name__ == "__main__":
    main()
