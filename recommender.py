
import re
from functools import lru_cache

import pymupdf
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# TECHNICAL SKILLS DICTIONARY
# --------------------------------------------------

SKILLS = [
    "python", "java", "c++", "c#", "javascript", "typescript",
    "html", "css", "react", "angular", "node.js", "express.js",
    "flask", "django", "fastapi", "sql", "mysql", "postgresql",
    "mongodb", "sqlite", "machine learning", "deep learning",
    "data science", "data analysis", "pandas", "numpy",
    "scikit-learn", "nlp", "natural language processing",
    "tensorflow", "pytorch", "excel", "power bi", "tableau",
    "git", "github", "docker", "kubernetes", "aws", "azure",
    "rest api", "api", "linux", "operating systems", "dbms",
    "data structures", "algorithms", "oop", "communication",
    "problem solving", "teamwork", "computer vision", "statistics",
    "bootstrap", "php", "laravel", "spring boot", "c",
    "data visualization", "cloud computing", "cybersecurity",
    "networking", "java programming", "web development",
    "software testing", "agile", "jira", "powerpoint"
]


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """Normalize whitespace and remove unnecessary control characters."""
    text = text.lower()
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --------------------------------------------------
# SKILL EXTRACTION
# --------------------------------------------------

def extract_skills(text):
    """Extract supported skills using whole-term matching."""
    normalized = clean_text(text)
    found = []

    for skill in SKILLS:
        pattern = (
            r"(?<!\w)"
            + re.escape(skill)
            + r"(?!\w)"
        )

        if re.search(pattern, normalized):
            found.append(skill)

    return sorted(set(found))


# --------------------------------------------------
# SEMANTIC MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_semantic_model():
    """
    Load the pretrained model once.
    The first run may download the model.
    """
    return SentenceTransformer("all-MiniLM-L6-v2")


def semantic_similarity(resume_text, job_description):
    """
    Compare the meaning of the resume and job description.
    Returns a normalized similarity score between 0 and 100.
    """
    model = load_semantic_model()

    embeddings = model.encode(
        [resume_text, job_description],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    similarity = float(
        embeddings[0] @ embeddings[1]
    )

    # Cosine similarity can be negative.
    # Convert it to a non-negative normalized score.
    normalized_score = max(0.0, min(1.0, similarity))

    return normalized_score * 100


# --------------------------------------------------
# TF-IDF KEYWORD SIMILARITY
# --------------------------------------------------

def keyword_similarity(resume_text, job_description):
    """Measure textual overlap using TF-IDF and cosine similarity."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    try:
        vectors = vectorizer.fit_transform(
            [resume_text, job_description]
        )

        score = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return float(score) * 100

    except ValueError:
        return 0.0


# --------------------------------------------------
# SKILL MATCHING SCORE
# --------------------------------------------------

def skill_similarity(resume_skills, job_skills):
    """
    Calculate the proportion of required supported skills
    found in the resume.
    """
    if not job_skills:
        return None

    matched = set(resume_skills) & set(job_skills)

    return len(matched) / len(set(job_skills)) * 100


# --------------------------------------------------
# FINAL MATCHING ALGORITHM
# --------------------------------------------------

def calculate_match(resume_text, job_description):
    """
    Hybrid score:
    50% semantic similarity
    30% skill coverage
    20% TF-IDF keyword similarity

    If no supported job skills are detected, redistribute
    the score between semantic and keyword similarity.
    """
    resume_text = clean_text(resume_text)
    job_description = clean_text(job_description)

    if not resume_text or not job_description:
        return 0.0

    semantic_score = semantic_similarity(
        resume_text,
        job_description
    )

    keyword_score = keyword_similarity(
        resume_text,
        job_description
    )

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    skills_score = skill_similarity(
        resume_skills,
        job_skills
    )

    if skills_score is None:
        final_score = (
            0.70 * semantic_score
            + 0.30 * keyword_score
        )
    else:
        final_score = (
            0.50 * semantic_score
            + 0.30 * skills_score
            + 0.20 * keyword_score
        )

    return round(max(0.0, min(100.0, final_score)), 2)


# --------------------------------------------------
# COMPLETE RESUME ANALYSIS
# --------------------------------------------------

def analyze_resume(resume_text, job_description):
    """Return the final score and skill comparison."""
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_description)

    matched_skills = sorted(
        set(resume_skills) & set(job_skills)
    )

    missing_skills = sorted(
        set(job_skills) - set(resume_skills)
    )

    score = calculate_match(
        resume_text,
        job_description
    )

    return {
        "score": score,
        "resume_skills": resume_skills,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills
    }
