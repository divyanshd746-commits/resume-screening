from __future__ import annotations

import re
import os
from typing import Dict, List

import numpy as np

try:
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:  # pragma: no cover - optional at runtime
    cosine_similarity = None

from models.embeddings import EmbeddingService, FaissIndexer
from utils.llm_analyzer import LLMAnalyzer
from utils.parser import extract_skills


MAX_LLM_ANALYSIS_CANDIDATES = int(os.getenv("MAX_LLM_ANALYSIS_CANDIDATES", "25"))


def normalize_score(raw_similarity: float) -> int:
    """Map cosine similarity to a user-friendly 0-100 score."""
    clipped = max(0.0, min(1.0, raw_similarity))
    return int(round(clipped * 100))


def extract_experience_years(text: str) -> int:
    """
    Pull a coarse experience estimate from free text.
    This is intentionally simple and explainable for beginner-friendly code.
    """
    patterns = [
        r"(\d+)\+?\s+years? of experience",
        r"experience[:\s]+(\d+)\+?\s+years?",
        r"(\d+)\+?\s+years? in",
    ]
    lowered = text.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            return int(match.group(1))
    return 0


def process_job_description(job_description: str) -> Dict[str, object]:
    skills = extract_skills(job_description)
    experience_years = extract_experience_years(job_description)
    keywords = sorted(set(re.findall(r"\b[a-zA-Z][a-zA-Z\-\+\.]{2,}\b", job_description.lower())))
    return {
        "skills": skills,
        "experience_years": experience_years,
        "keywords": keywords[:75],
    }


def keyword_overlap(job_description: str, resume_text: str) -> float:
    jd_words = set(re.findall(r"\b[a-zA-Z][a-zA-Z\-\+\.]{2,}\b", job_description.lower()))
    resume_words = set(re.findall(r"\b[a-zA-Z][a-zA-Z\-\+\.]{2,}\b", resume_text.lower()))
    if not jd_words:
        return 0.0
    return len(jd_words & resume_words) / len(jd_words)


def skill_match_ratio(jd_skills: List[str], resume_skills: List[str]) -> float:
    if not jd_skills:
        return 0.0
    return len(set(jd_skills) & set(resume_skills)) / len(set(jd_skills))


def score_resumes(job_description: str, resumes: List[Dict[str, str]]) -> List[Dict[str, object]]:
    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")
    if not resumes:
        raise ValueError("At least one resume is required.")

    jd_profile = process_job_description(job_description)
    embedder = EmbeddingService()
    llm_analyzer = LLMAnalyzer()

    enriched_jd = build_embedding_text(job_description, jd_profile["skills"], int(jd_profile["experience_years"]))
    enriched_resumes = [
        build_embedding_text(resume["text"], extract_skills(resume["text"]), extract_experience_years(resume["text"]))
        for resume in resumes
    ]

    corpus = [enriched_jd] + enriched_resumes
    embedding_result = embedder.fit_transform(corpus)
    vectors = embedding_result.vectors.astype("float32")
    jd_vector = vectors[0].reshape(1, -1)
    resume_vectors = vectors[1:]

    faiss_indexer = FaissIndexer()
    faiss_indexer.build(resume_vectors)

    semantic_scores = compute_ranked_semantic_scores(jd_vector, resume_vectors, faiss_indexer).flatten()
    results: List[Dict[str, object]] = []
    candidate_metrics: List[Dict[str, object]] = []

    for index, resume in enumerate(resumes):
        resume_skills = extract_skills(resume["text"])
        keyword_score = keyword_overlap(job_description, resume["text"])
        skill_score = skill_match_ratio(jd_profile["skills"], resume_skills)

        experience_required = int(jd_profile["experience_years"])
        experience_found = extract_experience_years(resume["text"])
        experience_score = 1.0
        if experience_required > 0:
            experience_score = min(experience_found / max(experience_required, 1), 1.0)

        title_score = title_alignment_score(job_description, resume["text"])
        semantic_score = calibrate_semantic_score(float(semantic_scores[index]), skill_score)

        combined_similarity = (
            semantic_score * 0.65
            + skill_score * 0.2
            + keyword_score * 0.1
            + experience_score * 0.03
            + title_score * 0.02
        )
        score = normalize_score(float(combined_similarity))

        candidate_metrics.append(
            {
                "candidate_name": resume["candidate_name"],
                "score": score,
                "semantic_score": round(semantic_score, 4),
                "skill_score": round(skill_score, 4),
                "keyword_score": round(keyword_score, 4),
                "experience_score": round(experience_score, 4),
                "title_score": round(title_score, 4),
                "matched_skills": _highlight_keywords(jd_profile["skills"], resume_skills),
                "resume_excerpt": resume["text"][:500],
                "resume_text": resume["text"],
                "embedding_model": embedding_result.model_name,
            }
        )

    candidate_metrics.sort(key=lambda item: item["score"], reverse=True)

    for rank, candidate in enumerate(candidate_metrics, start=1):
        analysis = llm_analyzer.analyze(
            job_description,
            str(candidate["resume_text"]),
            int(candidate["score"]),
            use_rules_only=rank > MAX_LLM_ANALYSIS_CANDIDATES,
        )
        result = {
            "candidate_name": candidate["candidate_name"],
            "score": candidate["score"],
            "strengths": analysis["strengths"],
            "gaps": analysis["gaps"],
            "recommendation": analysis["recommendation"],
            "matched_skills": candidate["matched_skills"],
            "resume_excerpt": candidate["resume_excerpt"],
            "embedding_model": candidate["embedding_model"],
            "score_breakdown": {
                "semantic": candidate["semantic_score"],
                "skills": candidate["skill_score"],
                "keywords": candidate["keyword_score"],
                "experience": candidate["experience_score"],
                "title_alignment": candidate["title_score"],
            },
        }
        result["rank"] = rank
        results.append(result)
    return results


def _highlight_keywords(jd_skills: List[str], resume_skills: List[str]) -> List[str]:
    return sorted(set(jd_skills) & set(resume_skills))


def compute_cosine_similarity(jd_vector: np.ndarray, resume_vectors: np.ndarray) -> np.ndarray:
    if cosine_similarity is not None:
        return cosine_similarity(jd_vector, resume_vectors)

    jd_norm = np.linalg.norm(jd_vector, axis=1, keepdims=True)
    resume_norm = np.linalg.norm(resume_vectors, axis=1, keepdims=True).T
    denominator = np.maximum(jd_norm * resume_norm, 1e-12)
    similarities = np.dot(jd_vector, resume_vectors.T) / denominator
    return similarities


def compute_ranked_semantic_scores(
    jd_vector: np.ndarray,
    resume_vectors: np.ndarray,
    faiss_indexer: FaissIndexer,
) -> np.ndarray:
    if resume_vectors.size == 0:
        return np.array([], dtype="float32")
    if faiss_indexer.available and faiss_indexer.index is not None:
        indices, scores = faiss_indexer.search(jd_vector[0], top_k=resume_vectors.shape[0])
        ranked = np.zeros(resume_vectors.shape[0], dtype="float32")
        for index, score in zip(indices, scores):
            if index >= 0:
                ranked[index] = max(float(score), 0.0)
        return ranked
    return compute_cosine_similarity(jd_vector, resume_vectors).flatten().astype("float32")


def build_embedding_text(text: str, skills: List[str], experience_years: int) -> str:
    enriched_sections = [text]
    if skills:
        enriched_sections.append("Key skills: " + ", ".join(skills))
    if experience_years > 0:
        enriched_sections.append(f"Experience: {experience_years} years")
    return "\n".join(enriched_sections)


def calibrate_semantic_score(semantic_score: float, skill_score: float) -> float:
    semantic_score = max(0.0, min(1.0, semantic_score))
    if skill_score == 0:
        return semantic_score * 0.85
    return min(1.0, semantic_score * 0.9 + skill_score * 0.1)


def title_alignment_score(job_description: str, resume_text: str) -> float:
    jd_lines = [line.strip().lower() for line in job_description.splitlines() if line.strip()]
    resume_lines = [line.strip().lower() for line in resume_text.splitlines() if line.strip()]
    if not jd_lines or not resume_lines:
        return 0.0

    jd_title = jd_lines[0]
    for line in resume_lines[:6]:
        if jd_title in line or line in jd_title:
            return 1.0
    return 0.0
