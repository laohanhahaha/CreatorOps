"""Evaluation datasets for Creator Ops RAG ablations."""

from .creator_ai_v1_corpus import DOCUMENTS, VIDEOS
from .creator_ai_v1_queries import EVAL_QUERIES, EvalQuery

__all__ = ["DOCUMENTS", "EVAL_QUERIES", "VIDEOS", "EvalQuery"]
