from .base import ComparisonView, Similarity, SimilarityResult
from .embedding import CosineSimilarity, SquaredEuclideanSimilarity


def build_similarity(config, *, task="graph_classification") -> Similarity:
    """Construct the configured embedding similarity geometry."""
    if task not in ("graph_classification", "node_classification"):
        raise ValueError(f"Invalid task: {task}")

    if config.type == "cosine":
        return CosineSimilarity(task=task)

    if config.type == "sqeuclidean":
        return SquaredEuclideanSimilarity(task=task)

    raise ValueError(f"Unsupported similarity type: {config.type}")
