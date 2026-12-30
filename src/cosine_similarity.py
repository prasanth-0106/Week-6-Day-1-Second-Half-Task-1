import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity


def cosine_similarity(a, b):
    """Return cosine similarity for two one-dimensional vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be one-dimensional vectors.")
    if a.shape != b.shape:
        raise ValueError("Both vectors must have the same length.")

    norm_product = np.linalg.norm(a) * np.linalg.norm(b)
    if norm_product == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")

    return float(np.dot(a, b) / norm_product)


def main():
    tests = [
        ([1, 2, 3], [2, 4, 6]),
        ([1, 0], [0, 1]),
        ([1, 0], [-1, 0]),
    ]

    print("Cosine similarity from scratch")
    for a, b in tests:
        own = cosine_similarity(a, b)
        reference = float(sklearn_cosine_similarity([a], [b])[0, 0])
        print(f"{a} vs {b} -> {own:.1f} | sklearn -> {reference:.1f}")

    a = np.array([1.0, 2.0, 3.0])
    b = np.array([2.0, 4.0, 6.0])
    a_normalized = a / np.linalg.norm(a)
    b_normalized = b / np.linalg.norm(b)

    print("\\nNormalized-vector check")
    print(f"dot(normalized a, normalized b) = {np.dot(a_normalized, b_normalized):.6f}")
    print(f"cosine_similarity(a, b)          = {cosine_similarity(a, b):.6f}")

    print("\\nExplanation")
    print("Cosine similarity measures direction, not magnitude. Scaling a non-zero")
    print("vector does not change its direction, so its cosine similarity stays the same.")
    print("This is useful for text embeddings when document length or word count should")
    print("not dominate semantic similarity. It may be less suitable when magnitude")
    print("itself carries useful information, such as strength or frequency.")
    print("For unit-normalized vectors, cosine similarity equals their dot product.")


if __name__ == "__main__":
    main()
