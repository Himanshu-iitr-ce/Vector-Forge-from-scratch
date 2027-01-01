import numpy as np


class K_means:
    def __init__(self):
        pass

    def _initialize_vectors(self, vectors: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
        """O(N * k * D) K-means++ initialization using O(N) memory instead of a 3D array."""
        rng = np.random.default_rng(seed)
        n, d = vectors.shape

        centroids = np.empty((k, d), dtype=np.float32)
        first_idx = int(rng.integers(0, n))
        centroids[0] = vectors[first_idx]

        # Track closest squared distance to any chosen centroid so far
        min_sq_dists = np.sum((vectors - centroids[0]) ** 2, axis=1)

        for c in range(1, k):
            total = float(np.sum(min_sq_dists))
            if total > 0:
                probs = min_sq_dists / total
                next_idx = int(rng.choice(n, p=probs))
            else:
                next_idx = int(rng.integers(0, n))

            centroids[c] = vectors[next_idx]

            if c < k - 1:
                new_sq_dists = np.sum((vectors - centroids[c]) ** 2, axis=1)
                min_sq_dists = np.minimum(min_sq_dists, new_sq_dists)

        return centroids

    def _assign_labels(self, vectors: np.ndarray, sq_norms: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """Fast vectorized nearest-centroid assignment returning 1D integer labels."""
        sq_cent = np.sum(centroids ** 2, axis=1)
        dists = sq_norms + sq_cent - 2.0 * (vectors @ centroids.T)
        return np.argmin(dists, axis=1)

    def _update_vectors(self, centroids: np.ndarray, vectors: np.ndarray, k: int, max_iter: int = 100, tol: float = 1e-4):
        sq_norms = np.sum(vectors ** 2, axis=1, keepdims=True)
        labels = self._assign_labels(vectors, sq_norms, centroids)

        for i in range(max_iter):
            new_centroids = np.zeros_like(centroids)
            counts = np.bincount(labels, minlength=k)

            # Fast vectorized centroid sums via np.add.at
            np.add.at(new_centroids, labels, vectors)

            non_empty = counts > 0
            new_centroids[non_empty] /= counts[non_empty, None]
            new_centroids[~non_empty] = centroids[~non_empty]

            max_diff = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
            centroids = new_centroids
            labels = self._assign_labels(vectors, sq_norms, centroids)

            if max_diff < tol:
                print(f"Converged after {i + 1} iterations")
                break

        return labels, centroids

    def fit(self, vector_list, max_iter=100, tol=1e-4, k=2):
        if not vector_list:
            raise ValueError("Input cannot be empty")
        if k < 1:
            raise ValueError("k cannot be less than 1")
        if k > len(vector_list):
            raise ValueError("k cannot be greater than the length of the vector list")

        # Convert dict -> NumPy matrix once up front
        ids = list(vector_list.keys())
        vectors = np.asarray(list(vector_list.values()), dtype=np.float32)

        centroids = self._initialize_vectors(vectors, k)
        labels, centroids = self._update_vectors(
            centroids=centroids,
            vectors=vectors,
            k=k,
            max_iter=max_iter,
            tol=tol,
        )

        # Build output dictionary once after convergence
        clusters = {cluster_id: {} for cluster_id in range(k)}
        vec_lists = vectors.tolist()
        for label, vid, vec in zip(labels.tolist(), ids, vec_lists):
            clusters[label][vid] = vec

        return clusters, centroids.tolist()
