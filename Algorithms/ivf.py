import numpy as np
import json
from pathlib import Path
from Algorithms.k_means import K_means


class IVF:
    def __init__(self):
        # In-memory cache so search() doesn't re-read disk on every query
        self._cached_key = None
        self._cached_data = None

    def _compute_scores(self, query_vec: np.ndarray, matrix: np.ndarray, strategy: str) -> np.ndarray:
        """Vectorized distance/similarity across an (N, D) float32 matrix at once."""
        if strategy == "dot":
            return matrix @ query_vec

        if strategy == "cosine":
            q_norm = np.linalg.norm(query_vec)
            m_norms = np.linalg.norm(matrix, axis=1)
            denom = np.maximum(m_norms * q_norm, 1e-12)
            return (matrix @ query_vec) / denom

        if strategy == "euclidean":
            # Fast ||a - b|| using squared expansion or direct norm
            diff = matrix - query_vec
            return np.linalg.norm(diff, axis=1)

        raise ValueError("Strategy must be 'euclidean', 'cosine', or 'dot'")

    def _save_index(self, filepath: Path, centroids: np.ndarray, cluster_ids: dict, cluster_matrices: dict):
        """Saves binary .npz matrices + lightweight JSON ID mapping."""
        npz_path = filepath.with_suffix(".npz")

        arrays_to_save = {"centroids": centroids.astype(np.float32)}
        for cid, mat in cluster_matrices.items():
            arrays_to_save[f"cluster_{cid}"] = mat.astype(np.float32)

        np.savez(npz_path, **arrays_to_save)

        # Keep filepath ('Vector_database/ivf_vectors') as lightweight IDs metadata
        with open(filepath, "w") as f:
            json.dump({"cluster_ids": cluster_ids}, f)

        # Invalidate cache so next search loads the fresh build
        self._cached_key = None
        self._cached_data = None

    def _load_index(self, filepath: Path):
        npz_path = filepath.with_suffix(".npz")
        if not filepath.exists() or not npz_path.exists():
            raise ValueError("IVF index files do not exist. Build the index first.")

        # Return cached matrices if already loaded from this path
        mtime = npz_path.stat().st_mtime
        cache_key = (str(filepath.resolve()), mtime)
        if self._cached_key == cache_key and self._cached_data is not None:
            return self._cached_data

        with open(filepath, "r") as f:
            meta = json.load(f)

        cluster_ids = meta.get("cluster_ids", {})
        loaded = np.load(npz_path)

        centroids = loaded["centroids"].astype(np.float32)
        cluster_matrices = {}
        for cid in cluster_ids.keys():
            key = f"cluster_{cid}"
            if key in loaded:
                cluster_matrices[cid] = loaded[key].astype(np.float32)
            else:
                cluster_matrices[cid] = np.empty((0, centroids.shape[1]), dtype=np.float32)

        self._cached_key = cache_key
        self._cached_data = (centroids, cluster_ids, cluster_matrices)
        return self._cached_data

    def build(self, vector_dict, max_iter=100, tolerance=1e-4, nlist=2, fileDirectory="Vector_database", fileName="ivf_vectors"):
        Path(fileDirectory).mkdir(parents=True, exist_ok=True)
        filepath = Path(fileDirectory) / fileName

        existing_vectors = {}
        if filepath.exists() and filepath.with_suffix(".npz").exists():
            _, old_ids, old_mats = self._load_index(filepath)
            for cid, id_list in old_ids.items():
                mat = old_mats.get(cid)
                if mat is not None and len(id_list) > 0:
                    for vid, row in zip(id_list, mat):
                        existing_vectors[vid] = row.tolist()

        new_vectors = {
            vec_id: vec
            for vec_id, vec in vector_dict.items()
            if vec_id not in existing_vectors
        }

        if not new_vectors:
            print("All vectors already exist in the database. Skipping build.")
            return

        combined_vectors = {**existing_vectors, **new_vectors}
        dim = len(next(iter(combined_vectors.values())))

        kmeans = K_means()
        clusters, centroids = kmeans.fit(
            k=nlist,
            vector_list=combined_vectors,
            tol=tolerance,
            max_iter=max_iter
        )

        centroids_arr = np.asarray(centroids, dtype=np.float32)
        cluster_ids = {}
        cluster_matrices = {}

        for cid_str, vec_map in clusters.items():
            ids = list(vec_map.keys())
            cluster_ids[str(cid_str)] = ids
            if ids:
                cluster_matrices[str(cid_str)] = np.asarray(list(vec_map.values()), dtype=np.float32)
            else:
                cluster_matrices[str(cid_str)] = np.empty((0, dim), dtype=np.float32)

        self._save_index(filepath, centroids_arr, cluster_ids, cluster_matrices)

    def search(self, query, nprobe, top_k, strategy="cosine", searchDirectory="Vector_database", searchFile="ivf_vectors"):
        if not Path(searchDirectory).exists():
            raise ValueError("Directory does not exist")

        filepath = Path(searchDirectory) / searchFile
        if strategy not in ("euclidean", "dot", "cosine"):
            raise ValueError("Please select a strategy from ['euclidean', 'dot', 'cosine']")
        if nprobe <= 0:
            raise ValueError("Invalid input for nprobe")
        if top_k < 0:
            raise ValueError("Invalid input for top_k")

        centroids, cluster_ids, cluster_matrices = self._load_index(filepath)

        if len(centroids) == 0:
            raise ValueError("There are no vectors in the database")

        query_vec = np.asarray(query, dtype=np.float32)
        if query_vec.ndim != 1 or len(query_vec) != centroids.shape[1]:
            raise ValueError(f"Invalid Query: expected {centroids.shape[1]}D vector")

        if top_k == 0:
            return {}

        # 1. Score all centroids at once in NumPy
        centroid_scores = self._compute_scores(query_vec, centroids, strategy)
        if strategy == "euclidean":
            probed_cids = np.argsort(centroid_scores)[:nprobe]
        else:
            probed_cids = np.argsort(centroid_scores)[::-1][:nprobe]

        # 2. Gather candidate vectors from the top `nprobe` clusters
        candidate_ids = []
        candidate_blocks = []
        for cid in probed_cids:
            cid_str = str(int(cid))
            ids = cluster_ids.get(cid_str, [])
            mat = cluster_matrices.get(cid_str)
            if ids and mat is not None and len(mat) > 0:
                candidate_ids.extend(ids)
                candidate_blocks.append(mat)

        if not candidate_blocks:
            return {}

        candidate_matrix = np.vstack(candidate_blocks)

        # 3. Score all candidates in one vectorized pass & take top_k
        scores = self._compute_scores(query_vec, candidate_matrix, strategy)
        k = min(top_k, len(scores))

        if strategy == "euclidean":
            top_indices = np.argsort(scores)[:k]
        else:
            top_indices = np.argsort(scores)[::-1][:k]

        result = {}
        for idx in top_indices:
            vid = candidate_ids[int(idx)]
            result[vid] = {
                "vector": candidate_matrix[int(idx)].tolist(),
                "score": float(scores[int(idx)]),
            }

        return result
