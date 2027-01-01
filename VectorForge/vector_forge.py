import numpy as np
import json
from pathlib import Path


class VectorStore:

    def __init__(self, dimensions=None, folderPath="Vector_database", filePath="vector_storage.json"):
        self.folderPath = Path(folderPath)
        self.folderPath.mkdir(parents=True, exist_ok=True)

        # Keep backward-compatible filenames while adding binary .npz matrix storage
        self.meta_path = self.folderPath / filePath
        self.vec_path = self.folderPath / "vectors.npz"

        self.dimensions = dimensions
        self.ids = []                                      # Ordered list of vector IDs
        self.id_to_idx = {}                                # Fast O(1) ID -> row index lookup
        self.metadata = []                                 # Parallel list of metadata dicts
        self.matrix = np.empty((0, 0), dtype=np.float32)   # (N, D) float32 matrix

        self._load()

    def _load(self):
        if self.meta_path.exists() and self.vec_path.exists():
            with open(self.meta_path, "r") as f:
                data = json.load(f)
            self.ids = data.get("ids", [])
            self.metadata = data.get("metadata", [])
            self.dimensions = data.get("dimensions", None)
            self.id_to_idx = {vid: i for i, vid in enumerate(self.ids)}

            loaded = np.load(self.vec_path)
            self.matrix = loaded["vectors"].astype(np.float32)

    def _save(self):
        self.folderPath.mkdir(parents=True, exist_ok=True)
        with open(self.meta_path, "w") as f:
            json.dump(
                {
                    "dimensions": self.dimensions,
                    "ids": self.ids,
                    "metadata": self.metadata,
                },
                f,
            )
        np.savez(self.vec_path, vectors=self.matrix)

    def add(self, vector_id, vector, metadata=None, save=True):
        if vector_id in self.id_to_idx:
            print("Id already exists, nothing was added to the store")
            return

        vector = np.asarray(vector, dtype=np.float32)

        if vector.ndim != 1 or len(vector) == 0:
            raise ValueError("Vector must be a non-empty 1D array")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Enter a vector with valid values")

        if self.dimensions is None:
            self.dimensions = len(vector)
            self.matrix = vector.reshape(1, -1)
        elif len(vector) != self.dimensions:
            raise ValueError(f"Invalid Dimension of the Vector: expected {self.dimensions}, got {len(vector)}")
        else:
            self.matrix = np.vstack([self.matrix, vector])

        self.id_to_idx[vector_id] = len(self.ids)
        self.ids.append(vector_id)
        self.metadata.append(metadata)

        if save:
            self._save()

    def add_many(self, ids, vector_list, metadata=None):
        if len(set(ids)) != len(vector_list):
            raise ValueError("Invalid ID input")

        if metadata is None:
            metadata = [None] * len(ids)

        if len(metadata) != len(ids):
            raise ValueError("Invalid Metadata count")

        # Filter out existing IDs in one pass
        new_rows = [
            (vid, vctr, mtd)
            for vid, vctr, mtd in zip(ids, vector_list, metadata)
            if vid not in self.id_to_idx
        ]
        if not new_rows:
            return

        new_ids, new_vecs, new_meta = zip(*new_rows)
        batch_matrix = np.asarray(new_vecs, dtype=np.float32)

        if batch_matrix.ndim != 2 or batch_matrix.shape[1] == 0:
            raise ValueError("Vectors must be non-empty 1D arrays of equal length")

        if not np.all(np.isfinite(batch_matrix)):
            raise ValueError("Enter vectors with valid values")

        if self.dimensions is None:
            self.dimensions = batch_matrix.shape[1]
            self.matrix = batch_matrix
        elif batch_matrix.shape[1] != self.dimensions:
            raise ValueError(f"Invalid Dimension of the Vector: expected {self.dimensions}, got {batch_matrix.shape[1]}")
        else:
            self.matrix = np.vstack([self.matrix, batch_matrix])

        start_idx = len(self.ids)
        for offset, (vid, mtd) in enumerate(zip(new_ids, new_meta)):
            self.id_to_idx[vid] = start_idx + offset
            self.ids.append(vid)
            self.metadata.append(mtd)

        self._save()

    def get(self, vector_id):
        if vector_id not in self.id_to_idx:
            raise ValueError("Invalid Key/ Key not Found")

        idx = self.id_to_idx[vector_id]
        return {
            "id": vector_id,
            "vector": self.matrix[idx].tolist(),
            "dimensions": self.dimensions,
            "metadata": self.metadata[idx],
        }

    def get_multiple(self, id_list):
        return [self.get(vid) for vid in id_list]

    def get_page(self, offset=0, limit=50):
        slice_ids = self.ids[offset : offset + limit]
        return {
            vid: self.get(vid)
            for vid in slice_ids
        }

    def get_all(self):
        return {
            vid: {
                "id": vid,
                "vector": self.matrix[i].tolist(),
                "dimensions": self.dimensions,
                "metadata": self.metadata[i],
            }
            for i, vid in enumerate(self.ids)
        }

    def get_raw_vectors(self):
        """Fast helper for IVF.build(): returns {id: [floats]} directly."""
        return {
            vid: self.matrix[i].tolist()
            for i, vid in enumerate(self.ids)
        }

    def delete(self, vector_id, save=True):
        if vector_id not in self.id_to_idx:
            raise ValueError("Invalid Key/ Key not Found")

        idx = self.id_to_idx[vector_id]
        self.ids.pop(idx)
        self.metadata.pop(idx)
        self.matrix = np.delete(self.matrix, idx, axis=0)
        self.id_to_idx = {vid: i for i, vid in enumerate(self.ids)}

        if not self.ids:
            self.dimensions = None
            self.matrix = np.empty((0, 0), dtype=np.float32)

        if save:
            self._save()

    def delete_multiple(self, id_list):
        indices = sorted([self.id_to_idx[vid] for vid in id_list if vid in self.id_to_idx], reverse=True)
        if not indices:
            return

        for idx in indices:
            self.ids.pop(idx)
            self.metadata.pop(idx)
        self.matrix = np.delete(self.matrix, indices, axis=0)
        self.id_to_idx = {vid: i for i, vid in enumerate(self.ids)}

        if not self.ids:
            self.dimensions = None
            self.matrix = np.empty((0, 0), dtype=np.float32)

        self._save()

    def empty_database(self):
        self.ids = []
        self.id_to_idx = {}
        self.metadata = []
        self.dimensions = None
        self.matrix = np.empty((0, 0), dtype=np.float32)
        self._save()
