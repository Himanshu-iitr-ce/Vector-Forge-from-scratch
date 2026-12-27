import numpy as np
import json
from pathlib import Path



class VectorStore:

    def __init__(self, dimensions = None, folderPath = "Vector_database", filePath = "vector_storage.json"):
        self.vectors = {}
        self.folderPath = Path(folderPath)
        self.filepath = self.folderPath/ filePath 
        self.dimensions = dimensions
        self.folderPath.mkdir(parents=True, exist_ok= True)

        if not self.filepath.exists():
            self._save()

        self._load()

        if self.dimensions is None and self.vectors:
            first_vector = next(iter(self.vectors.values()))
            self.dimensions = len(first_vector)

    def _load(self):
        if self.filepath.exists():
            with open (self.filepath,"r") as f:
                data = json.load(f)
                for id, item in data.items():
                    item["vector"] = np.asarray(item["vector"], dtype = np.float64)
                self.vectors = data

    def _save(self):
        self.folderPath.mkdir(parents=True, exist_ok=True)
        serializable = {vec_id :{**item, "vector":item["vector"].tolist()}
                        for vec_id, item in self.vectors.items()}
        with open(self.filepath, "w") as f:
            json.dump(serializable,f,indent=2)

    def add(self, vector_id, vector , metadata = None, save = True):

        if vector_id in self.vectors:
            print("Id already exists, nothing was added to the store")
            return

        vector = np.asarray(vector, dtype = np.float64)

        if vector.ndim != 1 or len(vector) != self.dimensions :
            raise ValueError("Invalid Dimension of the Vector")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Enter a vector with valid values")

        self.vectors[vector_id] = {
            "id" : vector_id,
            "vector" : vector,
            "dimensions" : self.dimensions,
            "metadata" : metadata
            }
        if save:
            self._save()

    def add_many(self ,ids, vector_list, metadata = None):

        if len(set(ids)) != len(vector_list):
            raise ValueError("Invalid ID input")

        if metadata is None:
            metadata = [None] * len(ids)

        if len(metadata) != len(ids):
            raise ValueError("Invalid Metadata count")

        for id,vctr, mtd in zip(ids,vector_list,metadata):
            self.add(id, vctr,mtd,False)
        self._save()


    def get(self,vector_id):
        if vector_id not in self.vectors.keys():
            raise ValueError("Invalid Key/ Key not Found")

        return self.vectors[vector_id]

    def get_multiple(self, id_list):
        vectors = []
        for id in id_list:
            vectors.append(self.get(id))
        return vectors

    def get_all(self):
        return self.vectors


    def delete(self, vector_id, save = True):
        if vector_id not in self.vectors.keys():
            raise ValueError("Invalid Key/ Key not Found")

        del self.vectors[vector_id]
        if save:
            self._save()

    def delete_multiple(self, id_list):
        for id in id_list:
            self.delete(id,False)
        self._save()

    def empty_database(self):
        self.vectors={}
        self._save()
