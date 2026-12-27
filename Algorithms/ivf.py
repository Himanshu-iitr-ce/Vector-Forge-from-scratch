from Algorithms.k_means import K_means
from VectorForge.distance import distance_stategies
import json 
from pathlib import Path

strats = distance_stategies()
available_metrics = {
    "euclidean" : strats.euclidean_distance,
    "dot" : strats.dot_product,
    "cosine" : strats.cosine_similarity
}

class IVF:
    def __init__(self):
        pass

    def build(self, vector_dict, max_iter= 100, tolerance = 1e-4,nlist=2, fileDirectory= "Vector_database", fileName = "ivf_vectors"):
        filepath = Path(fileDirectory)/fileName
        if filepath.exists():
            filepath.unlink()
        existing_vectors= {}

        if filepath.exists():
            with open(filepath, "r") as f:
                existing_data = json.load(f)
                for cluster in existing_data.get("clusters",{}).values():
                    existing_vectors.update(cluster)

        new_vectors = {
        vec_id: vec
        for vec_id, vec in vector_dict.items()
        if vec_id not in existing_vectors
        }

        if not new_vectors:
            print("All vectors already exist in the database. Skipping build.")
            return

        combined_vectors = {**existing_vectors, **new_vectors}
        
        kmeans= K_means()
        clusters,centroids = kmeans.fit(k=nlist, vector_list=combined_vectors, tol=tolerance, max_iter=max_iter)
        data = {"centroids" : centroids, "clusters" : clusters}
        Path(fileDirectory).mkdir(parents=True, exist_ok=True)
        

        with open (filepath, "w") as f:
            json.dump(data,f, indent=2)

    def search(self, query, nprobe,top_k,strategy = "cosine", searchDirectory = "Vector_database", searchFile= "ivf_vectors"):
        if not Path(searchDirectory).exists():
            raise ValueError("Directory does not exist")
        filePath = Path(searchDirectory)/searchFile

        if not filePath.exists():
            raise ValueError("File does not exist")

        if strategy not in list(available_metrics.keys()):
            raise ValueError(f"Please select a strateyg from {list(available_metrics.keys())}")

        if nprobe<=0:
            raise ValueError("Invalid input for nprobe")

        if top_k <0:
            raise ValueError("Invalid input for top_k")

        with open (filePath, "r") as f:
            data = json.load(f)

        centroid_vectors = data["centroids"]
        clusters = data["clusters"]
        if not centroid_vectors:
            raise ValueError("There are no vectors in the database")
        if len(query) != len(centroid_vectors[0]):
            raise ValueError("Invalid Query")

        func = available_metrics[strategy]
        sort_order = False if strategy == "euclidean" else True
        score_clusters = {}
        for id,vector in enumerate(centroid_vectors):
            score = float(func(query, vector))
            score_clusters[id] = score

        sorted_scores = dict(sorted(score_clusters.items(), key = lambda x:x[1], reverse= sort_order)[:nprobe])

        all_scores = {}
        vector_dict = {}
        for id,centroid in sorted_scores.items():
            for vector_id,vector in clusters[str(id)].items():
                score = float(func(query, vector))
                all_scores[vector_id] = score
                vector_dict[vector_id] = vector

        
        sorted_vector_scores = dict(sorted(all_scores.items(),key = lambda x: x[1], reverse= sort_order)[:top_k])

        result = {}
        for id, score in sorted_vector_scores.items():
            result[id] = {"vector" : vector_dict[id], "score" : score}

        return result
    