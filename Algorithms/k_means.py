import numpy as np

class K_means:
    def __init__(self):
        pass

    def _initialize_vectors(self, vector_list,k, seed=42):
        rng = np.random.default_rng(seed)
        n = len(vector_list)
        idx = rng.integers(0,n)
        centroids = [list(vector_list.values())[idx]]
        use_vector_list = np.asarray(list(vector_list.values()))
        for _ in range(k -1):
            use_centroids = np.asarray(centroids)
            diff = np.sum((use_vector_list[:,np.newaxis,:]-use_centroids)**2,axis = 2)
            min_sq_dists = np.min(diff,axis =1)
            total = np.sum(min_sq_dists)
            probs =min_sq_dists/total if total>0 else None

            new_centroid = rng.choice(use_vector_list, p= probs, axis=0)

            centroids.append(new_centroid)


        return centroids


    def _assign_clusters(self, vector_list, centroids,k):
        use_vector_list = np.asarray(list(vector_list.values()))
        use_centroids = np.asarray(centroids)
        sq_dists = np.sum(use_vector_list**2, axis =1,keepdims=True)
        sq_cent = np.sum(use_centroids**2, axis =1)

        dists = sq_dists+sq_cent - 2*(use_vector_list @ use_centroids.T)

        labels = np.argmin(dists,axis = 1)

        clusters = {cluster_id :{} for cluster_id in range(k)}

        for label, (id,vector) in zip(labels,vector_list.items()):
            clusters[label][id] = vector.tolist() if isinstance(vector,np.ndarray) else vector


        return clusters


    def _update_vectors(self, centroids_1, vector_list,k, max_iter = 100, tol = 1e-4):
        centroids = np.asarray(centroids_1, dtype= np.float64)
        clusters = self._assign_clusters(vector_list=vector_list, centroids=centroids, k=k)
        for i in range(max_iter):
            new_centroids = np.zeros_like(centroids)
            for cluster_id, cluster in clusters.items():
                if len(cluster) >0:
                    new_centroids[cluster_id] = np.mean(list(cluster.values()), axis =0)
                else:
                    new_centroids[cluster_id] = centroids[cluster_id]

            max_diff = np.max(np.linalg.norm(new_centroids-centroids,axis=1))

            centroids = new_centroids
            clusters = self._assign_clusters(vector_list=vector_list, centroids=centroids,k=k)

            if max_diff < tol:
                print("Converged after",i+1," Iterations")
                break

            

        return clusters, centroids.tolist()

    def fit(self,  vector_list, max_iter = 100, tol =1e-4, k=2):
        if k <1 :
            raise ValueError("k cannot be less than  1")
        if k > len(vector_list):
            raise ValueError("k cannot be greater than the length of the vector list")
        if not vector_list:
            raise ValueError("Input cannot be empty")
        centroids = self._initialize_vectors(vector_list,k)
        clusters,centroids= self._update_vectors(centroids_1=centroids, vector_list= vector_list, max_iter=max_iter, tol=tol,k=k)

        return clusters,centroids