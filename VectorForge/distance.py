import numpy as np

class distance_stategies:
    def __init__(self):
        pass

    def validity_check(self, a, b):

        if(len(a) != len(b)):
            raise ValueError("Invalid Dimensions")

        if not np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            raise ValueError("Invalid values")

    def euclidean_distance(self, a_1, b_1):
        self.validity_check(a_1,b_1)
        a= np.asarray(a_1, dtype=np.float64)
        b= np.asarray(b_1,dtype=np.float64)
        return np.linalg.norm(a-b)

    def dot_product(self, a_1, b_1):
        self.validity_check(a_1,b_1)
        a= np.asarray(a_1, dtype=np.float64)
        b= np.asarray(b_1,dtype=np.float64)
        return a @ b

    def cosine_similarity(self, a_1, b_1):
        self.validity_check(a_1,b_1)

        a= np.asarray(a_1, dtype=np.float64)
        b= np.asarray(b_1,dtype=np.float64)

        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return (a @ b)/(norm_a * norm_b)

