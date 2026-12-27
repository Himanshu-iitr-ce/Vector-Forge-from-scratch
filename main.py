from VectorForge.vector_forge import VectorStore
from Algorithms.ivf import IVF
from VectorForge.brute_force import search
ivf = IVF()

store = VectorStore()
store.empty_database()
vectors = [[1,2,3,4],[5,6,7,8]]
ids= ["A","B"]
store.add_many(ids, vectors)
data = store.get_all()
query = [1,1,1,1]
vector_dict = {id:inner["vector"] for id,inner in data.items()}

ivf.build(vector_dict=vector_dict,nlist =2, max_iter=100)
print(ivf.search(query=query, nprobe=1,top_k=10))








