from VectorForge.brute_force import search
from VectorForge.vector_forge import VectorStore

store = VectorStore(dimensions=4)

vector_list = vectors_str = [
  [0.12, 0.85, 0.34, 0.67],
  [0.91, 0.23, 0.45, 0.11],
  [0.54, 0.62, 0.19, 0.88],
  [0.33, 0.41, 0.76, 0.29],
  [0.78, 0.14, 0.92, 0.53],
  [0.05, 0.97, 0.21, 0.64],
  [0.66, 0.38, 0.50, 0.72],
  [0.44, 0.81, 0.15, 0.39],
  [0.89, 0.09, 0.61, 0.47],
  [0.27, 0.55, 0.83, 0.18],
  [0.71, 0.49, 0.28, 0.94],
  [0.16, 0.73, 0.65, 0.31],
  [0.82, 0.36, 0.42, 0.59],
  [0.39, 0.90, 0.11, 0.77],
  [0.58, 0.25, 0.96, 0.14],
  [0.95, 0.68, 0.33, 0.42],
  [0.21, 0.12, 0.74, 0.86],
  [0.47, 0.79, 0.52, 0.23],
  [0.63, 0.31, 0.87, 0.69],
  [0.10, 0.54, 0.39, 0.91]
]

ids_str = [
  "vec_01",
  "vec_02",
  "vec_03",
  "vec_04",
  "vec_05",
  "vec_06",
  "vec_07",
  "vec_08",
  "vec_09",
  "vec_10",
  "vec_11",
  "vec_12",
  "vec_13",
  "vec_14",
  "vec_15",
  "vec_16",
  "vec_17",
  "vec_18",
  "vec_19",
  "vec_20"
]


store.add_many(ids_str,vector_list)

query = [0.25,0.21,0.65,0.63]
results = search(store ,query, k =3, strategy="euclidean")

print(results)


