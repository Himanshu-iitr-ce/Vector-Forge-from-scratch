import numpy as np
import requests
import time

API_URL = "http://127.0.0.1:8000"
NUM_VECTORS = 100_000
DIM = 64
NUM_CLUSTERS = 10
BATCH_SIZE = 5_000

# 0. Clear existing database so dimensions reset cleanly to 64
requests.delete(f"{API_URL}/delete/all").raise_for_status()

# 1. Generate 100,000 normalized 64D vectors across 10 clusters
rng = np.random.default_rng(42)
centers = rng.normal(0, 1.0, size=(NUM_CLUSTERS, DIM)).astype(np.float32)
labels = rng.integers(0, NUM_CLUSTERS, size=NUM_VECTORS)
vectors = centers[labels] + rng.normal(0, 0.15, size=(NUM_VECTORS, DIM)).astype(np.float32)
vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
vectors = vectors.round(5)

domains = ["space", "cooking", "fitness", "finance", "music", "gaming", "medicine", "history", "coding", "travel"]

# 2. Benchmark Batch Ingestion
t0 = time.perf_counter()
for offset in range(0, NUM_VECTORS, BATCH_SIZE):
    end = min(offset + BATCH_SIZE, NUM_VECTORS)
    batch = [
        {
            "id": f"vec_{i:06d}",
            "vector": vectors[i].tolist(),
            "metadata": {"domain": domains[labels[i]], "cluster_id": int(labels[i])}
        }
        for i in range(offset, end)
    ]
    requests.post(f"{API_URL}/add_vectors", json={"vector_list": batch}).raise_for_status()
ingest_time = time.perf_counter() - t0
print(f"[1/3] Ingested {NUM_VECTORS:,} vectors in {ingest_time:.2f}s ({NUM_VECTORS / ingest_time:,.0f} vec/s)")

# 3. Benchmark IVF Index Build (nlist=256 ~ sqrt(100,000))
t1 = time.perf_counter()
build_res = requests.post(
    f"{API_URL}/ivf/build",
    json={"vector_dict": {}, "nlist": 256, "tolerance": 1e-4, "max_iter": 50}
)
build_res.raise_for_status()
build_time = time.perf_counter() - t1
print(f"[2/3] Built IVF index (nlist=256) in {build_time:.2f}s")

# 4. Benchmark Search Latency (average over 20 queries, nprobe=8, top_k=5)
sample_query = vectors[0].tolist()
# Warm-up query (loads .npz into memory cache)
requests.post(f"{API_URL}/ivf/search", json={"query": sample_query, "nprobe": 8, "top_k": 5, "strategy": "cosine"}).raise_for_status()

latencies_ms = []
for i in range(20):
    q = vectors[i * 100].tolist()
    ts = time.perf_counter()
    res = requests.post(
        f"{API_URL}/ivf/search",
        json={"query": q, "nprobe": 8, "top_k": 5, "strategy": "cosine"}
    )
    res.raise_for_status()
    latencies_ms.append((time.perf_counter() - ts) * 1000)

print(f"[3/3] Average search latency (nprobe=8, top_k=5): {np.mean(latencies_ms):.2f} ms (min: {np.min(latencies_ms):.2f} ms)")
print("\nSample 64D Query Vector to paste into Stage 3 UI:")
print(sample_query)
