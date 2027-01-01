from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Literal, Any
from VectorForge.vector_forge import VectorStore
from Algorithms.ivf import IVF
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import numpy as np


ivf_index = IVF()
store = VectorStore()
app = FastAPI(title="VecForge Vector Database")

IVF_Path = Path("Vector_database")/"ivf_vectors"

# 1. Enable CORS so your HTML/JS frontend can talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class SeedRequest(BaseModel):
    count: int = Field(..., gt=0, le=200_000)
    dimensions: int = Field(default=64, gt=0, le=2048)

class Ind_Vector(BaseModel):
    id: str
    vector: List[float]
    metadata: Dict[str, Any] = {}

class Vector_Data(BaseModel):
    vector_list: List[Ind_Vector]  # Fixed '=' to ':'

class BuildRequest(BaseModel):
    vector_dict: dict[str, list[float]] ={}
    max_iter: int = Field(default=100, gt=0)
    tolerance: float = Field(default=1e-4, gt=0)
    nlist: int = Field(default=2, gt=0)
    fileDirectory: str = "Vector_database"
    fileName: str = "ivf_vectors"

class SearchRequest(BaseModel):
    query: list[float]
    nprobe: int = Field(default=1, gt=0)
    top_k: int = Field(default=5, ge=0)
    strategy: Literal['euclidean', 'cosine', 'dot'] = 'cosine'  # Fixed '=' to ':' and added default
    searchDirectory: str = "Vector_database"
    searchFile: str = "ivf_vectors"


@app.get("/vectors")
def get_vectors_paginated(offset: int = 0, limit: int = 20):
    return {
        "count": len(store.ids),
        "offset": offset,
        "limit": limit,
        "vectors": store.get_page(offset=offset, limit=limit),
        "index_exists": IVF_Path.exists(),
    }



@app.post("/add_vector")
def add_vector(item: Ind_Vector):
    store.add(item.id, item.vector, item.metadata)
    return {"message": "Vector added successfully"}

@app.post("/add_vectors")
def add_vectors(item: Vector_Data):
    id_list = [lt.id for lt in item.vector_list]
    vct_list = [lt.vector for lt in item.vector_list]
    mtd_list = [lt.metadata for lt in item.vector_list]

    store.add_many(id_list, vct_list, mtd_list)
    return {"message": f"Added {len(item.vector_list)} items"}

@app.get("/search/{vector_id}")
def get_vector(vector_id: str):
    try:
        return store.get(vector_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/delete/all")
def del_all():
    store.empty_database()
    if IVF_Path.exists():
        IVF_Path.unlink()
    return {"message": "Database Emptied"}

@app.delete("/delete/{vector_id}")
def del_vector(vector_id: str):
    store.delete(vector_id=vector_id)
    if IVF_Path.exists():
        IVF_Path.unlink()
    return {"message": f"Vector {vector_id} successfully deleted. IVF index vectors have been reset. Build again before searching."}


@app.post("/ivf/build")
def build_ivf(req: BuildRequest):
    try:
        vec_dict = req.vector_dict if req.vector_dict else store.get_raw_vectors()
        if not vec_dict:
            raise ValueError("No vectors in store to build index")

        ivf_index.build(
            vector_dict=vec_dict,
            max_iter=req.max_iter,
            tolerance=req.tolerance,
            nlist=req.nlist,
            fileDirectory=req.fileDirectory,
            fileName=req.fileName,
        )
        return {
            "status": "success",
            "vectors_processed": len(vec_dict),
            "path": f"{req.fileDirectory}/{req.fileName}",
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/ivf/search")
def search_ivf(req: SearchRequest):
    try:
        results = ivf_index.search(
            query=req.query,
            nprobe=req.nprobe,
            top_k=req.top_k,
            strategy=req.strategy,
            searchDirectory=req.searchDirectory,
            searchFile=req.searchFile,
        )
        enriched = {}
        for vec_id, info in results.items():
            idx = store.id_to_idx.get(vec_id)
            meta = store.metadata[idx] if idx is not None else {}
            enriched[vec_id] = {
                **info,
                "metadata": meta or {}
            }
        return {"results": enriched}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/seed")
def seed_random_vectors(req: SeedRequest):
    try:
        # If store already has vectors, enforce its existing dimension
        dim = store.dimensions if store.dimensions is not None else req.dimensions
        if store.dimensions is not None and req.dimensions != store.dimensions:
            raise ValueError(f"Database already uses {store.dimensions}D vectors. Empty database first or use {store.dimensions}D.")

        rng = np.random.default_rng()
        num_clusters = min(10, req.count)

        # Generate cluster centers in [0.15, 0.85] and add tight noise, clipped strictly to [0, 1]
        centers = rng.uniform(0.15, 0.85, size=(num_clusters, dim)).astype(np.float32)
        labels = rng.integers(0, num_clusters, size=req.count)
        vectors = centers[labels] + rng.normal(0, 0.08, size=(req.count, dim)).astype(np.float32)
        vectors = np.clip(vectors, 0.0, 1.0).round(4)

        domains = ["space", "cooking", "fitness", "finance", "music", "gaming", "medicine", "history", "coding", "travel"]
        start_idx = len(store.ids)
        ids = [f"vec_{start_idx + i:06d}" for i in range(req.count)]
        metas = [{"domain": domains[int(lbl) % len(domains)]} for lbl in labels]

        store.add_many(ids, vectors.tolist(), metas)

        # Pick up to 3 sample query vectors (with slight noise in) for easy Stage 3 testing
        sample_count = min(3, req.count)
        sample_queries = [
            np.clip(vectors[i] + rng.normal(0, 0.02, size=dim), 0.0, 1.0).round(4).tolist()
            for i in range(sample_count)
        ]

        return {
            "message": f"Added {req.count:,} random ({dim}D) vectors in [0, 1] range.",
            "sample_queries": sample_queries
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/")
def serve_dashboard():
    return FileResponse("frontend/index.html")

app.mount("/", StaticFiles(directory="frontend"), name="frontend")