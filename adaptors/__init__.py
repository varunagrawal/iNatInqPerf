from adaptors.faiss_backend import FaissFlat, FaissIVFPQ
from adaptors.qdrant_backend import QdrantHNSW
from adaptors.weaviate_backend import WeaviateHNSW
from adaptors.milvus_backend import MilvusBackend

BACKENDS = {
    "faiss.flat": FaissFlat,
    "faiss.ivfpq": FaissIVFPQ,
    "qdrant.hnsw": QdrantHNSW,
    "weaviate.hnsw": WeaviateHNSW,
    "milvus.hnsw": MilvusBackend,
}
