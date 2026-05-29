# services/vector_store/database.py
import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from core.logger import log
from core.config import settings
class VectorDB:
    """
    Manages Qdrant collections, vector insertion, and semantic search.
    """
    def __init__(self, collection_name: str = "detections", storage_path: str = "storage/qdrant_data"):
        self.collection_name = collection_name
        
        # Check if we are running locally or inside Docker
        host = getattr(settings, "QDRANT_HOST", "localhost")
        
        if host == "localhost":
            log.info("Connecting to Qdrant Server on localhost:6333")
            # Connect to the Dockerized Qdrant exposed to the host machine
            self.client = QdrantClient(url="http://localhost:6333")
        else:
            log.info(f"Connecting to internal Docker Qdrant at {host}:6333")
            self.client = QdrantClient(host=host, port=6333)
            
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """Creates the collection if it doesn't exist, specifying the CLIP vector size."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        
        if not exists:
            log.info(f"Creating Qdrant collection: {self.collection_name}")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=512,           # CLIP output dimension
                    distance=Distance.COSINE
                )
            )
        else:
            log.debug(f"Collection '{self.collection_name}' already exists.")

    def insert_detection(self, embedding: list[float], metadata: dict):
        """Inserts a vector and its associated YOLO metadata into the database."""
        if not embedding:
            return
            
        point_id = str(uuid.uuid4())
        
        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=metadata # Stores label, confidence, crop_path, etc.
                )
            ]
        )
        log.debug(f"Inserted vector point {point_id} for label: {metadata.get('label')}")

    def search(self, query_embedding: list[float], limit: int = 3) -> list[dict]:
        """Performs a semantic similarity search using the modern Query API."""
        # Using the new v1.10+ query_points API
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding, # Note: 'query_vector' was renamed to 'query'
            limit=limit
        )
        
        # Format results for readability
        results = []
        # The new API nests the results inside a .points attribute
        for hit in response.points:
            results.append({
                "score": round(hit.score, 4),
                "metadata": hit.payload
            })
        return results