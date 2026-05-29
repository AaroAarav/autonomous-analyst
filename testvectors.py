# test_vectors.py
import os
from core.logger import log
from services.vector_store.embedder import MultimodalEmbedder
from services.vector_store.database import VectorDB

def test_vector_pipeline():
    # 1. Initialize Services
    embedder = MultimodalEmbedder()
    db = VectorDB()
    
    # 2. Find a test image
    # Note: Ensure you ran Phase 3 first so there is at least one image in storage/crops
    crop_dir = "storage/crops"
    crops = [f for f in os.listdir(crop_dir) if f.endswith(".jpg")]
    
    if not crops:
        log.error("No cropped images found. Run Phase 3 (test_inference.py) first.")
        return
        
    test_image_path = os.path.join(crop_dir, crops[0])
    log.info(f"Using test image: {test_image_path}")
    
    # 3. Generate Image Embedding
    log.info("Generating Image Embedding...")
    img_vector = embedder.embed_image(test_image_path)
    
    # 4. Insert into Qdrant with mock metadata
    metadata = {
        "label": "person", 
        "crop_path": test_image_path,
        "note": "Test ingestion"
    }
    db.insert_detection(img_vector, metadata)
    
    # 5. Semantic Search via Text
    search_text = "A photo of a human being"
    log.info(f"Performing Semantic Search for: '{search_text}'")
    
    text_vector = embedder.embed_text(search_text)
    results = db.search(text_vector, limit=1)
    
    for res in results:
        log.info(f"Search Hit | Score: {res['score']} | Data: {res['metadata']}")

if __name__ == "__main__":
    test_vector_pipeline()