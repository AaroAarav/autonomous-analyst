# services/vector_store/embedder.py
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from core.logger import log

class MultimodalEmbedder:
    """
    Generates 512-dimensional embeddings for images and text using CLIP.
    """
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32"):
        log.info(f"Loading CLIP model: {model_id}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        log.info(f"CLIP model loaded on device: {self.device.upper()}")

    def embed_image(self, image_path: str) -> list[float]:
        """Reads an image from disk and converts it to a vector."""
        try:
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                
                # --- FIX: Extract tensor if transformers returns a ModelOutput object ---
                if not isinstance(image_features, torch.Tensor):
                    image_features = image_features.pooler_output if hasattr(image_features, "pooler_output") else image_features[0]
            
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            return image_features.cpu().numpy()[0].tolist()
            
        except Exception as e:
            log.error(f"Failed to embed image {image_path}: {e}")
            return []

    def embed_text(self, text: str) -> list[float]:
        """Converts text queries into the same vector space as images."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            
            # --- FIX: Extract tensor if transformers returns a ModelOutput object ---
            if not isinstance(text_features, torch.Tensor):
                text_features = text_features.pooler_output if hasattr(text_features, "pooler_output") else text_features[0]
                
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy()[0].tolist()