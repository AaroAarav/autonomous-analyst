# test_agent.py
import uuid
import os
from core.logger import log
from services.agent.graph import agent_app
from services.agent.nodes import db 

def test_local_cognitive_workflow():
    
    # --- FIND A REAL IMAGE ---
    crop_dir = "storage/crops"
    crops = [f for f in os.listdir(crop_dir) if f.endswith(".jpg")]
    
    if not crops:
        log.error("No images found in storage/crops! Run Phase 3 first.")
        return
        
    real_image_path = os.path.join(crop_dir, crops[0])
    
    # We will pass the actual label that was saved in the filename
    actual_label = crops[0].split("_")[0] 
    
    initial_state = {
        "event_id": str(uuid.uuid4()),
        "label": actual_label,  
        "confidence": 0.85,
        "crop_path": real_image_path, # Passing the real image path!
        "historical_context": [],
        "risk_score": 0,
        "analysis_reasoning": "",
        "alert_triggered": False
    }

    log.info(f"Injecting Multi-Modal event: {actual_label} with image {real_image_path}")
    
    final_state = agent_app.invoke(initial_state)
    
    log.info("\n=== Graph Execution Complete ===")
    log.info(f"Final Risk Score: {final_state['risk_score']}")
    log.info(f"Analysis Reasoning: \n{final_state['analysis_reasoning']}")
    log.info(f"Alert Triggered: {final_state['alert_triggered']}")
    
    try:
        db.client.close()
    except Exception:
        pass

if __name__ == "__main__":
    test_local_cognitive_workflow()