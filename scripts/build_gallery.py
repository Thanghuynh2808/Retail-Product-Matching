import sys
from pathlib import Path

# Add parent directory to path so we can import src modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from src.utils import load_model, load_support_images
from src.feature_extraction import aggregate_support_features

def build_feature_bank():
    # Auto-detect device
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device_str}")
    
    print("Loading models...")
    base_dir = Path(__file__).resolve().parent.parent
    yolo_path = base_dir / "weights" / "yolo" / "best.pt"
    _, dinov3_processor, dinov3_model, sp_session, _, device = load_model(str(yolo_path), device_str)

    support_dir = base_dir / "data" / "support_images"
    if not support_dir.exists():
        print(f"Error: Support directory not found at {support_dir}")
        return

    print("Loading support images...")
    support_images = load_support_images(support_dir)
    
    if not support_images:
        print("Error: No images found in support directory!")
        return

    print(f"Creating feature bank for {len(support_images)} images...")
    
    support_db = aggregate_support_features(support_images, dinov3_model, dinov3_processor, sp_session, device)
    
    output_path = base_dir / "data" / "support_db.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(support_db, str(output_path))
    print(f"Feature bank created successfully and saved to {output_path.absolute()}")

if __name__ == "__main__":
    build_feature_bank()