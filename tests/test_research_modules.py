import torch
import numpy as np
from src.analysis.stats_engine import AlignmentEngine
from src.evaluators.interrogator import VLMInterrogator

def test_logic():
    print("🚀 Starting Integrity Tests...")
    
    # 1. Test Stats Engine
    vlm_scores = [0.9, 0.1, 0.8]
    human_scores = [0.85, 0.15, 0.75]
    results = AlignmentEngine.calculate_alignment(vlm_scores, human_scores)
    assert results['is_significant'] == True
    print("✅ Stats Engine: Alignment logic verified.")

    # 2. Test Interrogator (Mock Model)
    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Sequential(
                torch.nn.Conv2d(3, 64, 3, padding=1),
                torch.nn.ReLU()
            )
            self.transformer = torch.nn.Linear(64, 2) # 2 classes: Natural/Unnatural
        def forward(self, x): return self.transformer(x.mean(dim=[2,3]))

    model = MockModel()
    # Target the last conv layer for Grad-CAM
    interrogator = VLMInterrogator(model, target_layer_name='visual.0')
    dummy_frame = torch.randn(1, 3, 224, 224)
    heatmap = interrogator.generate_motion_heatmap(dummy_frame, target_class_idx=0)
    assert heatmap.shape == (224, 224)
    print("✅ Interrogator: Grad-CAM heatmap generation verified.")

if __name__ == "__main__":
    test_logic()