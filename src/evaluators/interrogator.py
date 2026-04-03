import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image

class VLMInterrogator:
    """
    Project 2306 - AI of the Beholder: Explainability Module.
    This module interrogates VLM architectures to explain their behavior 
    by visualizing attention on character motion.
    """
    def __init__(self, model, target_layer_name='visual.transformer.resblocks.11'):
        self.model = model
        self.gradients = None
        self.activations = None
        self._register_hooks(target_layer_name)

    def _register_hooks(self, layer_name):
        """
        Registers hooks to capture gradients and activations for XAI analysis 
       .
        """
        def forward_hook(module, input, output):
            self.activations = output
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        for name, module in self.model.named_modules():
            if name == layer_name:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)

    def generate_motion_heatmap(self, input_frame, target_class_idx=0):
        """
        Generates a Grad-CAM heatmap to identify where the 'Beholder' focuses 
        to judge naturalness.
        """
        self.model.zero_grad()
        if hasattr(self.model, 'encode_image'):
            output = self.model.encode_image(input_frame)
        else:
            output = self.model(input_frame)
        
        # Target the 'naturalness' score or specific motion quality class
        # For CLIP features: maximize the activation of the dominant feature or specific index
        if target_class_idx is not None and target_class_idx < output.shape[1]:
             loss = output[0, target_class_idx]
        else:
             loss = output.norm()
        loss.backward()

        # Calculate weights based on gradients
        weights = torch.mean(self.gradients, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        
        # ReLU on the map to focus on positive influence
        cam = np.maximum(cam.detach().cpu().numpy(), 0)
        
        # Resize to match original input frame dimensions
        cam = cv2.resize(cam, (input_frame.shape[2], input_frame.shape[3]))
        
        # Normalize for visualization
        if cam.max() != cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        
        return cam

    def analyze_perception_gap(self, input_frame, prompts=["natural", "glitchy", "human-like"]):
        """
        Research Method: Interrogates how different linguistic prompts alter 
        the VLM's visual perception.
        Used to identify strengths and limitations in VLM-based evaluation.
        """
        perception_data = {}
        for prompt in prompts:
            # Note: In a real run, target_class_idx would be mapped to the prompt embedding
            heatmap = self.generate_motion_heatmap(input_frame)
            perception_data[prompt] = heatmap
        return perception_data

def grad_cam_visualize(model, input_frame, target_class_idx=0):
    """
    Convenience function for Jupyter Notebook prototyping and 
    large-scale visualization.
    """
    interrogator = VLMInterrogator(model)
    cam = interrogator.generate_motion_heatmap(input_frame, target_class_idx)
    
    # Implementation Note: This helps verify if the VLM is looking at 
    # anatomical features like knees/elbows or artifacts.
    return cam