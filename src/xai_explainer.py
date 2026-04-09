import torch
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# UPGRADED: Explicit Wrapped Model
class WrappedModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _ = self.model(x)
        return logits

class XAIExplainer:
    def __init__(self, model, target_layers):
        self.model = model
        self.wrapped_model = WrappedModel(model)
        self.cam = GradCAM(model=self.wrapped_model, target_layers=target_layers)

    def generate_heatmap(self, input_tensor, target_category=None):
        self.model.eval()
        targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
        
        grayscale_cam = self.cam(
            input_tensor=input_tensor, 
            targets=targets,
            aug_smooth=True,
            eigen_smooth=True
        )
        return grayscale_cam[0, :]

    def deletion_test(self, input_tensor, heatmap, steps=10):
        self.model.eval()
        scores = []
        flattened_map = heatmap.flatten()
        indices = np.argsort(flattened_map)[::-1] 
        
        img_size = input_tensor.shape[-1]
        total_pixels = img_size * img_size
        pixels_per_step = total_pixels // steps
        modified_img = input_tensor.clone()
        
        with torch.no_grad():
            # ENSURED: Extract evidence for EDL Probability, not logits
            logits, evidence = self.model(input_tensor)
            alpha = evidence + 1
            probs = alpha / torch.sum(alpha, dim=1, keepdim=True)
            initial_class = torch.argmax(probs, dim=1).item()
        
        for i in range(steps + 1):
            with torch.no_grad():
                logits, evidence = self.model(modified_img)
                alpha = evidence + 1
                probs = alpha / torch.sum(alpha, dim=1, keepdim=True)
                
                prob = probs[0, initial_class].item()
                scores.append(prob)
            
            if i < steps:
                current_indices = indices[i*pixels_per_step : (i+1)*pixels_per_step]
                for idx in current_indices:
                    r, c = divmod(idx, img_size)
                    modified_img[0, :, r, c] = 0 
        
        return scores