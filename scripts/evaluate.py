import torch
import pandas as pd
import os
import sys
import cv2 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.metrics import auc 
from pytorch_grad_cam.utils.image import show_cam_on_image 

sys.path.append('src')
from model import PlantModel
from utils import load_config
from data_loader import get_transforms, PlantDataset
from xai_explainer import XAIExplainer

def evaluate():
    cfg = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # FIX: Dynamically read model_stage from config so it builds the correct b3 architecture
    model_stage = cfg.get('model_stage', 'b3')
    
    model = PlantModel(
        num_classes=cfg['model']['num_classes'],
        model_name=model_stage,
        dropout=cfg['model'].get('dropout', 0.4)
    )
    model.load_state_dict(torch.load(os.path.join(cfg['paths']['checkpoints'], 'best_model.pth')))
    model.to(device).eval()

    # FIX: Target layer index from config — no hardcoding
    target_layer_idx = cfg.get('xai', {}).get('target_layer', -1)
    target_layers = [model.features[target_layer_idx]]
    explainer = XAIExplainer(model, target_layers)
    
    test_csv = os.path.join(cfg['paths']['splits'], 'test.csv')
    test_df  = pd.read_csv(test_csv)
    # FIX: Use val transforms (no augmentation) — train transforms must NEVER touch test data
    _, test_t = get_transforms(cfg['data']['img_size'])
    
    for i in range(3):
        img_path = test_df.iloc[i]['path']
        raw_img = cv2.imread(img_path)
        img_tensor = test_t(image=raw_img)['image'].unsqueeze(0).to(device)
        
        heatmap = explainer.generate_heatmap(img_tensor)
        
        # Calculates scores dynamically using the newly refactored dirichlet probabilities 
        del_scores = explainer.deletion_test(img_tensor, heatmap)
        
        x_axis = np.linspace(0, 1, len(del_scores))
        deletion_auc = auc(x_axis, del_scores)
        
        rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        rgb_img = cv2.resize(rgb_img, (cfg['data']['img_size'], cfg['data']['img_size'])) / 255.0
        vis = show_cam_on_image(rgb_img, heatmap, use_rgb=True)
        
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.imshow(vis)
        plt.title("XAI Explanation")
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.plot(x_axis, del_scores, marker='o', color='red')
        plt.title(f"Deletion Metric (AUC: {deletion_auc:.4f})")
        plt.xlabel("Fraction of Important Pixels Removed")
        plt.ylabel("Model Confidence")
        plt.ylim([0, 1.05])
        
        os.makedirs("outputs/xai", exist_ok=True)
        plt.savefig(f"outputs/xai/test_sample_{i}.png")
        plt.close()
        print(f"Saved evaluation for sample {i} | Faithfulness AUC: {deletion_auc:.4f}")

if __name__ == "__main__":
    evaluate()