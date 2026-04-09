import os
import sys
import cv2
import torch
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template

# Point to the root directory to access src and config properly
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR) 

from src.model import PlantModel
from src.utils import load_config
from src.data_loader import get_transforms, PlantDataset
from src.xai_explainer import XAIExplainer
from pytorch_grad_cam.utils.image import show_cam_on_image

app = Flask(__name__)
cfg = load_config()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load Model
model_stage = cfg.get('model_stage', 'b3')
model = PlantModel(num_classes=cfg['model']['num_classes'], model_name=model_stage).to(device)
model.load_state_dict(torch.load(os.path.join(cfg['paths']['checkpoints'], 'best_model.pth'), map_location=device))
model.eval()

# 2. Setup Explainer & Transforms
target_layer_idx = cfg.get('xai', {}).get('target_layer', -1)
target_layers = [model.features[target_layer_idx]]
explainer = XAIExplainer(model, target_layers)
_, test_t = get_transforms(cfg['data']['img_size'])

# 3. Get actual class names from the dataset encoder
train_csv = os.path.join(cfg['paths']['splits'], 'train.csv')
train_ds = PlantDataset(train_csv, transform=None)
class_names = train_ds.label_encoder.classes_

def img_to_base64(img_array):
    _, buffer = cv2.imencode('.png', cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    raw_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    
    # Process Image
    img_tensor = test_t(image=raw_img)['image'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits, evidence = model(img_tensor)
        alpha = evidence + 1
        S = torch.sum(alpha, dim=1, keepdim=True)
        probs = alpha / S
        
        # Calculate Epistemic Uncertainty (K / S)
        uncertainty = cfg['model']['num_classes'] / S
        
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item() * 100
        pred_class = class_names[pred_idx]

    # Generate Grad-CAM Heatmap
    heatmap = explainer.generate_heatmap(img_tensor)
    resized_rgb = cv2.resize(rgb_img, (cfg['data']['img_size'], cfg['data']['img_size'])) / 255.0
    vis = show_cam_on_image(resized_rgb, heatmap, use_rgb=True)
    vis_uint8 = (vis * 255).astype(np.uint8)
    
    return jsonify({
        'prediction': pred_class,
        'confidence': f"{confidence:.2f}",
        'uncertainty': f"{uncertainty.item():.4f}",
        'heatmap_b64': img_to_base64(vis_uint8)
    })

if __name__ == '__main__':
    print("[INFO] Starting Plant-Disease-XAI Dashboard on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)