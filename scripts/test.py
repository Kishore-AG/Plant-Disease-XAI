import torch
import torchvision.transforms.functional as TF
import os
import sys
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

sys.path.append('src')
from model import PlantModel
from utils import load_config
from data_loader import get_transforms, PlantDataset

def test_with_tta():
    cfg = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load 384 resolution transforms for high-detail evaluation
    _, test_t = get_transforms(cfg['data']['img_size'])
    train_ds = PlantDataset(os.path.join(cfg['paths']['splits'], 'train.csv'), transform=None)
    test_ds = PlantDataset(os.path.join(cfg['paths']['splits'], 'test.csv'), transform=test_t, label_encoder=train_ds.label_encoder)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # Initialize model with 27 classes as per PlantDoc configuration
    model = PlantModel(num_classes=cfg['model']['num_classes'], model_name=cfg['model_stage']).to(device)
    model.load_state_dict(torch.load(os.path.join(cfg['paths']['checkpoints'], 'best_model.pth')))
    model.eval()

    all_preds, all_labels = [], []

    print("Running Inference with TTA (3-View Evidence)...")
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            
            # TTA Views: Original, Horizontal Flip, and Vertical Flip
            _, ev1 = model(imgs)
            _, ev2 = model(TF.hflip(imgs))
            _, ev3 = model(TF.vflip(imgs))
            
            # Average evidence vectors before argmax for robust prediction
            avg_evidence = (ev1 + ev2 + ev3) / 3.0
            pred = torch.argmax(avg_evidence + 1, dim=1)
            
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 1. Print standard text report
    target_names = train_ds.label_encoder.classes_
    print("\n--- Classification Report ---")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # 2. Generate and Save Confusion Matrix
    print("\nGenerating Confusion Matrix...")
    cm = confusion_matrix(all_labels, all_preds)
    
    # Large figure size to accommodate 27 class labels
    fig, ax = plt.subplots(figsize=(16, 16))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    
    # Plotting with vertical labels for readability
    disp.plot(ax=ax, cmap='Blues', xticks_rotation='vertical', colorbar=True)
    
    plt.title(f"Confusion Matrix: EfficientNet{cfg['model_stage'].upper()}")
    plt.tight_layout()
    
    # Ensure output directory exists
    os.makedirs("outputs", exist_ok=True)
    save_path = os.path.join("outputs", "confusion_matrix.png")
    plt.savefig(save_path, dpi=300) # High DPI for paper inclusion
    plt.close()
    
    print(f"Confusion matrix saved successfully to: {save_path}")

if __name__ == "__main__":
    test_with_tta()