import os
import sys

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from sklearn.utils.class_weight import compute_class_weight
from torch.amp import autocast, GradScaler

sys.path.append('src')
from model import PlantModel
from utils import load_config, set_seed
from data_loader import get_transforms, PlantDataset
from loss import edl_loss, focal_loss, compute_class_weights

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam

def train():
    cfg = load_config()
    set_seed(cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_csv = os.path.join(cfg['paths']['splits'], 'train.csv')
    val_csv = os.path.join(cfg['paths']['splits'], 'val.csv')

    # FIX: Force initial resolution to 224 to allow Progressive Resizing to work
    current_res = 224 
    train_t, val_t = get_transforms(current_res)
    train_ds = PlantDataset(train_csv, transform=train_t)
    val_ds = PlantDataset(val_csv, transform=val_t, label_encoder=train_ds.label_encoder)

    labels_all = train_ds.df['label_idx'].values
    class_counts = np.bincount(labels_all)
    class_weights_np = compute_class_weight('balanced', classes=np.unique(labels_all), y=labels_all)
    sample_weights = torch.tensor([(class_weights_np[l] ** 2.0) for l in labels_all], dtype=torch.float)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=cfg['data']['batch_size'], sampler=sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['data']['batch_size'], shuffle=False, num_workers=2, pin_memory=True)

    model = PlantModel(num_classes=cfg['model']['num_classes'], model_name=cfg['model_stage'], dropout=0.4).to(device)

    # --- LOADING PRETRAINED WEIGHTS ---
    checkpoint_path = os.path.join(cfg['paths']['checkpoints'], 'best_model.pth')
    if os.path.exists(checkpoint_path):
        print(f"\n[INFO] Pretrained weights found. Resuming from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("\n[INFO] No checkpoint found. Initializing with ImageNet weights.")

    # FIX: Added model.ca and model.sa parameters to the optimizer so Attention actually trains
    optimizer = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': float(cfg['train']['lr']) * 0.1},
        {'params': model.ca.parameters(), 'lr': float(cfg['train']['lr'])},
        {'params': model.sa.parameters(), 'lr': float(cfg['train']['lr'])},
        {'params': model.classifier.parameters(), 'lr': float(cfg['train']['lr'])},
        {'params': model.evidence_head.parameters(), 'lr': float(cfg['train']['lr'])},
    ], weight_decay=float(cfg['train']['weight_decay']))

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['train']['epochs'])
    scaler = GradScaler('cuda')

    train_acc_hist, val_acc_hist = [], []
    best_val_acc = 0.0
    best_val_loss = float('inf')
    
    counts_tensor = torch.tensor(class_counts, dtype=torch.float32)
    alpha_weights = compute_class_weights(counts_tensor).to(device)

    for epoch in range(1, cfg['train']['epochs'] + 1):
        # PROGRESSIVE RESIZING: Increase resolution at Epoch 30
        if epoch == 30:
            current_res = 384
            train_t, val_t = get_transforms(current_res)
            train_ds.transform, val_ds.transform = train_t, val_t
            # Adjust batch size for memory
            new_batch = max(8, cfg['data']['batch_size'] // 2)
            train_loader = DataLoader(train_ds, batch_size=new_batch, sampler=sampler, num_workers=2)
            val_loader = DataLoader(val_ds, batch_size=new_batch, shuffle=False, num_workers=2)

        # --- PRE-EPOCH SUMMARY ---
        print("\n" + "="*50)
        print(f" EPOCH {epoch}/{cfg['train']['epochs']} | Resolution: {current_res}px")
        print(f" LR Backbone: {optimizer.param_groups[0]['lr']:.8f}")
        print(f" LR Head:     {optimizer.param_groups[3]['lr']:.8f}")
        print("="*50)

        model.train()
        train_correct, train_total = 0, 0
        pbar = tqdm(train_loader, desc=f"Training")

        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            imgs, t_a, t_b, lam = mixup_data(imgs, labels, alpha=cfg['training'].get('mixup_alpha', 0.2))

            optimizer.zero_grad()
            with autocast('cuda'):
                logits, evidence = model(imgs)
                loss_ce = lam * focal_loss(logits, t_a, alpha=alpha_weights, gamma=3.0) + \
                          (1-lam) * focal_loss(logits, t_b, alpha=alpha_weights, gamma=3.0)
                edl_w = min(1.0, epoch / 50)
                loss_edl = lam * edl_loss(evidence, t_a, epoch, cfg['model']['num_classes'], 100) + \
                           (1-lam) * edl_loss(evidence, t_b, epoch, cfg['model']['num_classes'], 100)
                loss = loss_ce + (edl_w * 0.05 * loss_edl)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_correct += (logits.argmax(1) == t_a).sum().item()
            train_total += labels.size(0)
            pbar.set_postfix(acc=f"{100*train_correct/train_total:.2f}%")

        # --- VALIDATION ---
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits, _ = model(imgs)
                v_loss += focal_loss(logits, labels, alpha=alpha_weights).item()
                v_correct += (logits.argmax(1) == labels).sum().item()
                v_total += labels.size(0)

        epoch_train_acc = 100 * train_correct / train_total
        epoch_v_acc = 100 * v_correct / v_total
        epoch_v_loss = v_loss / len(val_loader)
        
        train_acc_hist.append(epoch_train_acc)
        val_acc_hist.append(epoch_v_acc)

        print(f"\n[RESULT] Train Acc: {epoch_train_acc:.2f}% | Val Acc: {epoch_v_acc:.2f}% | Val Loss: {epoch_v_loss:.4f}")

        # --- SAVE BEST MODEL ---
        if epoch_v_acc > best_val_acc or (epoch_v_acc == best_val_acc and epoch_v_loss < best_val_loss):
            best_val_acc = epoch_v_acc
            best_val_loss = epoch_v_loss
            os.makedirs(cfg['paths']['checkpoints'], exist_ok=True)
            torch.save(model.state_dict(), os.path.join(cfg['paths']['checkpoints'], 'best_model.pth'))
            print(f"*** Best Model Updated (Acc: {best_val_acc:.2f}%) ***")

        scheduler.step()

    # --- PLOT AND SAVE ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_acc_hist)+1), train_acc_hist, label='Train Accuracy')
    plt.plot(range(1, len(val_acc_hist)+1), val_acc_hist, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    os.makedirs("outputs", exist_ok=True)
    plt.savefig('outputs/accuracy_graph.png')
    print("\n[INFO] Accuracy graph saved to outputs/accuracy_graph.png")

if __name__ == "__main__":
    train()