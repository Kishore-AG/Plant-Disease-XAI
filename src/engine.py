from tqdm import tqdm
import numpy as np
import torch
from loss import edl_loss, focal_loss, compute_class_weights


# ── MixUp (training only) ────────────────────────────────────────────────────
def mixup_data(x, y, alpha):
    """alpha read from config['training']['mixup_alpha']. Default 0.2."""
    lam   = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], y, y[index], lam


def train_one_epoch(model, loader, optimizer, device, epoch,
                    num_classes, annealing_step, cfg):
    model.train()
    total_loss = 0

    # ── Config-driven settings ───────────────────────────────────────────────
    mixup_alpha    = cfg.get('training', {}).get('mixup_alpha', 0.2)
    use_focal      = cfg.get('training', {}).get('use_focal_loss', True)
    label_smoothing = cfg.get('training', {}).get('label_smoothing', 0.05)

    # Dynamic class weights from batch label distribution
    # Accumulate label counts from the whole loader for this epoch
    all_labels = torch.cat([labels for _, labels in loader])   # one pass to get labels
    counts     = torch.bincount(all_labels, minlength=num_classes).to(device)
    alpha_weights = compute_class_weights(counts).to(device)   # w_i = N/(C*n_i)

    pbar = tqdm(loader, desc=f"Epoch {epoch} [Train]")
    for imgs, labels in pbar:
        imgs, labels = imgs.to(device), labels.to(device)

        # MixUp applied ONLY during training
        imgs, targets_a, targets_b, lam = mixup_data(imgs, labels, mixup_alpha)

        optimizer.zero_grad()
        logits, evidence = model(imgs)

        # ── Loss selection ───────────────────────────────────────────────────
        if use_focal:
            loss_ce = (lam * focal_loss(logits, targets_a,
                                        alpha=alpha_weights,
                                        gamma=2.0,
                                        label_smoothing=label_smoothing) +
                       (1 - lam) * focal_loss(logits, targets_b,
                                              alpha=alpha_weights,
                                              gamma=2.0,
                                              label_smoothing=label_smoothing))
        else:
            ce_fn  = torch.nn.CrossEntropyLoss(weight=alpha_weights,
                                               label_smoothing=label_smoothing)
            loss_ce = lam * ce_fn(logits, targets_a) + (1 - lam) * ce_fn(logits, targets_b)

        edl_w    = min(1.0, epoch / annealing_step)
        loss_edl = (lam  * edl_loss(evidence, targets_a, epoch, num_classes, annealing_step) +
                    (1 - lam) * edl_loss(evidence, targets_b, epoch, num_classes, annealing_step))

        loss = loss_ce + edl_w * 0.2 * loss_edl

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            pbar.set_postfix(loss="NaN-skip")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def validate_one_epoch(model, loader, device, epoch, num_classes, annealing_step):
    """Validation: NO MixUp, NO augmentation — plain forward pass."""
    model.eval()
    total_loss = 0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits, evidence = model(imgs)

            loss = edl_loss(evidence, labels, epoch, num_classes, annealing_step)
            if torch.isfinite(loss):
                total_loss += loss.item()

            correct += (logits.argmax(1) == labels).sum().item()
            total   += labels.size(0)

    val_acc = 100.0 * correct / total
    return total_loss / len(loader), val_acc