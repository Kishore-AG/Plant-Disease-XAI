import torch
import torch.nn.functional as F


# ── NEW: Dynamic class-weight helper ─────────────────────────────────────────
def compute_class_weights(label_counts: torch.Tensor) -> torch.Tensor:
    """w_i = N / (C * n_i)  — inverse-frequency weighting."""
    N = label_counts.sum().float()
    C = label_counts.numel()
    return N / (C * label_counts.float())


# ── NEW: Focal Loss (gamma=2, optional alpha weighting) ──────────────────────
def focal_loss(logits, targets, alpha=None, gamma=2.0, label_smoothing=0.05):
    """
    Class-weighted focal loss with label smoothing.
    alpha : 1-D tensor of per-class weights (from compute_class_weights), or None.
    Preserves gradient sharpness needed for good GradCAM heatmaps.
    """
    num_classes = logits.size(1)

    # Label-smoothed soft targets
    with torch.no_grad():
        smooth_targets = torch.full_like(logits, label_smoothing / (num_classes - 1))
        smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - label_smoothing)

    log_prob = F.log_softmax(logits, dim=1)          # [B, C]
    prob     = log_prob.exp()                          # [B, C]

    # Focal weight per sample — use the probability of the TRUE class
    true_prob    = prob.gather(1, targets.unsqueeze(1)).squeeze(1)   # [B]
    focal_weight = (1.0 - true_prob) ** gamma                         # [B]

    # Cross-entropy against smoothed targets
    ce = -(smooth_targets * log_prob).sum(dim=1)      # [B]

    if alpha is not None:
        alpha_t = alpha[targets]                       # [B]
        ce = alpha_t * ce

    return (focal_weight * ce).mean()


def edl_loss(evidence, target, epoch_num, num_classes, annealing_step):
    alpha = evidence + 1
    S = torch.sum(alpha, dim=1, keepdim=True)
    one_hot = F.one_hot(target, num_classes).float()

    # FIX: Use Expected Cross-Entropy instead of MSE for stronger convergence
    # This pushes the model much harder to increase evidence for the correct class
    A = torch.sum(one_hot * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    
    # KL Divergence Penalty (Regularization)
    annealing_coef = min(1.0, epoch_num / annealing_step)
    
    # Regularize only the incorrect classes
    kl_alpha = (alpha - 1) * (1 - one_hot) + 1
    kl_loss = kl_divergence(kl_alpha, num_classes)
    
    return torch.mean(A + annealing_coef * kl_loss)

import torch

def kl_divergence(alpha, num_classes):
    # Uniform Dirichlet prior
    beta = torch.ones_like(alpha)

    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    sum_beta = torch.sum(beta, dim=1, keepdim=True)

    # Log Beta functions
    lnB_alpha = torch.lgamma(sum_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_beta = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(sum_beta)

    # Digamma terms
    digamma_alpha = torch.digamma(alpha)
    digamma_sum_alpha = torch.digamma(sum_alpha)

    # KL divergence
    kl = torch.sum((alpha - beta) * (digamma_alpha - digamma_sum_alpha), dim=1, keepdim=True)
    kl = kl + lnB_alpha + lnB_beta

    return kl