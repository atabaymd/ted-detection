"""
CAS-specific Loss Functions for Two-Stage Training.

Implements the loss functions used in TAOD-Net (Oh et al. 2025) and
adapted for our CAS inflammatory sign detection pipeline.

Key components:
  1. Compositional AUC Loss — Best-performing loss from TAOD-Net Table 10
     (AUC 80.9 vs 77.0 for cross-entropy, WF1 80.4 vs 75.6)
  2. Combined Loss L(C) — Balances multi-label and binary losses
     with sign-specific lambda (Eq. 2 from TAOD-Net)
  3. Focal loss and asymmetric loss for comparison experiments

References:
  - Oh et al. (C&IE 2025;203:111024) — TAOD-Net
  - Yuan, Guo, Chawla & Yang (ICLR 2022) — Compositional AUC training
  - LibAUC: https://github.com/Optimization-AI/LibAUC
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


# ─────────────────────────────────────────────────────────────
# 1.  COMPOSITIONAL AUC LOSS
# ─────────────────────────────────────────────────────────────

class CompositionalAUCLoss(nn.Module):
    """Compositional AUC loss for binary classification.

    Implements the surrogate loss for AUC maximization following
    Yuan et al. (ICLR 2022). This was TAOD-Net's best-performing
    loss function for the fine-tuning stage.

    The key insight: AUC measures the probability that a positive
    example has higher score than a negative example. Optimizing
    AUC directly (rather than cross-entropy) produces better
    ranking-based classifiers for imbalanced datasets.

    For each sign in CAS detection:
      - IC prevalence ~12%  (Table 3, TAOD-Net)
      - CE prevalence ~10%
      - RE prevalence ~34%
      - RC prevalence ~42%
      - SE prevalence ~83%

    AUC loss is particularly beneficial for IC and CE due to their
    low prevalence (high class imbalance).
    """

    def __init__(
        self,
        imratio: float = 0.5,
        margin: float = 1.0,
        gamma: float = 500,
        weight_decay: float = 0.0,
    ):
        """
        Args:
            imratio:  Positive class ratio (prevalence)
            margin:   Margin parameter for hinge-like loss
            gamma:    Penalty coefficient for constraint violations
        """
        super().__init__()
        self.margin = margin
        self.gamma = gamma
        self.p = imratio

        # Running statistics for compositional variables
        # a, b: reference values for pos/neg scores
        # alpha: Lagrange multiplier for the constraint
        self.register_buffer('a', torch.zeros(1))
        self.register_buffer('b', torch.zeros(1))
        self.register_buffer('alpha', torch.zeros(1))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  Raw model outputs (B,) or (B,1)
            targets: Binary labels (B,) or (B,1)
        """
        logits = logits.view(-1)
        targets = targets.view(-1).float()

        scores = torch.sigmoid(logits)

        pos_mask = targets == 1
        neg_mask = targets == 0

        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            # Fallback to BCE if batch is single-class
            return F.binary_cross_entropy_with_logits(logits, targets)

        pos_scores = scores[pos_mask]
        neg_scores = scores[neg_mask]

        # Update running references (detached, for stability)
        with torch.no_grad():
            self.a.data = (0.9 * self.a + 0.1 * pos_scores.mean()).data
            self.b.data = (0.9 * self.b + 0.1 * neg_scores.mean()).data

        # Compositional AUC surrogate loss
        # L = (1-p)(s_pos - a)^2 + p(s_neg - b)^2
        #   + 2*alpha*(p*s_neg - (1-p)*s_pos)
        #   + p*(1-p)*margin
        p = self.p
        loss_pos = (1 - p) * ((pos_scores - self.a.detach()) ** 2).mean()
        loss_neg = p * ((neg_scores - self.b.detach()) ** 2).mean()

        # Cross term (encouraging separation)
        cross_pos = -(1 - p) * self.alpha.detach() * pos_scores.mean()
        cross_neg = p * self.alpha.detach() * neg_scores.mean()

        loss = loss_pos + loss_neg + 2 * (cross_pos + cross_neg) + p * (1 - p) * self.margin

        # Update alpha (Lagrange multiplier)
        with torch.no_grad():
            alpha_grad = 2 * (p * neg_scores.mean() - (1 - p) * pos_scores.mean())
            self.alpha.data = (self.alpha + self.gamma * alpha_grad).clamp(min=0).data

        return loss


class CompositionalAUCMultiLabel(nn.Module):
    """Multi-label Compositional AUC loss for 5 CAS signs.

    Creates independent CompositionalAUCLoss instances per sign,
    each with its own class imbalance ratio.
    """

    def __init__(
        self,
        num_classes: int = 5,
        imratios: Optional[List[float]] = None,
        margin: float = 1.0,
        gamma: float = 500,
    ):
        super().__init__()
        if imratios is None:
            # Default prevalences from TAOD-Net data (approximate)
            imratios = [0.34, 0.42, 0.83, 0.12, 0.10]

        self.num_classes = num_classes
        self.losses = nn.ModuleList([
            CompositionalAUCLoss(imratio=imratios[i], margin=margin, gamma=gamma)
            for i in range(num_classes)
        ])

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for i in range(self.num_classes):
            total = total + self.losses[i](logits[:, i], targets[:, i])
        return total / self.num_classes


# ─────────────────────────────────────────────────────────────
# 2.  COMBINED LOSS L(C) — TAOD-NET EQ. 2
# ─────────────────────────────────────────────────────────────

class CombinedCASLoss(nn.Module):
    """Combined loss L(C) from TAOD-Net Equation 2.

    L(C)_j = λ * L(M)(x, Y) + (1-λ) * L(B)_j(x, y_j)

    Where:
      L(M) = Multi-label loss (captures inter-sign correlations)
      L(B) = Binary loss for specific sign j (sign-specific focus)
      λ    = Balancing parameter (sign-specific optimal values)

    Optimal lambda values from TAOD-Net Table 7:
      RE: 0.0 (pure binary — lid redness is visually distinct)
      RC: 0.3 (mostly binary, some multi-label context)
      SE: 1.0 (pure multi-label — swelling co-occurs with others)
      IC: 0.7 (mostly multi-label — IC co-occurs with RC, CE)
      CE: 1.0 (pure multi-label — CE highly correlated)
    """

    # Optimal λ values with domain-knowledge cropping (Table 7)
    OPTIMAL_LAMBDA = {
        'RE': 0.0,
        'RC': 0.3,
        'SE': 1.0,
        'IC': 0.7,
        'CE': 1.0,
    }

    def __init__(
        self,
        sign: str,
        sign_idx: int,
        multilabel_loss: nn.Module,
        binary_loss: nn.Module,
        lamda: Optional[float] = None,
    ):
        """
        Args:
            sign:            CAS sign name ('RE', 'RC', 'SE', 'IC', 'CE')
            sign_idx:        Index of this sign in the 5-class output
            multilabel_loss: Loss function for all 5 signs
            binary_loss:     Loss function for single sign
            lamda:           Override lambda (None = use optimal from Table 7)
        """
        super().__init__()
        self.sign = sign
        self.sign_idx = sign_idx
        self.multilabel_loss = multilabel_loss
        self.binary_loss = binary_loss

        if lamda is not None:
            self.lamda = lamda
        else:
            self.lamda = self.OPTIMAL_LAMBDA.get(sign, 0.5)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits:  Model output (B, 5) — all 5 sign logits
            targets: Ground truth (B, 5) — all 5 sign labels
        """
        loss_multi = self.multilabel_loss(logits, targets)
        loss_binary = self.binary_loss(
            logits[:, self.sign_idx], targets[:, self.sign_idx]
        )
        return self.lamda * loss_multi + (1 - self.lamda) * loss_binary


# ─────────────────────────────────────────────────────────────
# 3.  FOCAL LOSS (FOR COMPARISON)
# ─────────────────────────────────────────────────────────────

class SigmoidFocalLoss(nn.Module):
    """Focal loss for handling class imbalance.

    From Lin et al. (ICCV 2017). Used in TAOD-Net Table 10
    comparison (AUC 76.7, underperformed Compositional AUC).
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        modulator = (1 - p_t) ** self.gamma

        if self.alpha >= 0:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * modulator * ce
        else:
            loss = modulator * ce

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class FocalMultiLabel(nn.Module):
    """Multi-label focal loss for 5 CAS signs."""

    def __init__(
        self,
        alphas: Optional[List[float]] = None,
        gamma: float = 2.0,
        num_classes: int = 5,
    ):
        super().__init__()
        if alphas is None:
            alphas = [0.25] * num_classes
        self.losses = nn.ModuleList([
            SigmoidFocalLoss(alpha=alphas[i], gamma=gamma)
            for i in range(num_classes)
        ])
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = 0.0
        for i in range(self.num_classes):
            li = logits[:, i] if logits.dim() > 1 else logits
            ti = targets[:, i] if targets.dim() > 1 else targets
            total = total + self.losses[i](li, ti)
        return total / self.num_classes


# ─────────────────────────────────────────────────────────────
# 4.  LOSS FACTORY
# ─────────────────────────────────────────────────────────────

def create_cas_losses(
    loss_type: str,
    sign: str,
    sign_idx: int,
    imratios: Optional[List[float]] = None,
    lamda: Optional[float] = None,
) -> CombinedCASLoss:
    """Factory function to create the combined CAS loss for a given sign.

    Args:
        loss_type:  'cauc' (compositional AUC), 'ce' (cross-entropy),
                    'focal' (focal loss)
        sign:       CAS sign name
        sign_idx:   Index in 5-class output
        imratios:   Class prevalences for AUC losses
        lamda:      Override lambda (None = use TAOD-Net optimal)

    Returns:
        CombinedCASLoss instance
    """
    if imratios is None:
        imratios = [0.34, 0.42, 0.83, 0.12, 0.10]

    if loss_type == 'cauc':
        ml_loss = CompositionalAUCMultiLabel(
            num_classes=5, imratios=imratios
        )
        bi_loss = CompositionalAUCLoss(imratio=imratios[sign_idx])
    elif loss_type == 'ce':
        ml_loss = nn.BCEWithLogitsLoss(reduction='mean')
        bi_loss = nn.BCEWithLogitsLoss(reduction='mean')

        # Wrap ml_loss to handle multi-label
        class MLWrapper(nn.Module):
            def __init__(self, base_loss):
                super().__init__()
                self.base_loss = base_loss
            def forward(self, logits, targets):
                return self.base_loss(logits, targets)
        ml_loss = MLWrapper(ml_loss)
    elif loss_type == 'focal':
        alphas = imratios
        ml_loss = FocalMultiLabel(alphas=alphas, num_classes=5)
        bi_loss = SigmoidFocalLoss(alpha=alphas[sign_idx])
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return CombinedCASLoss(
        sign=sign,
        sign_idx=sign_idx,
        multilabel_loss=ml_loss,
        binary_loss=bi_loss,
        lamda=lamda,
    )
