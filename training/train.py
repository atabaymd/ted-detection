"""
Training pipeline with k-fold cross-validation.
Supports binary (2-class) and multi-class (3-class) modes.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from typing import List, Dict
from tqdm import tqdm

from ted_config import Config
from models.tdn import TEDDetectionNetwork, build_tdn
from training.evaluate import evaluate_model


class Trainer:

    def __init__(self, config: Config):
        self.cfg = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Trainer] Device: {self.device}")

    def train_fold(
        self,
        model: TEDDetectionNetwork,
        train_loader: DataLoader,
        val_loader: DataLoader,
        fold_idx: int,
        class_weights: torch.Tensor = None,
    ) -> Dict:

        optimizer = Adam(
            model.parameters(),
            lr=self.cfg.train.learning_rate,
            weight_decay=self.cfg.train.weight_decay,
        )
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, self.cfg.train.epochs - self.cfg.train.warmup_epochs),
            eta_min=1e-7,
        )

        num_classes = self.cfg.model.num_classes
        weight = class_weights.to(self.device) if class_weights is not None else None
        criterion = nn.CrossEntropyLoss(weight=weight)

        best_metric = 0.0
        best_epoch = 0
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'val_metric': []}

        for epoch in range(self.cfg.train.epochs):
            model.train()
            train_loss = 0.0
            n_batches = 0

            pbar = tqdm(train_loader,
                        desc=f"F{fold_idx+1} E{epoch+1}/{self.cfg.train.epochs}",
                        leave=False)
            for batch in pbar:
                left = batch['left_eye'].to(self.device)
                right = batch['pseudo_right_eye'].to(self.device)
                labels = batch['label'].to(self.device)

                optimizer.zero_grad()
                probs, logits = model(left, right)

                if num_classes <= 2:
                    loss = criterion(logits, labels)
                else:
                    loss = criterion(logits, labels)

                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                n_batches += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            avg_train_loss = train_loss / max(n_batches, 1)

            # Validation
            val_metrics = evaluate_model(model, val_loader, self.device, num_classes)

            if epoch >= self.cfg.train.warmup_epochs:
                scheduler.step()

            # Primary metric for early stopping
            if num_classes <= 2:
                primary_metric = val_metrics.get('auc', 0)
            else:
                primary_metric = val_metrics.get('macro_auc', 0)

            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(val_metrics['loss'])
            history['val_metric'].append(primary_metric)

            print(f"  E{epoch+1:3d} | Train: {avg_train_loss:.4f} | "
                  f"Val: {val_metrics['loss']:.4f} | Metric: {primary_metric:.4f}")

            if primary_metric > best_metric:
                best_metric = primary_metric
                best_epoch = epoch + 1
                patience_counter = 0
                save_path = self.cfg.paths.model_dir / f"best_fold{fold_idx+1}.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'num_classes': num_classes,
                    'best_metric': best_metric,
                    'metrics': val_metrics,
                }, save_path)
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.train.early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        print(f"  Fold {fold_idx+1} done. Best: {best_metric:.4f} (epoch {best_epoch})")
        return {'history': history, 'best_metric': best_metric, 'best_epoch': best_epoch}

    def train_kfold(
        self,
        fold_loaders: List[tuple],
        class_weights: torch.Tensor = None,
    ) -> Dict:
        all_results = []
        for fold_idx, (train_loader, val_loader) in enumerate(fold_loaders):
            print(f"\n{'='*50}")
            print(f"  FOLD {fold_idx+1}/{len(fold_loaders)}")
            print(f"{'='*50}")

            model = build_tdn(
                pretrained=self.cfg.model.pretrained,
                fusion_method=self.cfg.model.fusion_method,
                hidden_dims=self.cfg.model.mlp_hidden_dims,
                dropout_rate=self.cfg.model.dropout_rate,
                num_classes=self.cfg.model.num_classes,
                device=self.device,
            )

            result = self.train_fold(model, train_loader, val_loader,
                                     fold_idx, class_weights)
            all_results.append(result)

        avg = np.mean([r['best_metric'] for r in all_results])
        std = np.std([r['best_metric'] for r in all_results])

        print(f"\n{'='*50}")
        print(f"  CV SUMMARY: {avg:.4f} ± {std:.4f}")
        for i, r in enumerate(all_results):
            print(f"  Fold {i+1}: {r['best_metric']:.4f}")
        print(f"{'='*50}")

        return {'fold_results': all_results, 'avg_metric': avg, 'std_metric': std}
