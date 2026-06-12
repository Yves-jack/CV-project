import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from social_role.models import average_by_user, best_threshold


class ScoreCalibrator(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def standardize_pair(valid_matrix, test_matrix):
    mean = valid_matrix.mean(axis=0, keepdims=True)
    std = valid_matrix.std(axis=0, keepdims=True) + 1e-6
    return (valid_matrix - mean) / std, (test_matrix - mean) / std


def make_stack_features(deep_scores, teacher_scores):
    deep_scores = np.asarray(deep_scores, dtype=np.float32)
    teacher_scores = np.asarray(teacher_scores, dtype=np.float32)
    return np.column_stack(
        [
            deep_scores,
            teacher_scores,
            0.5 * (deep_scores + teacher_scores),
            teacher_scores - deep_scores,
            deep_scores * teacher_scores,
        ]
    ).astype(np.float32)


def fit_score_calibrator(valid_matrix, y_valid, valid_tweets, test_matrix, test_tweets, device):
    valid_matrix, test_matrix = standardize_pair(valid_matrix.astype(np.float32), test_matrix.astype(np.float32))
    x_valid = torch.from_numpy(valid_matrix).float()
    y_tensor = torch.from_numpy(y_valid.astype(np.float32))
    loader = DataLoader(TensorDataset(x_valid, y_tensor), batch_size=2048, shuffle=True)

    model = ScoreCalibrator(valid_matrix.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-3)
    criterion = nn.BCEWithLogitsLoss()
    best = {"acc": -1.0, "threshold": 0.0, "state": None}

    for epoch in range(1, 121):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        if epoch == 1 or epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(x_valid.to(device)).cpu().numpy()
            grouped = average_by_user(valid_tweets, logits)
            acc, threshold, pos = best_threshold(grouped, y_valid)
            print(
                f"calibrator_epoch={epoch} validation_accuracy={acc:.4f} "
                f"threshold={threshold:.6f} positive_rate={pos:.4f}",
                flush=True,
            )
            if acc > best["acc"]:
                best = {
                    "acc": acc,
                    "threshold": threshold,
                    "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                }

    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.from_numpy(test_matrix).float().to(device)).cpu().numpy()
    test_group_logits = average_by_user(test_tweets, test_logits)
    print(f"best calibrator validation_accuracy={best['acc']:.4f}, threshold={best['threshold']:.6f}", flush=True)
    return test_group_logits, best["threshold"], best["acc"]
