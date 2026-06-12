import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from social_role.data import group_split, read_jsonl
from social_role.models import average_by_user, best_threshold, write_submission

from .config import (
    BATCH_SIZE,
    DENSE_HIDDEN,
    DROPOUT,
    EMBED_DIM,
    EPOCHS,
    FINAL_EPOCHS,
    HIDDEN_DIM,
    LR,
    NUM_BUCKETS,
    OUTPUT_PATH,
    RANDOM_SEED,
    STACKING_SEEDS,
    TEST_PATH,
    TRAIN_PATH,
    VALIDATION_SEED,
    WEIGHT_DECAY,
)
from .calibrator import fit_score_calibrator, make_stack_features
from .dataset import RoleDataset, collate_labeled, collate_unlabeled
from .features import build_deep_features
from .model import DeepSocialRoleModel
from .teacher import build_sparse_feature_matrices, sparse_teacher_test_scores, sparse_teacher_valid_scores


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def make_model(dense_dim, device):
    return DeepSocialRoleModel(
        num_buckets=NUM_BUCKETS,
        dense_dim=dense_dim,
        embed_dim=EMBED_DIM,
        dense_hidden=DENSE_HIDDEN,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    ).to(device)


def predict_logits(model, loader, device, n_rows):
    model.eval()
    logits = np.zeros(n_rows, dtype=np.float32)
    with torch.no_grad():
        for token_ids, offsets, dense, indexes in loader:
            token_ids = token_ids.to(device, non_blocking=True)
            offsets = offsets.to(device, non_blocking=True)
            dense = dense.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                batch_logits = model(token_ids, offsets, dense)
            logits[indexes] = batch_logits.float().cpu().numpy()
    return logits


def train_model(model, train_loader, valid_loader, y_valid, valid_tweets, device, epochs, pos_weight):
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = {"acc": -1.0, "threshold": 0.0, "state": None, "epoch": 1}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for token_ids, offsets, dense, labels, _ in train_loader:
            token_ids = token_ids.to(device, non_blocking=True)
            offsets = offsets.to(device, non_blocking=True)
            dense = dense.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(token_ids, offsets, dense)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.numel()
            total_loss += float(loss.detach().cpu()) * batch_size
            seen += batch_size

        valid_logits = predict_logits(model, valid_loader, device, len(y_valid))
        grouped = average_by_user(valid_tweets, valid_logits)
        acc, threshold, pos = best_threshold(grouped, y_valid)
        print(
            f"epoch={epoch} loss={total_loss / max(1, seen):.5f} "
            f"valid_accuracy={acc:.4f} threshold={threshold:.6f} positive_rate={pos:.4f}",
            flush=True,
        )
        if acc > best["acc"]:
            best = {
                "acc": acc,
                "threshold": threshold,
                "epoch": epoch,
                "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            }

    model.load_state_dict(best["state"])
    return best["acc"], best["threshold"], best["epoch"]


def train_final_model(model, train_loader, device, epochs, pos_weight):
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for token_ids, offsets, dense, labels, _ in train_loader:
            token_ids = token_ids.to(device, non_blocking=True)
            offsets = offsets.to(device, non_blocking=True)
            dense = dense.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(token_ids, offsets, dense)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.numel()
            total_loss += float(loss.detach().cpu()) * batch_size
            seen += batch_size
        print(f"final_epoch={epoch} loss={total_loss / max(1, seen):.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train a PyTorch GPU social-role classifier.")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--final-epochs", type=int, default=FINAL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=0, help="Debug only: use a small prefix of train/test rows.")
    parser.add_argument("--no-final", action="store_true", help="Only run validation training; do not write prediction.csv.")
    parser.add_argument("--no-teacher", action="store_true", help="Disable sparse teacher stacking.")
    parser.add_argument("--single-split", action="store_true", help="Use one validation split instead of multi-split OOF stacking.")
    args = parser.parse_args()

    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device={device}", flush=True)
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)

    print("reading data", flush=True)
    train_tweets, y, _ = read_jsonl(TRAIN_PATH, has_label=True)
    test_tweets, _, test_ids = read_jsonl(TEST_PATH, has_label=False)
    if args.limit:
        train_tweets = train_tweets[: args.limit]
        y = y[: args.limit]
        test_tweets = test_tweets[: max(1000, args.limit // 2)]
        test_ids = test_ids[: len(test_tweets)]
        print(f"debug limit: train={len(train_tweets)}, test={len(test_tweets)}", flush=True)
    print(f"train rows={len(train_tweets)}, positive_rate={y.mean():.4f}", flush=True)

    train_tokens, train_dense, test_tokens, test_dense = build_deep_features(train_tweets, test_tweets)
    seeds = [VALIDATION_SEED] if args.single_split or args.limit else STACKING_SEEDS
    split_outputs = []
    best_epochs = []
    for split_no, seed in enumerate(seeds, 1):
        train_idx, valid_idx = group_split(train_tweets, y, seed=seed)
        valid_tweets = [train_tweets[i] for i in valid_idx]
        y_valid = y[valid_idx]
        print(f"group split {split_no}/{len(seeds)} seed={seed}: train={len(train_idx)}, valid={len(valid_idx)}", flush=True)

        train_loader = DataLoader(
            RoleDataset(train_tokens, train_dense, y, train_idx),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=device.type == "cuda",
            collate_fn=collate_labeled,
        )
        valid_loader = DataLoader(
            RoleDataset([train_tokens[i] for i in valid_idx], train_dense[valid_idx], None),
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
            collate_fn=collate_unlabeled,
        )

        pos = float(y[train_idx].sum())
        neg = float(len(train_idx) - pos)
        pos_weight = neg / max(1.0, pos)

        seed_everything(RANDOM_SEED + split_no - 1)
        model = make_model(train_dense.shape[1], device)
        valid_acc, threshold, best_epoch = train_model(
            model, train_loader, valid_loader, y_valid, valid_tweets, device, args.epochs, pos_weight
        )
        print(
            f"best split={split_no} validation_accuracy={valid_acc:.4f}, "
            f"threshold={threshold:.6f}, best_epoch={best_epoch}",
            flush=True,
        )
        valid_logits = predict_logits(model, valid_loader, device, len(y_valid))
        split_outputs.append(
            {
                "train_idx": train_idx,
                "valid_idx": valid_idx,
                "valid_tweets": valid_tweets,
                "y_valid": y_valid,
                "deep_valid": valid_logits,
                "threshold": threshold,
                "best_epoch": best_epoch,
            }
        )
        best_epochs.append(best_epoch)

    if args.no_final:
        return

    print("training final PyTorch model on all labeled rows", flush=True)
    final_loader = DataLoader(
        RoleDataset(train_tokens, train_dense, y),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_labeled,
    )
    final_pos = float(y.sum())
    final_neg = float(len(y) - final_pos)
    final_model = make_model(train_dense.shape[1], device)
    final_epochs = args.final_epochs if args.final_epochs > 0 else max(1, int(round(float(np.mean(best_epochs)))))
    train_final_model(final_model, final_loader, device, final_epochs, final_neg / max(1.0, final_pos))

    test_loader = DataLoader(
        RoleDataset(test_tokens, test_dense, None),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        collate_fn=collate_unlabeled,
    )
    test_logits = predict_logits(final_model, test_loader, device, len(test_tokens))
    test_group_logits = average_by_user(test_tweets, test_logits)

    if args.no_teacher or args.limit:
        write_submission(OUTPUT_PATH, test_ids, test_group_logits, split_outputs[0]["threshold"])
        return

    x_sparse_train, x_sparse_test = build_sparse_feature_matrices(train_tweets, test_tweets)
    valid_stacks = []
    y_stacks = []
    tweet_stacks = []
    for split_no, output in enumerate(split_outputs, 1):
        print(f"building sparse teacher OOF scores for split {split_no}/{len(split_outputs)}", flush=True)
        teacher_valid = sparse_teacher_valid_scores(
            x_sparse_train, train_tweets, y, output["train_idx"], output["valid_idx"]
        )
        valid_stacks.append(make_stack_features(output["deep_valid"], teacher_valid))
        y_stacks.append(output["y_valid"])
        tweet_stacks.extend(output["valid_tweets"])

    teacher_test = sparse_teacher_test_scores(x_sparse_train, x_sparse_test, train_tweets, y, test_tweets)
    valid_stack = np.vstack(valid_stacks)
    y_stack = np.concatenate(y_stacks)
    test_stack = make_stack_features(test_logits, teacher_test)
    stacked_logits, stacked_threshold, _ = fit_score_calibrator(
        valid_stack, y_stack, tweet_stacks, test_stack, test_tweets, device
    )
    write_submission(OUTPUT_PATH, test_ids, stacked_logits, stacked_threshold)


if __name__ == "__main__":
    main()
