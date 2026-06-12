import numpy as np
import torch
from torch.utils.data import Dataset


class RoleDataset(Dataset):
    def __init__(self, token_ids, dense, y=None, indexes=None):
        self.token_ids = token_ids
        self.dense = dense
        self.y = y
        self.indexes = np.arange(len(token_ids)) if indexes is None else np.asarray(indexes)

    def __len__(self):
        return len(self.indexes)

    def __getitem__(self, item):
        idx = int(self.indexes[item])
        if self.y is None:
            return self.token_ids[idx], self.dense[idx], idx
        return self.token_ids[idx], self.dense[idx], float(self.y[idx]), idx


def collate_labeled(batch):
    arrays, dense, labels, indexes = zip(*batch)
    lengths = [len(arr) for arr in arrays]
    flat = np.concatenate(arrays) if arrays else np.array([], dtype=np.int64)
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    return (
        torch.from_numpy(flat),
        torch.from_numpy(offsets),
        torch.from_numpy(np.stack(dense).astype(np.float32)),
        torch.tensor(labels, dtype=torch.float32),
        np.asarray(indexes, dtype=np.int64),
    )


def collate_unlabeled(batch):
    arrays, dense, indexes = zip(*batch)
    lengths = [len(arr) for arr in arrays]
    flat = np.concatenate(arrays) if arrays else np.array([], dtype=np.int64)
    offsets = np.empty(len(lengths) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    return (
        torch.from_numpy(flat),
        torch.from_numpy(offsets),
        torch.from_numpy(np.stack(dense).astype(np.float32)),
        np.asarray(indexes, dtype=np.int64),
    )
