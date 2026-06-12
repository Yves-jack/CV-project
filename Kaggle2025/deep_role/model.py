import torch
from torch import nn


class DeepSocialRoleModel(nn.Module):
    def __init__(self, num_buckets, dense_dim, embed_dim, dense_hidden, hidden_dim, dropout):
        super().__init__()
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean", include_last_offset=True)
        self.dense_net = nn.Sequential(
            nn.Linear(dense_dim, dense_hidden),
            nn.BatchNorm1d(dense_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + dense_hidden, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, 1),
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, offsets, dense):
        text_vec = self.embedding(token_ids, offsets)
        dense_vec = self.dense_net(dense)
        features = torch.cat([text_vec, dense_vec], dim=1)
        return self.classifier(features).squeeze(1)
