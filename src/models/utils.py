from torch import nn


class AttentionPooling(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(AttentionPooling, self).__init__()
        self.attn = nn.Linear(input_dim, 1)
        self.softmax = nn.Softmax(dim=1)
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        attn_weights = self.softmax(self.attn(x))
        weighted_x = x * attn_weights
        summed_x = weighted_x.sum(dim=1)
        return self.proj(summed_x)


def masked_mean_pool(x, mask):
    mask = mask.unsqueeze(-1).float()
    masked_x = x * mask
    summed_x = masked_x.sum(dim=1)
    valid_counts = mask.sum(dim=1).clamp(min=1)
    mean_x = summed_x / valid_counts
    return mean_x

