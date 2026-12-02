import torch
from torch import nn
from torch.nn import functional as F


class ReadoutHead(nn.Module):
    def __init__(self, dim, num_classes, rank=16, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.base = nn.Parameter(torch.zeros(num_classes + 1, dim))
        self.offset = nn.Parameter(torch.zeros(dim))
        self.center = nn.Parameter(torch.zeros(dim), requires_grad=False)
        self.scale = nn.Parameter(torch.ones(dim), requires_grad=False)
        self.down = nn.Linear(dim, rank)
        self.up = nn.Linear(rank, num_classes + 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def set_base(self, weight, features):
        with torch.no_grad():
            self.base.copy_(weight.float())
            self.center.copy_(features.mean(0))
            self.scale.copy_(features.std(0).clamp_min(0.05))

    @property
    def rows(self):
        rows = self.base.clone()
        rows[-1] = rows[-1] + self.offset
        return rows

    def logits(self, z):
        normalized = ((z - self.center) / self.scale).clamp(-6, 6)
        residual = self.up(self.dropout(self.act(self.down(normalized))))
        return F.linear(z, self.rows) + residual

    def read(self, z):
        logits = self.logits(z)
        letter = logits[:, :self.num_classes].softmax(-1)
        conf, pred = letter.max(-1)
        margin = letter.topk(2, values=True).values
        margin = margin[:, 0] - margin[:, 1]
        full = logits.softmax(-1)
        p_unk = full[:, -1]
        pmax = full[:, :self.num_classes].max(-1).values
        return dict(pred=pred, conf=conf, margin=margin, p_unk=p_unk, pmax=pmax)

    def state(self):
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}


def load_head(path, map_location="cpu"):
    data = torch.load(path, map_location=map_location, weights_only=False)
    head = ReadoutHead(dim=data["dim"], num_classes=data["num_classes"],
                       rank=data.get("rank", 16), dropout=0.0)
    head.load_state_dict(data["state"])
    return head.eval()
