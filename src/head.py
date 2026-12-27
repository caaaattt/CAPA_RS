import torch
from torch import nn
from torch.nn import functional as F


class ReadoutHead(nn.Module):
    def __init__(self, dim, num_classes, rank=16):
        super().__init__()
        self.num_classes = num_classes
        self.base = nn.Parameter(torch.zeros(num_classes + 1, dim))
        self.offset = nn.Parameter(torch.zeros(dim))
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, num_classes + 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def set_base(self, weight):
        with torch.no_grad():
            self.base.copy_(weight.float())

    @property
    def rows(self):
        rows = self.base.clone()
        rows[-1] = rows[-1] + self.offset
        return rows

    def logits(self, z):
        return F.linear(z, self.rows) + self.up(self.down(z))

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
                       rank=data.get("rank", 16))
    head.load_state_dict(data["state"])
    return head.eval()
