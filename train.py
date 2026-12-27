import argparse
import copy
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from src.head import ReadoutHead
from src.metrics import split_lines
from src.model import Backbone, read_json


def answer_of(rel, mapping):
    return mapping[rel.split("/", 1)[0].replace("_", "")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--mask-weight", type=float, default=0.5)
    p.add_argument("--control-weight", type=float, default=0.25)
    p.add_argument("--ood-weight", type=float, default=0.3)
    p.add_argument("--pair-weight", type=float, default=0.3)
    p.add_argument("--rank", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)
    random.seed(42)
    cfg = read_json(args.config)
    full = read_json(cfg["classes"])
    mapping = {c["directory"].replace("_", ""): c["answer"] for c in full["classes"]}
    names = [c["answer"] for c in full["classes"]]
    num_classes = len(names)
    name_to_idx = {name: i for i, name in enumerate(names)}

    backbone = Backbone(args.checkpoint, max_options=num_classes + 1, device=args.device)
    context = cfg.get("context", "")
    question = cfg.get("question", "Which scene does this image show?")

    def build_features(split_path, max_per_class=0):
        lines = split_lines(split_path)
        if max_per_class:
            random.Random(42).shuffle(lines)
            groups = {}
            for line in lines:
                groups.setdefault(line.split("/", 1)[0], []).append(line)
            lines = [x for group in groups.values() for x in group[:max_per_class]]
        rng = random.Random(42)
        normal, masked, control, labels = [], [], [], []
        for rel in lines:
            cls = answer_of(rel, mapping)
            image = Path(cfg["data_root"]) / rel
            y = name_to_idx[cls]
            normal.append(backbone.slot(image, names, context, question))
            pool = [c for c in names if c != cls]
            names_m = list(names)
            names_m[y] = rng.choice(pool)
            masked.append(backbone.slot(image, names_m, context, question))
            k = rng.choice([i for i in range(num_classes) if i != y])
            names_c = list(names)
            names_c[k] = rng.choice(pool)
            control.append(backbone.slot(image, names_c, context, question))
            labels.append(y)
        return (torch.stack(normal), torch.stack(masked), torch.stack(control),
                torch.tensor(labels, dtype=torch.long))

    ha, hb, hc, y = build_features(cfg["train_split"], cfg.get("max_per_class", 0))
    va, vb, _, vy = build_features(cfg["val_split"], cfg.get("max_per_class", 0))
    lm_head = backbone.model.get_output_embeddings()
    option_w = lm_head.weight[backbone.option_tokens[:num_classes]].detach().cpu()
    unk_id = backbone.tokenizer.convert_tokens_to_ids("[UNKNOWN]")
    if unk_id is not None and 0 <= unk_id < lm_head.weight.shape[0]:
        unk_w = lm_head.weight[unk_id:unk_id + 1].detach().cpu()
    else:
        unk_w = option_w.mean(0, keepdim=True)
    base = torch.cat([option_w, unk_w], 0)

    head = ReadoutHead(dim=ha.shape[1], num_classes=num_classes, rank=args.rank)
    head.set_base(base)
    opt = torch.optim.AdamW(
        [head.offset, head.down.weight, head.up.weight],
        lr=args.lr)
    unk_target = num_classes
    best_score, best_state = -1.0, None

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(y), (min(64, len(y)),))
        loss = (1 - args.mask_weight - args.control_weight) * F.cross_entropy(
            head.logits(ha[idx]), y[idx])
        loss = loss + args.mask_weight * F.cross_entropy(
            head.logits(hb[idx]), torch.full_like(y[idx], unk_target))
        loss = loss + args.control_weight * F.cross_entropy(
            head.logits(hc[idx]), y[idx])
        if args.ood_weight > 0 and args.pair_weight > 0:
            j = torch.randint(0, len(vb), (idx.numel(),))
            loss = loss + args.ood_weight * F.cross_entropy(
                head.logits(vb[j]), torch.full_like(y[idx], unk_target))
            p_ood = head.read(vb[j])["p_unk"]
            p_known = head.read(ha[idx])["p_unk"]
            loss = loss + args.pair_weight * F.softplus(-(p_ood - p_known)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == args.steps:
            head.eval()
            with torch.no_grad():
                acc = (head.logits(va).argmax(-1) == vy).float().mean().item()
            head.train()
            if acc > best_score:
                best_score, best_state = acc, copy.deepcopy(head.state())

    head.load_state_dict(best_state)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(dim=ha.shape[1], num_classes=num_classes, rank=args.rank,
                    state=head.state()), out / "head.pt")
    (out / "train_config.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
