import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from src.head import load_head
from src.meaa import arbitrate, calibrate
from src.metrics import auroc, aupr, fpr_at_95_tpr, oscr, percentile, split_lines
from src.model import Backbone, read_json

DATA_DIRS = {"aid": "AID", "ucm": "UCM", "nwpu": "NWPU-RESISC45"}
MAHA_LAMBDA = 0.02
KB_CONF_MIN = 0.8


def answer_of(rel, mapping):
    return mapping[rel.split("/", 1)[0].replace("_", "")]


def shrink_cov(mat):
    zc = mat - mat.mean(0, keepdim=True)
    n, d = zc.shape
    cov = zc.T @ zc / max(n - 1, 1)
    trace = torch.trace(cov) / d
    return (1 - MAHA_LAMBDA) * cov + MAHA_LAMBDA * trace * torch.eye(d, device=cov.device)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATA_DIRS))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--classes", required=True)
    p.add_argument("--seen", required=True)
    p.add_argument("--test-split", required=True)
    p.add_argument("--train-split", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--maha-k", type=int, default=16)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--per-class-limit", type=int, default=0)
    p.add_argument("--unk-q", type=float, default=0.95)
    return p.parse_args()


def main():
    args = parse_args()
    full = read_json(args.classes)
    seen_cfg = read_json(args.seen)
    mapping = {c["directory"].replace("_", ""): c["answer"] for c in full["classes"]}
    seen_names = [c["answer"] for c in seen_cfg["classes"]]
    seen_dirs = {c["directory"].replace("_", "") for c in seen_cfg["classes"]}
    num_classes = len(seen_names)

    backbone = Backbone(args.checkpoint, max_options=num_classes + 1, device=args.device)
    head = load_head(args.head, map_location=backbone.device.type)
    head = head.to(backbone.device)
    context = backbone.config.get("context", "")
    question = backbone.config.get("question", "Which scene does this image show?")

    def slot_of(rel):
        return backbone.slot(Path(args.data_root) / rel, seen_names, context, question)

    train_lines = split_lines(args.train_split)
    random.Random(42).shuffle(train_lines)
    groups = {}
    for line in train_lines:
        groups.setdefault(line.split("/", 1)[0], []).append(line)

    refs = []
    for name in sorted(groups):
        for rel in groups[name][:args.maha_k]:
            refs.append((slot_of(rel), name))
    z_ref = torch.stack([z for z, _ in refs])
    y_ref = [name for _, name in refs]
    protos = torch.stack([z_ref[[i for i, y in enumerate(y_ref) if y == c]].mean(0)
                          for c in sorted(set(y_ref))])
    cov_inv = torch.linalg.inv(shrink_cov(z_ref)).float()

    n_val = max(1, int(len(train_lines) * args.val_frac))
    val_lines = train_lines[:n_val]
    kb = []
    val_stats = []
    for rel in val_lines:
        z = slot_of(rel)
        r = head.read(z.unsqueeze(0))
        conf = float(r["conf"][0])
        p_unk = float(r["p_unk"][0])
        if conf >= KB_CONF_MIN:
            kb.append(z)
        val_stats.append((conf, float(r["margin"][0]), p_unk, z))

    def kb_dist(z):
        if not kb:
            return 1.0
        return min(1 - float(F.cosine_similarity(z, entry, dim=0)) for entry in kb)

    kb_loo = [kb_dist(z) for _, _, _, z in val_stats]
    th = calibrate([c for c, _, _, _ in val_stats],
                   [m for _, m, _, _ in val_stats],
                   [p for _, _, p, _ in val_stats if p is not None], kb_loo,
                   unk_q=args.unk_q)

    def per_class(lines):
        random.Random(7).shuffle(lines)
        g = {}
        for line in lines:
            g.setdefault(line.split("/", 1)[0], []).append(line)
        return [x for key in sorted(g)
                for x in (g[key][:args.per_class_limit] if args.per_class_limit else g[key])]

    test_lines = per_class(split_lines(args.test_split))
    rows_seen = [x for x in test_lines if x.split("/", 1)[0].replace("_", "") in seen_dirs]
    rows_unseen = [x for x in test_lines if x.split("/", 1)[0].replace("_", "") not in seen_dirs]

    scores = {"p_unk": {"seen": [], "unknown": []}, "maha": {"seen": [], "unknown": []}}
    correct_seen = []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_sample.jsonl").open("w", encoding="utf-8") as f:
        for rel, unseen in [(x, False) for x in rows_seen] + [(x, True) for x in rows_unseen]:
            z = slot_of(rel)
            r = head.read(z.unsqueeze(0))
            conf = float(r["conf"][0])
            margin = float(r["margin"][0])
            p_unk = float(r["p_unk"][0])
            pmax = float(r["pmax"][0])
            pred = seen_names[int(r["pred"][0])]
            true = answer_of(rel, mapping)
            ok = pred == true
            diff = z.unsqueeze(0) - protos
            maha = -float(((diff @ cov_inv) * diff).sum(-1).min())
            d_kb = kb_dist(z)
            decision, source = arbitrate(conf, margin, p_unk, pmax, d_kb, th)
            grp = "unknown" if unseen else "seen"
            scores["p_unk"][grp].append(1 - p_unk if p_unk is not None else 0.0)
            scores["maha"][grp].append(maha)
            if not unseen:
                correct_seen.append(ok)
            f.write(json.dumps(dict(rel=rel, unseen=unseen, true=true, pred=pred,
                                    decision=decision, source=source,
                                    p_unk=p_unk, pmax=pmax, msp=conf,
                                    margin=margin, kb_d=d_kb)) + "\n")

    result = dict(dataset=args.dataset, thresholds=th, n_seen=len(rows_seen),
                  n_unknown=len(rows_unseen))
    for key, group in scores.items():
        if group["seen"] and group["unknown"]:
            result[key] = dict(
                auroc=round(auroc(group["seen"], group["unknown"]), 4),
                aupr=round(aupr(group["seen"], group["unknown"]), 4),
                fpr95=fpr_at_95_tpr(group["seen"], group["unknown"]))
    if scores["maha"]["seen"] and scores["maha"]["unknown"]:
        result["oscr"] = oscr(scores["maha"]["seen"], correct_seen,
                              scores["maha"]["unknown"])

    id_scores = scores["p_unk"]["seen"]
    ood_scores = scores["p_unk"]["unknown"]
    if id_scores and ood_scores:
        cut = percentile(id_scores, 0.05)
        accepted = sum(1 for v in id_scores if v >= cut)
        correct_accepted = sum(1 for v, ok in zip(id_scores, correct_seen) if v >= cut and ok)
        rejected = sum(1 for v in ood_scores if v < cut)
        total = len(id_scores) + len(ood_scores)
        result["open_set"] = dict(
            frr=round((len(id_scores) - accepted) / len(id_scores) * 100, 2),
            urr=round(rejected / len(ood_scores) * 100, 2),
            oa=round((correct_accepted + rejected) / total * 100, 2))

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
