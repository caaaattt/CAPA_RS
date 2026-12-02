def split_lines(path):
    from pathlib import Path
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def auroc(score_id, score_ood):
    scores = [-s for s in score_id] + [-s for s in score_ood]
    labels = [0] * len(score_id) + [1] * len(score_ood)
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    r_pos, n1, n0 = 0.0, len(score_ood), len(score_id)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            if labels[order[k]] == 1:
                r_pos += avg
        i = j + 1
    return (r_pos - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)


def aupr(score_id, score_ood):
    scores = [-s for s in score_id] + [-s for s in score_ood]
    labels = [0] * len(score_id) + [1] * len(score_ood)
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    n_pos = sum(labels)
    tp = 0
    ap = 0.0
    prev = 0.0
    for k, (_, label) in enumerate(pairs, 1):
        if label:
            tp += 1
            rec = tp / n_pos
            ap += (rec - prev) * (tp / k)
            prev = rec
    return ap


def fpr_at_95_tpr(score_id, score_ood):
    thr = sorted(set(score_id), reverse=True)
    for t in thr:
        tpr = sum(1 for v in score_id if v >= t) / max(len(score_id), 1)
        if tpr < 0.95:
            continue
        fpr = sum(1 for v in score_ood if v >= t) / max(len(score_ood), 1)
        return round(fpr, 4)
    return 0.0


def oscr(score_id, correct_id, score_ood, min_cov=0.8):
    pairs = [(s, 1 if ok else 0) for s, ok in zip(score_id, correct_id)]
    pairs += [(s, -1) for s in score_ood]
    pairs.sort(key=lambda t: -t[0])
    n_id = max(sum(1 for _, o in pairs if o >= 0), 1)
    n_ood = max(sum(1 for _, o in pairs if o < 0), 1)
    ccr_n, fp, best = 0, 0, 0.0
    for _, o in pairs:
        if o == 1:
            ccr_n += 1
        elif o < 0:
            fp += 1
        if ccr_n < min_cov * n_id:
            continue
        ccr, fpr = ccr_n / n_id, fp / n_ood
        if ccr + fpr > 0:
            best = max(best, ccr / (ccr + fpr))
    return round(best, 4)


def percentile(values, q):
    v = sorted(values)
    if not v:
        return 0.0
    k = q * (len(v) - 1)
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)
