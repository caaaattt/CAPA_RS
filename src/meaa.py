import json
from pathlib import Path


def quantile(values, q):
    s = sorted(values)
    if not s:
        return 0.0
    return s[min(int(q * (len(s) - 1)), len(s) - 1)]


def calibrate(conf, margin, p_unk, kb_loo, unk_q=0.95):
    floor = 1e-3
    theta_unk = max(quantile(p_unk, unk_q), floor) if p_unk else 1.1
    theta_mid = max(min(quantile(p_unk, 0.75), theta_unk), floor) if p_unk else 1.1
    return dict(
        theta_conf=quantile(conf, 0.05),
        theta_margin=quantile(margin, 0.05),
        theta_unk=theta_unk,
        theta_unk_mid=theta_mid,
        tau_kb=quantile(kb_loo, 0.95),
    )


def arbitrate(conf, margin, p_unk, pmax, kb_d, th):
    if p_unk > pmax or p_unk > th["theta_unk"]:
        return "REJECT", "endogenous"
    swing = conf < th["theta_conf"] or margin < th["theta_margin"]
    kb_far = kb_d > th["tau_kb"]
    if swing and kb_far:
        return "REJECT", "dual_uncertainty"
    if p_unk > th["theta_unk_mid"] and kb_far:
        return "REJECT", "strong_unknown"
    if swing:
        return "ACCEPT", "low_confidence"
    if kb_far:
        return "REJECT", "geometry"
    return "ACCEPT", "high"


def save_thresholds(path, th):
    Path(path).write_text(json.dumps(th, indent=2), encoding="utf-8")


def load_thresholds(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
