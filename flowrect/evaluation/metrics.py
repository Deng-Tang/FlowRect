import math
from collections import defaultdict
from statistics import fmean


def bit_accuracy(prediction, target):
    if not target:
        return 0.0
    correct = sum(
        first == second
        for first, second in zip(prediction[: len(target)], target)
    )
    return correct / len(target)


def official_roc_point(positive_scores, negative_scores, target_fpr=1e-6):
    """Released T2SMark protocol: last ROC point with empirical FPR < target."""
    if not positive_scores or not negative_scores:
        return {
            "threshold_score": "",
            "observed_fpr": "",
            "tpr": "",
        }
    thresholds = [math.inf] + sorted(
        set(positive_scores + negative_scores), reverse=True
    )
    selected = (math.inf, 0.0, 0.0)
    for threshold in thresholds:
        fpr = (
            sum(score >= threshold for score in negative_scores)
            / len(negative_scores)
        )
        if fpr < target_fpr:
            tpr = (
                sum(score >= threshold for score in positive_scores)
                / len(positive_scores)
            )
            selected = threshold, fpr, tpr
    threshold, fpr, tpr = selected
    return {
        "threshold_score": (
            "" if math.isinf(threshold) else float(threshold)
        ),
        "observed_fpr": float(fpr),
        "tpr": float(tpr),
    }


def summarize_t2smark(rows, target_fpr=1e-6):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["attack"])].append(row)
    summaries = []
    for attack, attack_rows in grouped.items():
        valid = [row for row in attack_rows if not row.get("error")]
        positive = [
            float(row["norm1_w"])
            for row in valid
            if row.get("norm1_w") not in ("", None)
        ]
        negative = [
            float(row["norm1_no_w"])
            for row in valid
            if row.get("norm1_no_w") not in ("", None)
        ]
        roc = official_roc_point(positive, negative, target_fpr)
        bit_accuracies = [float(row["bit_accuracy"]) for row in valid]
        tpr = roc["tpr"]
        summaries.append(
            {
                "attack": attack,
                "num_images": len(valid),
                "payload_bits": 64,
                "mean_bit_accuracy": (
                    fmean(bit_accuracies) if bit_accuracies else 0.0
                ),
                "target_fpr": target_fpr,
                "detection_metric": "first_stage_projection_l1",
                "threshold_score": roc["threshold_score"],
                "observed_fpr": roc["observed_fpr"],
                "num_positive_scores": len(positive),
                "num_negative_scores": len(negative),
                "TPR": tpr,
                "FNR": "" if tpr == "" else 1.0 - float(tpr),
            }
        )
    return sorted(summaries, key=lambda row: row["attack"])


def summarize_gs(rows, target_fpr=1e-6):
    """Use the smallest matching-bit count meeting the fair-bit tail bound."""
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between 0 and 1")
    threshold = next(
        k for k in range(66)
        if sum(math.comb(64, i) for i in range(k, 65)) / 2**64 <= target_fpr
    )
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["attack"]].append(row)
    summaries = []
    for attack, group in sorted(grouped.items()):
        valid = [row for row in group if not row["error"]]
        hits = sum(row["correct_bits"] >= threshold for row in valid)
        summaries.append({
            "attack": attack, "num_images": len(valid), "payload_bits": 64,
            "mean_bit_accuracy": fmean(row["bit_accuracy"] for row in valid) if valid else "",
            "target_fpr": target_fpr, "threshold_bits": threshold,
            "TPR": hits / len(valid) if valid else "",
            "FNR": 1 - hits / len(valid) if valid else "",
        })
    return summaries
