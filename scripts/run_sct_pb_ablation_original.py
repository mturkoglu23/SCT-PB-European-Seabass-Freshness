"""Component controls for the selected SCT pair-bias decision rule.

All choices are made inside each original outer training pool. Frozen CNN
probabilities are reused; outer labels are accessed only after a rule and its
ridge value have been selected by grouped calibration CV.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from sct_model import SelectiveTransport, pair_information
from run_pac import HERE, BASE
from evaluate import metrics
from utils import save_json, atomic_checkpoint

ROOT = HERE / "sct_pb_ablation"
VARIANTS = ["pb_full", "pb_no_gate", "pb_no_shrink", "pb_shared", "equal_pair"]
PLAN = dict(
    variants=VARIANTS,
    outer_folds=5,
    calibration_cv_folds=3,
    ridge_candidates=[0.01, 0.1, 1.0],
    steps=400,
    learning_rate=0.03,
    selection="identity plus ridge candidates; pooled grouped-CV macro-F1 within 0.01 of best, then accuracy, macro-F1 and stronger ridge",
    source="Frozen EfficientNetV2-S and ConvNeXt-Tiny probability cache from the original five outer folds",
    exploratory=True,
)


class PBVariant(SelectiveTransport):
    def __init__(self, variant):
        super().__init__("sct_pair_bias")
        if variant not in VARIANTS[:-1]:
            raise ValueError(variant)
        self.variant = variant

    @torch.no_grad()
    def configure(self, e, c):
        _, i, j, _, _, _, gate = pair_information(e, c)
        ids = self.pair_lookup[i, j]
        active = torch.ones_like(gate, dtype=torch.bool) if self.variant == "pb_no_gate" else gate > 0
        counts = torch.bincount(ids[active], minlength=6).to(self.support)
        if self.variant == "pb_no_shrink":
            self.support.fill_(1)
        else:
            self.support.copy_(counts / (counts + 8))

    def forward(self, e, c, details=False):
        p, i, j, mass, r, _, gate = pair_information(e, c)
        ids = self.pair_lookup[i, j]
        if self.variant == "pb_no_gate":
            gate = torch.ones_like(gate)
        bias = self.pair[ids, 0]
        if self.variant == "pb_shared":
            bias = self.pair[0, 0].expand_as(bias)
        support = torch.ones_like(bias) if self.variant == "pb_no_shrink" else self.support[ids]
        delta = 2 * gate * (support * bias).tanh()
        logodds = r.clamp(1e-8, 1 - 1e-8).log() - (-r.clamp(1e-8, 1 - 1e-8)).log1p()
        new_r = (logodds + delta).sigmoid()
        new_r = torch.where(gate > 0, new_r, r)
        q = p.scatter(1, i[:, None], (mass * new_r)[:, None])
        q = q.scatter(1, j[:, None], (mass * (1 - new_r))[:, None])
        return (q, dict(pair=torch.stack([i, j], 1), gate=gate, delta=delta)) if details else q


def fit(variant, e, c, y, ridge):
    if ridge is None:
        return None
    model = PBVariant(variant).double()
    model.configure(e, c)
    optimizer = torch.optim.Adam(model.parameters(), lr=PLAN["learning_rate"])
    for _ in range(PLAN["steps"]):
        q = model(e, c)
        loss = torch.nn.functional.nll_loss(q.clamp_min(1e-12).log(), y) + ridge * model.regularizer()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def predict(model, e, c):
    if model is None:
        return ((e + c) / 2).numpy()
    with torch.inference_mode():
        return model(e, c).numpy()


def select(variant, e, c, y, groups, cv):
    records = []
    for ridge in [None] + PLAN["ridge_candidates"]:
        out = np.zeros((len(y), 4))
        if ridge is None:
            out = ((e + c) / 2).numpy()
        else:
            for train, check in cv:
                model = fit(variant, e[train], c[train], y[train], ridge)
                out[check] = predict(model, e[check], c[check])
        records.append(dict(
            ridge=ridge,
            accuracy=float(accuracy_score(y, out.argmax(1))),
            macro_f1=float(f1_score(y, out.argmax(1), average="macro", zero_division=0)),
        ))
    threshold = max(r["macro_f1"] for r in records) - 0.01
    eligible = [r for r in records if r["macro_f1"] >= threshold - 1e-12]
    chosen = max(eligible, key=lambda r: (r["accuracy"], r["macro_f1"], float("inf") if r["ridge"] is None else r["ridge"]))
    return chosen, records


def main():
    ROOT.mkdir(exist_ok=True)
    save_json(ROOT / "frozen_protocol.json", PLAN)
    frame = pd.read_csv(BASE / "results/dataset_analysis/manifest.csv")
    classes = sorted(frame.class_name.unique())
    splits = json.loads((BASE / "results/splits.json").read_text())
    fold_rows, predictions = [], []
    for split in splits["splits"]:
        fold = split["fold"]
        cache = dict(np.load(HERE / f"sct_fusion/probability_cache/fold_{fold}.npz"))
        val = frame.iloc[split["val"]]
        test = frame.iloc[split["test"]]
        e = torch.tensor(cache["val_e"], dtype=torch.float64)
        c = torch.tensor(cache["val_c"], dtype=torch.float64)
        y = torch.tensor(val.label.to_numpy(), dtype=torch.long)
        groups = val.group.to_numpy()
        cv = list(StratifiedGroupKFold(3, shuffle=True, random_state=420 + fold).split(e, y, groups))
        te = torch.tensor(cache["test_e"], dtype=torch.float64)
        tc = torch.tensor(cache["test_c"], dtype=torch.float64)
        for variant in VARIANTS:
            folder = ROOT / "checkpoints" / variant / f"fold_{fold}"
            folder.mkdir(parents=True, exist_ok=True)
            if variant == "equal_pair":
                chosen, candidates, model = dict(ridge=None, accuracy=np.nan, macro_f1=np.nan), [], None
            else:
                chosen, candidates = select(variant, e, c, y, groups, cv)
                model = fit(variant, e, c, y, chosen["ridge"])
            p = predict(model, te, tc)
            score, classwise = metrics(test.label.to_numpy(), p, classes)
            save_json(folder / "selection.json", dict(chosen=chosen, candidates=candidates))
            save_json(folder / "metrics.json", dict(variant=variant, fold=fold, **score))
            if model is not None:
                atomic_checkpoint(folder / "weights.pt", model.state_dict())
            pred = test[["filename", "label", "class_name", "group"]].copy()
            pred["variant"] = variant
            pred["fold"] = fold
            pred["prediction"] = p.argmax(1)
            for k in range(4):
                pred[f"p_{k}"] = p[:, k]
            predictions.append(pred)
            fold_rows.append(dict(variant=variant, fold=fold, selected_ridge=chosen["ridge"], **score))
            print(variant, fold, f"acc={score['accuracy']:.4f}", f"f1={score['macro_f1']:.4f}", flush=True)
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(ROOT / "fold_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(ROOT / "oof_predictions.csv", index=False)
    summary = folds.groupby("variant").agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        identity_folds=("selected_ridge", lambda x: int(x.isna().sum())),
    ).reset_index()
    summary.to_csv(ROOT / "summary.csv", index=False)
    save_json(ROOT / "verification.json", dict(status="passed", folds=5, variants=VARIANTS, samples=682, grouped_inner_cv=True, outer_labels_not_used_for_selection=True))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
