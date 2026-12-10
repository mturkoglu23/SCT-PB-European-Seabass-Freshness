"""Held-out Grad-CAM explanations for the SCT-PB image classifier.

The score is the log probability after the SCT-PB decision rule. Frozen outer
fold models are used; no weights or source images are modified.
"""
from pathlib import Path
import gc, hashlib, json, sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from image_only_85 import factory
from predict_sct import SCTInference
from sct_model import SelectiveTransport

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).parent
PROJECT = HERE.parent
PAPER = HERE / "sct_fusion/paper/manuscript"
OUT = PAPER / "gradcam"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"
for folder in [OUT, FIGURES, TABLES]: folder.mkdir(parents=True, exist_ok=True)
NAMES = {3:"Çok taze", 0:"Taze", 1:"Bozulmaya yakın", 2:"Bozulmuş"}
ORDER = [3, 0, 1, 2]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "svg.fonttype":"none"})


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_examples():
    frame = pd.read_csv(HERE / "sct_fusion/oof_predictions.csv")
    frame = frame[frame.model == "sct_pair_bias"].copy()
    # Reconstruct whether the learned decision rule was active for each stored
    # outer-test prediction. Rows within every fold retain split test order.
    frame["stored_gate"] = False
    frame["stored_delta"] = 0.0
    for fold in range(1,6):
        mask = frame.fold == fold
        cache = dict(np.load(HERE / f"sct_fusion/probability_cache/fold_{fold}.npz"))
        head = SelectiveTransport("sct_pair_bias").double()
        head.load_state_dict(torch.load(HERE / f"sct_fusion/checkpoints/sct_pair_bias/fold_{fold}/weights.pt", map_location="cpu", weights_only=True))
        with torch.inference_mode():
            _, detail = head(torch.tensor(cache["test_e"],dtype=torch.float64), torch.tensor(cache["test_c"],dtype=torch.float64), details=True)
        assert int(mask.sum()) == len(detail["gate"])
        frame.loc[mask,"stored_gate"] = detail["gate"].numpy() > 0
        frame.loc[mask,"stored_delta"] = detail["delta"].numpy()
    frame["target_probability"] = [r[f"p_{int(r.label)}"] for _, r in frame.iterrows()]
    correct = frame[frame.label == frame.prediction].copy()
    selected = []
    for position, label in enumerate(ORDER, 1):
        candidates = correct[correct.label == label].copy()
        target = candidates.target_probability.quantile(.5)
        candidates["distance"] = (candidates.target_probability - target).abs()
        row = candidates.sort_values(["distance", "filename"]).iloc[0].to_dict()
        row.update(sample_id=f"M{position}", confidence_quantile=.5,
                   selection_target=float(target), eligible_class_n=len(candidates), selection_group="median correct")
        selected.append(row)
    active = correct[(correct.stored_gate) & (correct.stored_delta.abs() > 1e-9)].copy()
    # The selected SCT-PB rule is active only in one outer fold. Use four
    # distinct correct active cases with the largest absolute learned shifts.
    for position, (_, row) in enumerate(active.sort_values(["stored_delta","filename"],key=lambda s:s.abs() if s.name=="stored_delta" else s,ascending=False).head(4).iterrows(),1):
        item=row.to_dict(); item.update(sample_id=f"A{position}", confidence_quantile=np.nan,
                                        selection_target=np.nan, eligible_class_n=len(active), selection_group="active correct")
        selected.append(item)
    assert len(active) >= 4
    result = pd.DataFrame(selected)
    assert result.filename.is_unique
    result.to_csv(OUT / "selected_examples.csv", index=False, encoding="utf-8-sig")
    protocol = dict(
        model="SCT-PB without CEG-Local",
        selection="Four class-balanced median correct predictions plus four distinct correct predictions with the largest absolute active SCT-PB shifts; ties by filename",
        selected_before_heatmaps=True,
        target="log of final SCT-PB probability for the correctly predicted class",
        layers=["EfficientNetV2-S last spatial feature map", "ConvNeXt-Tiny last spatial feature map"],
        combination="bilinear resize signed branch maps, sum, ReLU, one min-max normalization",
        scope="Eight selected correct held-out images; qualitative explanation, not anatomical localization validation",
    )
    (OUT / "selection_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def load_model(fold):
    export = HERE / f"sct_fusion/exports/sct_pair_bias/fold_{fold}.pt"
    data = torch.load(export, map_location="cpu", weights_only=True)
    assert data["mode"] == "sct_pair_bias" and data["fold"] == fold
    assert data["model_sha256"] == sha(HERE / "sct_model.py")
    efficient, _, _ = factory("v2s_384", pretrained=False)
    convnext, _, _ = factory("convnext_320", pretrained=False)
    model = SCTInference(efficient, convnext, SelectiveTransport("sct_pair_bias").double())
    model.load_state_dict(data["state_dict"], strict=True)
    model = model.cuda().eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    return model, data, export


def inputs_from_rgb(rgb):
    result = []
    for size in [384, 320]:
        transform = T.Compose([T.Resize((size,size)), T.ToTensor(),
                               T.Normalize([.485,.456,.406],[.229,.224,.225])])
        result.append(transform(rgb)[None].cuda())
    return tuple(result)


def differentiated(model, inputs):
    with torch.no_grad():
        efficient_map = model.efficient.features(inputs[0])
        convnext_map = model.convnext.features(inputs[1])
    efficient_map = efficient_map.detach().requires_grad_(True)
    convnext_map = convnext_map.detach().requires_grad_(True)
    pe = model.efficient.classifier(efficient_map.mean((-2,-1))).float().softmax(1).double()
    pc = model.convnext.classifier(convnext_map.mean((-2,-1), keepdim=True)).float().softmax(1).double()
    q, detail = model.transport(pe, pc, details=True)
    return q, (efficient_map, convnext_map), pe, pc, detail


def raw_cam(activation, gradient):
    weights = gradient.mean((-2,-1), keepdim=True)
    raw = (weights * activation).sum(1, keepdim=True)
    assert torch.isfinite(raw).all() and torch.isfinite(gradient).all()
    return raw


def normalized(array):
    array = np.maximum(array, 0)
    span = float(array.max() - array.min())
    return (array - array.min()) / span if span > 0 else np.zeros_like(array), span


def overlay(rgb, heat):
    color = plt.get_cmap("turbo")(heat)[...,:3]
    return np.clip(.55 * np.asarray(rgb, dtype=float) / 255 + .45 * color, 0, 1)


def panel(records, prefix, stem, order):
    fig, axes = plt.subplots(4, 2, figsize=(7.5, 10.0))
    fig.subplots_adjust(left=.035, right=.985, top=.94, bottom=.08, hspace=.40, wspace=.06)
    axes[0,0].set_title("Model girdisi", fontsize=10, fontweight="bold")
    axes[0,1].set_title("SCT-PB birleşik Grad-CAM", fontsize=10, fontweight="bold")
    for row, key in enumerate(order):
        record = next(x for x in records if x["sample_id"] == f"{prefix}{row+1}")
        arrays = np.load(OUT / record["arrays"])
        image = arrays["input_rgb"]
        axes[row,0].imshow(image); axes[row,1].imshow(image)
        axes[row,1].imshow(arrays["combined_384"], cmap="turbo", vmin=0, vmax=1, alpha=.45)
        for axis in axes[row]: axis.set_axis_off()
        status = "aktif" if record["transport_active"] else "kimlik"
        axes[row,0].text(.5,-.08,f"{record['sample_id']} · {record['class_name']} · Kat {record['fold']}",transform=axes[row,0].transAxes,ha="center",va="top",fontsize=8)
        axes[row,1].text(.5,-.08,f"Doğru tahmin · p={record['probability']:.3f} · SCT {status}",transform=axes[row,1].transAxes,ha="center",va="top",fontsize=8)
    color_axis = fig.add_axes([.32,.035,.42,.012])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap="turbo"),cax=color_axis,orientation="horizontal")
    bar.set_ticks([0,.5,1]); bar.ax.tick_params(labelsize=7); bar.set_label("Normalize pozitif katkı",fontsize=8)
    fig.savefig(FIGURES / f"{stem}.png", dpi=450, facecolor="white")
    fig.savefig(FIGURES / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def explain(rows=None):
    torch.set_num_threads(4)
    rows = select_examples() if rows is None else rows
    manifest_frame = pd.read_csv(PROJECT / "results/dataset_analysis/manifest.csv")
    manifest = manifest_frame.set_index("filename")
    split_data = json.loads((PROJECT / "results/splits.json").read_text())
    splits = {item["fold"]:item for item in split_data["splits"]}
    index = {name:i for i,name in enumerate(manifest_frame.filename)}
    records = []
    for fold, group in rows.groupby("fold"):
        fold = int(fold); model, data, weights = load_model(fold); before = sha(weights)
        for _, row in group.iterrows():
            name = row.filename; entry = manifest.loc[name]; split = splits[fold]
            assert index[name] in split["test"] and index[name] not in split["train"] and index[name] not in split["val"]
            with Image.open(entry.cache_path) as source: rgb = source.convert("RGB")
            inputs = inputs_from_rgb(rgb)
            with torch.inference_mode(): reference = model(inputs)[0].cpu().numpy()
            q, maps, pe, pc, detail = differentiated(model, inputs)
            actual = q[0].detach().cpu().numpy()
            assert np.max(np.abs(reference - actual)) < 1e-8
            stored = np.array([row[f"p_{k}"] for k in range(4)])
            delta = float(np.max(np.abs(stored - actual)))
            label = int(row.label)
            assert actual.argmax() == int(row.prediction) == label and delta < .002
            gradients = torch.autograd.grad(q[0,label].log(), maps)
            raw_maps = [raw_cam(a,g) for a,g in zip(maps,gradients)]
            resized = [F.interpolate(raw, size=(384,384), mode="bilinear", align_corners=False) for raw in raw_maps]
            combined_raw = (resized[0] + resized[1])[0,0].detach().cpu().numpy()
            combined, span = normalized(combined_raw)
            arrays = dict(input_rgb=np.asarray(rgb), combined_raw=combined_raw, combined_384=combined,
                          efficient_raw=raw_maps[0][0,0].detach().cpu().numpy(),
                          convnext_raw=raw_maps[1][0,0].detach().cpu().numpy(),
                          probabilities=actual, efficient_probabilities=pe[0].detach().cpu().numpy(),
                          convnext_probabilities=pc[0].detach().cpu().numpy())
            record = dict(sample_id=row.sample_id, filename=name, label=label, class_name=NAMES[label], fold=fold,
                          probability=float(actual[label]), prediction=int(actual.argmax()),
                          transport_active=bool(detail["gate"][0] > 0), logodds_shift=float(detail["delta"][0]),
                          positive_span=span, oof_max_abs_delta=delta, wrapper_max_abs_delta=float(np.max(np.abs(reference-actual))),
                          source_image_sha256=entry.sha256, weights_sha256=before, test_only=True,
                          arrays=f"{row.sample_id}_maps.npz")
            np.savez_compressed(OUT / record["arrays"], **arrays)
            rgb.save(OUT / f"{row.sample_id}_input.png")
            plt.imsave(OUT / f"{row.sample_id}_combined_overlay.png", overlay(rgb, combined))
            records.append(record)
            print(row.sample_id, NAMES[label], fold, f"p={actual[label]:.4f}", "active", record["transport_active"], flush=True)
        assert sha(weights) == before
        del model; gc.collect(); torch.cuda.empty_cache()
    records.sort(key=lambda x:x["sample_id"])
    (OUT / "gradcam_audit.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(records).to_csv(TABLES / "gradcam_examples.csv", index=False, encoding="utf-8-sig")
    panel(records, "M", "fig08_sct_gradcam_median", ORDER)
    panel(records, "A", "fig09_sct_gradcam_active", [None]*4)
    return records


if __name__ == "__main__":
    result = explain()
    print("COMPLETE", len(result), "held-out correct SCT-PB examples")
