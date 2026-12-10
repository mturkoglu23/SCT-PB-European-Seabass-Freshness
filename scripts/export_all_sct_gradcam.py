"""Export SCT-PB Grad-CAM comparisons for every outer-test image."""
from pathlib import Path
import gc, json, sys
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from explain_sct_gradcam import HERE, PROJECT, PAPER, NAMES, load_model, inputs_from_rgb, differentiated, raw_cam, normalized, sha

sys.stdout.reconfigure(encoding="utf-8")
ROOT = PAPER / "supplementary/all_test_gradcam"
ROOT.mkdir(parents=True, exist_ok=True)


def font(size):
    for path in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]:
        if Path(path).exists(): return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def comparison(rgb, heat, title, subtitle, output):
    base = np.asarray(rgb, dtype=float) / 255
    color = plt.get_cmap("turbo")(heat)[...,:3]
    mixed = np.clip(.55 * base + .45 * color, 0, 1)
    left = Image.fromarray((base*255).astype(np.uint8)); right = Image.fromarray((mixed*255).astype(np.uint8))
    canvas = Image.new("RGB", (768, 470), "white"); canvas.paste(left, (0,86)); canvas.paste(right, (384,86))
    draw = ImageDraw.Draw(canvas); draw.text((18,12),title,font=font(23),fill="black"); draw.text((18,48),subtitle,font=font(17),fill=(55,65,75))
    draw.text((145,443),"Orijinal model girdisi",font=font(14),fill="black"); draw.text((525,443),"SCT-PB Grad-CAM",font=font(14),fill="black")
    canvas.save(output, quality=93)


def main():
    torch.set_num_threads(4)
    predictions = pd.read_csv(HERE / "sct_fusion/oof_predictions.csv")
    predictions = predictions[predictions.model == "sct_pair_bias"].copy()
    manifest_frame = pd.read_csv(PROJECT / "results/dataset_analysis/manifest.csv")
    manifest = manifest_frame.set_index("filename")
    splits = {x["fold"]:x for x in json.loads((PROJECT / "results/splits.json").read_text())["splits"]}
    name_to_index = {name:i for i,name in enumerate(manifest_frame.filename)}
    audit=[]
    for fold, rows in predictions.groupby("fold"):
        fold=int(fold); folder=ROOT/f"fold_{fold}"; folder.mkdir(exist_ok=True)
        model, data, weights=load_model(fold); before=sha(weights)
        for number,(_,row) in enumerate(rows.iterrows(),1):
            entry=manifest.loc[row.filename]; assert name_to_index[row.filename] in splits[fold]["test"]
            with Image.open(entry.cache_path) as source: rgb=source.convert("RGB")
            inputs=inputs_from_rgb(rgb)
            with torch.inference_mode(): reference=model(inputs)[0].cpu().numpy()
            q,maps,pe,pc,detail=differentiated(model,inputs); actual=q[0].detach().cpu().numpy()
            predicted=int(actual.argmax()); stored=np.array([row[f"p_{k}"] for k in range(4)])
            delta=float(np.max(np.abs(actual-stored))); assert predicted==int(row.prediction) and delta<.002
            gradients=torch.autograd.grad(q[0,predicted].log(),maps)
            raw=[raw_cam(a,g) for a,g in zip(maps,gradients)]
            resized=[F.interpolate(x,size=(384,384),mode="bilinear",align_corners=False) for x in raw]
            heat,span=normalized((resized[0]+resized[1])[0,0].detach().cpu().numpy())
            safe=Path(row.filename).stem; status="DOĞRU" if int(row.label)==predicted else "YANLIŞ"
            comparison(rgb,heat,f"Gerçek: {NAMES[int(row.label)]}   |   Tahmin: {NAMES[predicted]}",
                       f"Kat {fold} · {status} · p={actual[predicted]:.3f} · SCT {'aktif' if bool(detail['gate'][0]>0) else 'kimlik'}",
                       folder/f"{safe}_sct_gradcam.jpg")
            audit.append(dict(filename=row.filename,fold=fold,label=int(row.label),prediction=predicted,correct=bool(int(row.label)==predicted),
                              probability=float(actual[predicted]),transport_active=bool(detail["gate"][0]>0),
                              logodds_shift=float(detail["delta"][0]),positive_span=span,oof_max_abs_delta=delta,
                              output=str(folder/f"{safe}_sct_gradcam.jpg")))
            if number%25==0: print("fold",fold,number,"/",len(rows),flush=True)
        assert sha(weights)==before
        del model;gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(audit).to_csv(PAPER/"supplementary/all_test_gradcam_report.csv",index=False,encoding="utf-8-sig")
    result=dict(status="passed",model="SCT-PB without CEG-Local",images=len(audit),fold_counts=pd.DataFrame(audit).groupby("fold").size().to_dict(),
                correct=int(sum(x["correct"] for x in audit)),incorrect=int(sum(not x["correct"] for x in audit)),
                predictions_preserved=True,max_oof_probability_delta=max(x["oof_max_abs_delta"] for x in audit))
    (PAPER/"supplementary/all_test_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
