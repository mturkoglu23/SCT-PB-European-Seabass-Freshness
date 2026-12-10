# SCT-PB for European seabass freshness assessment

This code repository accompanies the manuscript *Selective class-pair probability reallocation under backbone disagreement for European seabass freshness assessment*.

SCT-PB is a compact decision-level module applied to the posterior probabilities of EfficientNetV2-S and ConvNeXt-Tiny. It activates only when the two backbones disagree, identifies the leading class pair, and performs a bounded, mass-preserving probability reallocation through a support-shrunk pair-specific bias. The proposed module adds six effective parameters and does not modify the frozen backbone feature extractors.

## Contents

- `src/sct_model.py`: SCT family and SCT-PB implementation.
- `src/dataset.py`: image loading, letterboxing, augmentation, and grouped split utilities.
- `src/models.py`: pretrained backbone construction.
- `src/train.py`: fold-based backbone training utilities.
- `src/evaluate.py`: classification, calibration, timing, and plotting utilities.
- `src/utils.py`: reproducibility, checkpoint, and serialization helpers.
- `scripts/run_sct_pb_ablation_original.py`: audited component-control experiment used for the manuscript.
- `scripts/explain_sct_gradcam.py` and `scripts/export_all_sct_gradcam.py`: fold-based Grad-CAM generation.
- `scripts/benchmark_inference.py`: computational-cost and latency evaluation.
- `configs/training.yaml`: training configuration retained from the research package.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Add the repository `src` directory to `PYTHONPATH` before running the scripts:

```bash
set PYTHONPATH=%CD%\src
```

## Dataset availability

The image dataset is intentionally **not included in this GitHub repository**. A Google Drive data-access link and its access conditions will be added by the authors after the dataset package has been finalized:

**Dataset link:** `[GOOGLE DRIVE LINK TO BE ADDED BY THE AUTHORS]`

The repository therefore contains method code only and does not contain raw images, image-derived manifests, split records, cached probabilities, model checkpoints, or participant/specimen metadata.

## Reproducibility notes

The scripts retain the audited implementation used in the study. Before execution on another system, configure the dataset, split, probability-cache, checkpoint, and output paths for the local environment. The manuscript documents the five-fold evaluation strategy, preprocessing, backbone optimization, SCT-PB parameterization, and statistical analyses.

## Citation

Please cite the accompanying manuscript. The bibliographic record in `CITATION.cff` should be completed with journal, year, volume, pages, and DOI after publication.

## License

No reuse license is granted at this preparation stage. The authors should select an appropriate open-source license before the final public archival release.

