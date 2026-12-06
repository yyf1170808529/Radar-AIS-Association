# Radar–AIS Association

Official inference release (code, pretrained weights, and anonymized shipborne dataset) for *Multilevel Evidence-Guided Assignment Learning for Robust and Efficient Radar-AIS Target Association*.

## Overview

The framework combines multilevel evidence for real-time shipborne Radar–AIS target association:

- **Spatio-temporal graph representation**: modality-specific temporal graph attention and spatial attention encode six-frame vessel motion and inter-vessel traffic context.
- **Point-level geometry and score calibration**: cross-modal distance and relative direction are fused with graph features through an uncertainty-calibrated matching head and a normalized-distance prior.
- **Differentiable partial-assignment learning**: dustbin-augmented Sinkhorn normalization backpropagates global one-to-one competition and unmatched-target supervision during training, paired with contrastive and quality-gated motion-consistency regularization.
- **Discrete inference**: `infer.py` supports standard Hungarian matching (`standard`, default) and dustbin-aware partial matching (`dustbin`).

## Run

Tested with Python 3.9.23 and PyTorch 2.8.0. Install dependencies and run evaluation on the three held-out test segments:

```sh
python -m pip install -r requirements.txt
python infer.py --device cpu
```

With CUDA, run either decoder:

```sh
python infer.py --device cuda
python infer.py --device cuda --decoder dustbin
```

To export predicted links for one segment:

```sh
python infer.py --segments 09 --output segment_09_links.csv
```

Each output row stores a segment ID, window-end timestamp, AIS ID, and assigned radar track ID. Ground-truth labels are used only during evaluation. Segment accuracy is the mean fraction of ground-truth matches recovered per window, and Mean Acc. weights the evaluated segments equally. The script also reports pooled TP/FP/FN, Precision, Recall, F1, and unmatched AIS/radar rejection rates.

## Data Format

The `data/` directory contains ten paired shipborne segments (`AIS_01.csv`–`AIS_10.csv` and `Radar_01.csv`–`Radar_10.csv`). Segments `08`–`10` are evaluated by default in `infer.py`.

Each CSV stores synchronized observations with the following columns:

| Column | Files | Description |
|---|---|---|
| `DateTime` | AIS, Radar | Unix timestamp (seconds) |
| `ID` | AIS, Radar | Anonymized AIS vessel ID (`V####`) or radar track ID (`R####`) |
| `X`, `Y` | AIS, Radar | Target latitude and longitude in degrees |
| `speed` | AIS, Radar | Target speed |
| `course` | AIS, Radar | Target course |
| `GTID` | Radar only | Ground-truth anonymized AIS ID (`V####`) |

Ownship metadata and raw identifiers are removed. Inference builds overlapping six-frame windows within each segment.

## Annotation Tool

A companion visualization and annotation tool for inspecting synchronized AIS/radar tracks and verifying cross-sensor correspondences is currently being packaged and refined for release.

![Radar–AIS annotation tool preview](annotation-tool-preview.png)

## License

The entire release is available under the [MIT License](LICENSE), including the inference code, pretrained weights, dataset, documentation, and annotation-tool preview.
