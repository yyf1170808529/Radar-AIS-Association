import argparse
import csv
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from model import TrajectoryMatchingNet


ROOT = Path(__file__).resolve().parent
WINDOW = 6


def position_grid(table, times):
    ids = pd.Index(sorted(table.ID.unique()))
    shared = table[table.DateTime.isin(times)].sort_values(["DateTime", "ID"])
    grid = np.full((len(ids), len(times), 2), np.nan, dtype=np.float32)
    grid[ids.get_indexer(shared.ID), times.get_indexer(shared.DateTime)] = shared[["X", "Y"]]
    return ids, grid


def window_tracks(ids, grid, start):
    xy = grid[:, start:start + WINDOW]
    keep = np.isfinite(xy).all(axis=2).sum(axis=1) >= 3
    xy = xy[keep].copy()
    steps = np.arange(WINDOW)
    for track in xy:
        for values in track.T:
            valid = np.isfinite(values)
            if not valid.all():
                values[:] = np.interp(steps, steps[valid], values[valid])
    return ids[keep], torch.from_numpy(xy)


def log_assignment(model, ais, radar):
    output = model(ais, radar, return_uncertainty=True)
    distance = torch.norm(ais[:, None, -1] - radar[None, :, -1], dim=-1)
    scores = output["logits"] - 0.01 * (distance / distance.mean().clamp_min(1e-6))
    m, n = scores.shape
    augmented = torch.nn.functional.pad(scores, (0, 1, 0, 1))
    rows = scores.new_ones(m + 1)
    cols = scores.new_ones(n + 1)
    rows[-1], cols[-1] = n, m
    log_rows, log_cols = rows.log(), cols.log()
    v = torch.zeros_like(cols)
    for _ in range(20):
        u = log_rows - torch.logsumexp(augmented + v[None, :], dim=1)
        v = log_cols - torch.logsumexp(augmented + u[:, None], dim=0)
    return augmented + u[:, None] + v[None, :]


def decode_standard(assignment):
    real = torch.nan_to_num(assignment[:-1, :-1], nan=0.0, posinf=1e6, neginf=-1e6)
    row, col = linear_sum_assignment(-real.cpu().numpy())
    confidence = real.exp().cpu().numpy()
    return [(i, j) for i, j in zip(row, col) if confidence[i, j] > 0]


def decode_dustbin(assignment):
    scores = assignment.cpu().numpy()
    m, n = scores.shape[0] - 1, scores.shape[1] - 1
    ais = np.arange(m)
    radar = np.arange(n)
    square = np.full((m + n, m + n), -1e12, dtype=scores.dtype)
    square[:m, :n] = scores[:m, :n]
    square[ais, n + ais] = scores[:m, n]
    square[m + radar, radar] = scores[m, :n]
    square[m:, n:] = 0
    rows, cols = linear_sum_assignment(-square)
    return [(i, j) for i, j in zip(rows, cols) if i < m and j < n]


def print_metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))

    def rate(numerator, denominator):
        return f"{100 * numerator / denominator:.2f}%" if denominator else "n/a"

    print(f"  TP {tp} | FP {fp} | FN {fn}")
    print(f"  Precision {rate(tp, tp + fp)} | Recall {rate(tp, tp + fn)} | F1 {rate(2 * tp, 2 * tp + fp + fn)}")
    for source in ("AIS", "radar"):
        rejected = counts[f"{source}_rejected"]
        unmatched = counts[f"{source}_unmatched"]
        print(f"  {source} unmatched rejection {rate(rejected, unmatched)} ({rejected}/{unmatched})")


@torch.inference_mode()
def run_segment(model, device, segment, decoder, writer):
    ais = pd.read_csv(ROOT / "data" / f"AIS_{segment:02}.csv")
    radar = pd.read_csv(ROOT / "data" / f"Radar_{segment:02}.csv")
    times = pd.Index(sorted(set(ais.DateTime) & set(radar.DateTime)))
    ais_ids, ais_grid = position_grid(ais, times)
    radar_ids, radar_grid = position_grid(radar, times)
    labels = radar[radar.DateTime.isin(times)].sort_values(["DateTime", "ID"]).groupby("ID").GTID.first()
    accuracies = []
    counts = Counter()
    for start in range(len(times) - WINDOW + 1):
        ids_a, xy_a = window_tracks(ais_ids, ais_grid, start)
        ids_r, xy_r = window_tracks(radar_ids, radar_grid, start)
        if not len(ids_a) or not len(ids_r):
            continue
        indices = decoder(log_assignment(model, xy_a.to(device), xy_r.to(device)))
        pairs = [(ids_a[i], ids_r[j]) for i, j in indices]
        truth = {}
        available_ais = set(ids_a)
        for rid in ids_r:
            aid = labels.get(rid)
            if aid in available_ais:
                truth.setdefault(aid, rid)
        correct = sum(truth.get(aid) == rid for aid, rid in pairs)
        counts.update(tp=correct, fp=len(pairs) - correct, fn=len(truth) - correct)
        for source, candidates, matched, column in (
            ("AIS", ids_a, truth.keys(), 0),
            ("radar", ids_r, truth.values(), 1),
        ):
            unmatched = set(candidates).difference(matched)
            associated = {pair[column] for pair in pairs}
            counts[f"{source}_unmatched"] += len(unmatched)
            counts[f"{source}_rejected"] += len(unmatched - associated)
        if writer is not None:
            for aid, rid in pairs:
                writer.writerow([f"{segment:02}", times[start + WINDOW - 1], aid, rid])
        accuracies.append(correct / max(len(truth), 1))
    if not accuracies:
        raise ValueError(f"No evaluable windows in segment {segment:02}")
    accuracy = 100 * np.mean(accuracies)
    print(f"Segment {segment:02} | {len(accuracies)} windows | accuracy {accuracy:.2f}%")
    print_metrics(counts)
    return accuracy, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--decoder", choices=["standard", "dustbin"], default="standard")
    parser.add_argument("--segments", type=int, nargs="+", default=[8, 9, 10], choices=range(1, 11))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    model = TrajectoryMatchingNet(2, hidden_dim=128, pair_features="distance,theta", temporal_scales="6")
    model.load_state_dict(torch.load(ROOT / "weights/association.pth", map_location="cpu", weights_only=True))
    model.to(args.device).eval()
    decoder = decode_dustbin if args.decoder == "dustbin" else decode_standard
    print(f"Decoder: {args.decoder}")
    with (args.output.open("x", newline="", encoding="utf-8") if args.output else nullcontext()) as stream:
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(["segment", "window_end", "ais_id", "radar_id"])
        results = [run_segment(model, args.device, segment, decoder, writer) for segment in args.segments]
    print(f"Mean segment accuracy: {np.mean([accuracy for accuracy, _ in results]):.2f}%")
    pooled = Counter()
    for _, counts in results:
        pooled.update(counts)
    print("Pooled metrics")
    print_metrics(pooled)


if __name__ == "__main__":
    main()
