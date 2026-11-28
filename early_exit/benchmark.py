"""Calibrate early exits on validation crops and benchmark actual test-time routing."""

import argparse
import itertools
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

from .data import split_clients
from .model import FULL_DEPTH, INPUT_SIZE, AlexNet, BranchyAlexNet


GRID = tuple(np.round(np.arange(0.50, 1.001, 0.025), 3)) + (1.01,)


@torch.inference_mode()
def stage_macs(model):
    counts = {}
    hooks = []

    def count(name, module, inputs, output):
        del inputs
        if isinstance(module, nn.Conv2d):
            macs = output.numel() * (module.in_channels // module.groups) * np.prod(module.kernel_size)
        else:
            macs = output.numel() * module.in_features
        counts[name] += int(macs)

    for name, stage in model.named_children():
        counts[name] = 0
        for module in stage.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                hooks.append(module.register_forward_hook(
                    lambda layer, inputs, output, name=name: count(name, layer, inputs, output)))
    example = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    try:
        model.all_exits(example) if model.branchy else model(example)
    finally:
        for hook in hooks:
            hook.remove()
    return counts


def route_macs(stages, thresholds):
    head_overhead = thresholds != FULL_DEPTH
    shallow = stages["first"] + (stages.get("first_head", 0) if head_overhead else 0)
    middle = shallow + stages.get("middle", 0)
    if head_overhead:
        middle += stages.get("middle_head", 0)
    return np.asarray([shallow, middle, middle + stages.get("last", 0) + stages["final_head"]])


def scores(prediction, labels):
    correct = prediction == labels
    crack_recall = correct[labels == 1].mean()
    non_crack_recall = correct[labels == 0].mean()
    return {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float((crack_recall + non_crack_recall) / 2),
        "crack_recall": float(crack_recall),
    }


@torch.inference_mode()
def calibration_data(model, data):
    images, labels = data
    batches = [model.all_exits(x) for x in images.split(128)]
    probabilities = [torch.cat(logits).softmax(dim=1).max(dim=1) for logits in zip(*batches)]
    confidence = np.stack([probs.values.numpy() for probs in probabilities[:2]], axis=1)
    predictions = np.stack([probs.indices.numpy() for probs in probabilities], axis=1)
    return confidence, predictions, labels.numpy()


def calibrate(groups, stages, accuracy_drop, recall_drop):
    baselines = [scores(predictions[:, 2], labels) for _, predictions, labels in groups]
    size = sum(len(labels) for _, _, labels in groups)
    best = (float("inf"), float("inf"), float("inf"))
    chosen = FULL_DEPTH
    for t1, t2 in itertools.product(GRID, repeat=2):
        costs = route_macs(stages, (t1, t2))
        total_cost, total_accuracy, total_recall = 0, 0.0, 0.0
        for (confidence, predictions, labels), full in zip(groups, baselines):
            exits = np.where(confidence[:, 0] >= t1, 0, np.where(confidence[:, 1] >= t2, 1, 2))
            result = scores(predictions[np.arange(len(labels)), exits], labels)
            if (result["accuracy"] + accuracy_drop + 1e-12 < full["accuracy"]
                    or result["crack_recall"] + recall_drop + 1e-12 < full["crack_recall"]):
                break
            total_cost += costs[exits].sum()
            total_accuracy += result["accuracy"] * len(labels)
            total_recall += result["crack_recall"]
        else:
            rank = (total_cost / size, -total_accuracy / size, -total_recall)
            if rank < best:
                best, chosen = rank, (t1, t2)
    return tuple(float(t) for t in chosen)


def infer(model, x, thresholds):
    if thresholds == FULL_DEPTH:
        return model(x), 2
    return model.route(x, thresholds)


@torch.inference_mode()
def measure(policies, clients, warmup, repeats):
    measurements = {name: {} for name in policies}
    rng = np.random.default_rng(2026)
    for client, data in clients.items():
        images, labels = data["test"]
        x = [item.unsqueeze(0).contiguous() for item in images]
        for model, rules, _ in policies.values():
            for step in range(warmup):
                infer(model, x[step % len(x)], rules[client])
        for name in policies:
            measurements[name][client] = {
                "labels": labels.numpy(),
                "predictions": np.empty(len(x), dtype=np.int64),
                "exits": np.empty(len(x), dtype=np.int64),
                "samples_ms": np.empty((repeats, len(x))),
            }
        for run in range(repeats):
            for i in rng.permutation(len(x)):
                for name in rng.permutation(list(policies)):
                    model, rules, _ = policies[name]
                    rule = rules[client]
                    start = perf_counter_ns()
                    logits, exit_index = infer(model, x[i], rule)
                    elapsed = (perf_counter_ns() - start) / 1e6
                    entry = measurements[name][client]
                    entry["samples_ms"][run, i] = elapsed
                    if run == 0:
                        entry["predictions"][i] = int(logits.argmax(1).item())
                        entry["exits"][i] = exit_index
    return measurements


def summarize(entries, rules, stages):
    labels = np.concatenate([entry["labels"] for entry in entries.values()])
    predictions = np.concatenate([entry["predictions"] for entry in entries.values()])
    exits = np.concatenate([entry["exits"] for entry in entries.values()])
    times = np.concatenate([entry["samples_ms"] for entry in entries.values()], axis=1)
    costs = np.concatenate([route_macs(stages, rules[client])[entry["exits"]]
                            for client, entry in entries.items()])
    return {
        "crops": len(labels),
        **scores(predictions, labels),
        "exit_counts": np.bincount(exits, minlength=3).tolist(),
        "mean_macs": float(costs.mean()),
        "mean_latency_ms": float(times.mean()),
        "median_latency_ms": float(np.median(times)),
        "p95_latency_ms": float(np.percentile(times, 95)),
    }


def load_checkpoint(path, expected_mode):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = {key: checkpoint[key] for key in ("config", "step", "validation_balanced_accuracy")}
    config = metadata["config"]
    model_class = AlexNet if expected_mode == "static" else BranchyAlexNet
    if config.get("architecture") != model_class.__name__ or config["mode"] != expected_mode:
        raise ValueError(f"{path} does not contain a {expected_mode} {model_class.__name__} checkpoint.")
    model = model_class().eval()
    model.load_state_dict(checkpoint["state"])
    return model, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("central", "federated"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pavecrack"))
    parser.add_argument("--runs", type=Path, default=Path("runs/alexnet-local"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accuracy-drop", type=float, default=0.01)
    parser.add_argument("--recall-drop", type=float, default=0.02)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.repeats, args.threads) < 1 or min(args.warmup, args.accuracy_drop, args.recall_drop) < 0:
        parser.error("Use positive repeats and threads, and nonnegative warm-up and drop limits.")
    torch.set_num_threads(args.threads)
    model, checkpoint = load_checkpoint(args.runs / (args.mode + ".pt"), args.mode)
    data_settings = ("split_seed", "parents")
    data_config = tuple(checkpoint["config"][key] for key in data_settings)
    clients = split_clients(args.data, *data_config)
    stages = stage_macs(model)
    local_data = {name: calibration_data(model, splits["val"]) for name, splits in clients.items()}
    global_rule = calibrate(list(local_data.values()), stages, args.accuracy_drop, args.recall_drop)
    client_rules = {name: calibrate([data], stages, args.accuracy_drop, args.recall_drop)
                    for name, data in local_data.items()}
    full_rules = dict.fromkeys(clients, FULL_DEPTH)
    policies = {"full_depth": (model, full_rules, stages),
                "global_thresholds": (model, dict.fromkeys(clients, global_rule), stages),
                "client_thresholds": (model, client_rules, stages)}
    metadata = {args.mode: checkpoint}
    if args.mode == "central":
        static, static_checkpoint = load_checkpoint(args.runs / "static.pt", "static")
        if tuple(static_checkpoint["config"][key] for key in data_settings) != data_config:
            raise ValueError("Static and dynamic checkpoints must use the same data split.")
        policies = {"static_ann": (static, full_rules, stage_macs(static)), **policies}
        metadata["static"] = static_checkpoint
    print(f"Benchmarking {sum(len(client['test'][1]) for client in clients.values())} held-out crops "
          f"with {len(policies)} policies and {args.repeats} timed repeats.", flush=True)
    measurements = measure(policies, clients, args.warmup, args.repeats)
    results = {}
    for name, (_, rules, macs) in policies.items():
        entries = measurements[name]
        results[name] = {
            "overall": summarize(entries, rules, macs),
            "per_client": {client: summarize({client: entry}, rules, macs)
                           for client, entry in entries.items()},
            "thresholds": rules,
        }
    output = {
        "benchmark": {"host": platform.platform(), "torch": str(torch.__version__),
                      "device": "cpu", "batch_size": 1, "threads": args.threads,
                      "warmup_per_policy_per_client": args.warmup, "repeats": args.repeats,
                      "accuracy_drop_limit": args.accuracy_drop, "crack_recall_drop_limit": args.recall_drop},
        "training": metadata,
        "macs_by_stage": {name: macs for name, (_, _, macs) in policies.items()},
        "splits": {client: {name: {"crops": len(y), "positives": int(y.sum())}
                            for name, (_, y) in data.items()} for client, data in clients.items()},
        "validation_shallow": {client: scores(data[1][:, 0], data[2]) for client, data in local_data.items()},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for name, result in results.items():
        row = result["overall"]
        print(f"{name:>18}: {row['accuracy']:.2%} accuracy, {row['crack_recall']:.2%} crack recall, "
              f"{row['mean_macs'] / 1e6:.2f} M MACs, {row['mean_latency_ms']:.3f} ms/crop")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
