"""Train the static or multi-exit ANN centrally, or train the multi-exit ANN with FedAvg."""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from .data import pooled, split_clients
from .model import AlexNet, BranchyAlexNet


EXIT_LOSS_WEIGHTS = (0.15, 0.15, 0.70)


def train_epoch(model, data, device, batch_size, optimizer):
    model.train()
    images, labels = data
    batches = list(torch.randperm(len(labels)).split(batch_size))
    if len(batches[-1]) == 1:
        batches[-2:] = [torch.cat(batches[-2:])]  # BatchNorm1d needs at least two samples.
    for indices in batches:
        x, y = images[indices].to(device), labels[indices].to(device)
        optimizer.zero_grad()
        if model.branchy:
            loss = sum(weight * F.cross_entropy(logits, y)
                       for weight, logits in zip(EXIT_LOSS_WEIGHTS, model.all_exits(x)))
        else:
            loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()


def fedavg(updates, previous_state):
    total = sum(size for _, size in updates)
    averaged = {}
    for key, previous in previous_state.items():
        if previous.is_floating_point():
            average = torch.zeros_like(updates[0][0][key])
            for state, size in updates:
                average.add_(state[key], alpha=size / total)
            averaged[key] = average
        else:
            # Keep the BatchNorm step counter integral.
            averaged[key] = torch.stack([state[key] for state, _ in updates]).amax(dim=0)
    return averaged


@torch.inference_mode()
def balanced_accuracy(model, data, device, batch_size):
    model.eval()
    images, labels = data
    predictions = torch.cat([model(x.to(device)).argmax(1).cpu()
                             for x in images.split(batch_size)])
    return sum((predictions[labels == target] == target).float().mean().item()
               for target in (0, 1)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("static", "central", "federated"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/pavecrack"))
    parser.add_argument("--output", type=Path, default=Path("runs/alexnet-local"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--parents", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if min(args.epochs, args.rounds, args.local_epochs, args.patience, args.threads) < 1 or args.batch_size < 2:
        parser.error("Use positive epochs, rounds, patience and threads, and a batch size of at least two.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    clients = split_clients(args.data, args.split_seed, args.parents)
    model = (AlexNet() if args.mode == "static" else BranchyAlexNet()).to(args.device)
    validation = pooled(clients, "val")
    best_score, best_step = -1.0, 0
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / (args.mode + ".pt")
    hyperparameters = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    hyperparameters["architecture"] = type(model).__name__
    if model.branchy:
        hyperparameters["exit_loss_weights"] = list(EXIT_LOSS_WEIGHTS)
    optimizer_options = {"lr": args.lr, "weight_decay": 0.0001}

    def validate(step, started):
        nonlocal best_score, best_step
        score = balanced_accuracy(model, validation, args.device, args.batch_size)
        print(f"{args.mode} {step:>2}: validation balanced accuracy {score:.2%} "
              f"({perf_counter() - started:.1f}s)", flush=True)
        if score > best_score:
            best_score, best_step = score, step
            checkpoint = {"state": {key: value.cpu() for key, value in model.state_dict().items()},
                          "config": hyperparameters, "step": step, "validation_balanced_accuracy": score}
            temporary = output.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(output)
        return step - best_step >= args.patience

    if args.mode == "federated":
        local = BranchyAlexNet().to(args.device)
        for round_id in range(1, args.rounds + 1):
            started = perf_counter()
            updates = []
            for client in clients.values():
                local.load_state_dict(model.state_dict())
                optimizer = torch.optim.AdamW(local.parameters(), **optimizer_options)
                data = client["train"]
                for _ in range(args.local_epochs):
                    train_epoch(local, data, args.device, args.batch_size, optimizer)
                updates.append(({key: value.detach().to("cpu", copy=True)
                                 for key, value in local.state_dict().items()}, len(data[1])))
            model.load_state_dict(fedavg(updates, model.state_dict()))
            if validate(round_id, started):
                break
    else:
        data = pooled(clients, "train")
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
        for epoch in range(1, args.epochs + 1):
            started = perf_counter()
            train_epoch(model, data, args.device, args.batch_size, optimizer)
            if validate(epoch, started):
                break
    print(f"Saved best checkpoint (step {best_step}) to {output}", flush=True)


if __name__ == "__main__":
    main()
