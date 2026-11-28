# Client-aware early exits for drone imagery

The experiment uses AlexNet and BranchyAlexNet to classify crops from drone photos of pavement. The pilot compares static and early-exit inference, then tests shared and client-specific thresholds on three simulated FedAvg clients. [Results by model and client](results/README.md)

## Reproduce the experiment

Use Python 3.9 or later. The pilot used PyTorch 2.1 on an Apple M4. Set `DEVICE=cpu` for CPU training or `DEVICE=cuda` for a CUDA-enabled PyTorch installation. The timing commands run on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

DEVICE=mps
python -m early_exit.train --mode static --device "$DEVICE"
python -m early_exit.train --mode central --device "$DEVICE"
python -m early_exit.train --mode federated --device "$DEVICE"

python -m early_exit.benchmark --mode central --output runs/central.json
python -m early_exit.benchmark --mode federated --output runs/federated.json
python -m unittest discover -s tests -v
```

On the first run, the loader downloads two archives (133 MB total), checks their SHA-256 hashes and caches the crops in `data/`. Checkpoints go in `runs/alexnet-local/`. For a smoke test, pass `--epochs 1` to the two central commands and `--rounds 1` to the federated command. Give all three a separate checkpoint directory with `--output` and pass that directory to the benchmark with `--runs`.

## Data and training

The pilot draws 300 published images from PaveCrack1300. Each client's images are split 70/15/15 by source image before cropping, so crops from one image stay together. The dataset provides image IDs for this grouping. Each 128 × 128 crop is resized to 32 × 32. A crop is positive at 1% or more crack coverage and negative at zero. Crops between those cutoffs are excluded. The clients simulate original detail, reduced detail and reduced contrast.

Central training pools the clients' data. In the federated run, all three clients train one local epoch per round, then the server averages their floating-point weights and BatchNorm statistics by training-crop count. The BatchNorm step counter takes the largest local count. Checkpoints are selected by pooled validation balanced accuracy.

## Routing and timing

The threshold search minimizes average multiply-accumulate operations (MACs) while allowing each client's validation accuracy to fall by up to 1 percentage point and crack recall to fall by up to 2 points relative to the final exit. The shared and client-specific rules use the same limits. The full-depth control uses the same multi-exit checkpoint and computes the final head only.

After warm-up, the benchmark interleaves policies on the same test crops and records the time spent in inference and routing for one crop at a time on a single CPU thread. Image loading and preprocessing happen before timing. The MAC count covers the convolutional and linear layers that run.

## References

Liang et al. released the pavement images and masks under CC BY 4.0. [PaveCrack1300 v1](https://data.mendeley.com/datasets/8b27pdcxv7/1)

[AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) · [BranchyNet](https://arxiv.org/abs/1709.01686) · [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html)
