# Client-aware early exits for drone imagery

![Diagram showing federated training, validation cutoff selection, and onboard early exits](docs/diagrams/drone-early-exit.jpg)

The experiment uses AlexNet and BranchyAlexNet to classify crops from drone photos of pavement. It compares full-depth inference with confidence-based early exits, then tests shared and client-specific thresholds on three simulated FedAvg clients. [Results and figures](results/README.md) · [Run locally](#run-locally)

## What the model sees

![Three test examples showing the source image, crop, crack mask and routed model input](examples/crop-workflow.png)

Each row shows a real test crop. The box marks where it came from in the 512 × 512 source image. The mask determines the label, and the last column shows the 32 × 32 input and the model's actual prediction. In the third row, the crop reached the final exit and the model still missed the crack. [Image IDs, crop coordinates and attribution](examples/README.md)

## Dataset and split

The experiment uses 300 of the 1,300 published PaveCrack1300 images, selected with split seed 42. The loader pairs each RGB image with its pixel mask, then assigns source images to three groups of 100. Within each group, 70 images go to train, 15 to validation and 15 to test **before** any cropping. All crops from a source image stay together.

| Split | Source images | Crops | Crack | No crack |
|---|---:|---:|---:|---:|
| Train | 210 | 3,258 | 1,634 | 1,624 |
| Validation | 45 | 692 | 343 | 349 |
| Test | 45 | 692 | 334 | 358 |

The loader cuts non-overlapping 128 × 128 patches and reads crack coverage from the matching mask. Zero coverage gives a no-crack label. Coverage of 1% or more gives a crack label. Patches between those cutoffs are dropped. The RGB patches are then resized to 32 × 32. [Data preparation code](early_exit/data.py)

### Simulated clients

Each group has its own source images and uses the same crack classification task. The clear group keeps the 32 × 32 input as prepared. The reduced-detail group shrinks it to 16 × 16 and scales it back up. The low-contrast group pulls pixel values toward mid-gray.

| Client | Train crops | Validation crops | Test crops |
|---|---:|---:|---:|
| Clear | 1,084 | 225 | 231 |
| Reduced detail | 1,088 | 233 | 232 |
| Low contrast | 1,086 | 234 | 229 |

## Training and evaluation

Central training pools the training crops. In FedAvg, each client trains on its own crops for one local epoch per round. The server averages the updates by the number of training crops. The runs use AdamW with a learning rate of 0.001, a batch size of 64 and seed 42. Validation balanced accuracy determines which checkpoint to keep.

| Run | Training completed | Checkpoint used on test |
|---|---:|---:|
| Central AlexNet | 12 epochs | Epoch 7 |
| Central BranchyAlexNet | 14 epochs | Epoch 9 |
| Federated BranchyAlexNet | 21 rounds | Round 16 |

**Full depth** sends every crop to the final classifier. It is the main control for measuring early exits on the same BranchyAlexNet checkpoint. **Shared thresholds** apply the same confidence cutoffs to every client. **Client-specific thresholds** use cutoffs selected separately for each client. At either intermediate exit, a crop continues if the predicted class probability is below the cutoff. Thresholds are chosen on validation and may cost up to 1 percentage point of accuracy and 2 points of crack recall per client relative to full depth. The 692 test crops measure the resulting policies. [Policy comparison and full tables](results/README.md)

## Run locally

Use Python 3.9 or later. The recorded training runs used PyTorch 2.1 on an Apple M4 with `DEVICE=mps`. Choose `DEVICE=cpu` for CPU training or `DEVICE=cuda` for a CUDA-enabled installation. The benchmark times inference on CPU.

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

The first run downloads and checks two archives (133 MB total), then caches the crops in `data/`. Checkpoints go in `runs/alexnet-local/`. For a quick check, pass `--epochs 1` to the two central runs and `--rounds 1` to the federated run. Use a separate `--output` directory for those checkpoints and pass it to the benchmark as `--runs`.

## References

[PaveCrack1300 v1](https://data.mendeley.com/datasets/8b27pdcxv7/1) · [AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) · [BranchyNet](https://arxiv.org/abs/1709.01686) · [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html)
