# Pilot results

Seed 42, with 692 test crops from 45 drone images. Of those crops, 334 contained cracks. Training ran on the Apple M4 GPU through MPS. Inference was timed on one Apple M4 CPU thread, with three repeats per crop.

## Latency and crack recall

![Scatter plots of mean CPU latency and crack recall for central and federated training](figures/latency-recall.png)

The connected points use the same BranchyAlexNet checkpoint within each panel. Static AlexNet is a separate reference. Each panel has its own axis scales. Crack recall is the share of crack-positive crops the model found.

## Central training

| Policy | Accuracy | Crack recall | Early exits | Mean MACs | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Static AlexNet | 85.69% | 85.03% | 0.00% | 200.48 M | 3.169 ms | 3.329 ms |
| BranchyAlexNet, final exit | 86.71% | 83.23% | 0.00% | 172.17 M | 1.461 ms | 1.549 ms |
| BranchyAlexNet, shared thresholds | 85.98% | 81.74% | 97.11% | 44.35 M | 0.507 ms | 1.267 ms |
| BranchyAlexNet, client-specific thresholds | 86.13% | 80.54% | 98.55% | 35.67 M | 0.444 ms | 1.237 ms |

On the same BranchyAlexNet checkpoint, the shared rule cut mean latency by **65.3%** and MACs by **74.2%** against the final-exit control. Accuracy fell by 0.72 percentage points and crack recall fell by 1.50 percentage points. The timing comparison with Static AlexNet also includes architecture differences.

## Simulated FedAvg

Validation selected the checkpoint from round 16.

| Policy | Accuracy | Crack recall | Early exits | Mean MACs | Mean latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| BranchyAlexNet, final exit | 86.13% | 76.35% | 0.00% | 172.17 M | 1.420 ms | 1.511 ms |
| BranchyAlexNet, shared thresholds | 85.69% | 75.75% | 96.68% | 59.60 M | 0.586 ms | 1.240 ms |
| BranchyAlexNet, client-specific thresholds | 84.97% | 74.25% | 100.00% | 32.50 M | 0.403 ms | 1.191 ms |

Client-specific thresholds cut mean latency by **31.2%** against the shared rule. Accuracy fell by 0.72 percentage points and crack recall fell by 1.50 percentage points.

The shared threshold pair was (0.925, 0.575). Paired cells show shared / client-specific results.

| Client | Crops | Client threshold pair | Accuracy | Crack recall | Mean latency |
|---|---:|---|---:|---:|---:|
| Clear | 231 | (0.775, 0.500) | 88.74% / 88.31% | 85.00% / 83.33% | 0.614 / 0.347 ms |
| Reduced detail | 232 | (0.825, 0.500) | 87.93% / 85.78% | 81.19% / 77.23% | 0.625 / 0.363 ms |
| Low contrast | 229 | (0.925, 0.500) | 80.35% / 80.79% | 61.06% / 61.95% | 0.518 / 0.501 ms |

## Exit distribution

![Stacked bars showing how many held-out crops leave at each exit under each policy](figures/exit-distribution.png)

With shared thresholds, the central model sent 520 crops to the first exit, 152 to the second and 20 to the final head. The federated model sent 449, 220 and 23 crops to those exits, respectively. The full-depth control always uses the final head.

## Scope

Crack recall on low-contrast crops was 61.06% with the shared rule and 61.95% with the client-specific rule. The pilot uses one seed, simulated client conditions and drone images of pavement. The split groups crops by published image ID. Flight-level generalization is still open. The reported exit policies use confidence thresholds selected on validation.

The raw reports include split sizes, selected checkpoints, thresholds and exit counts. [Central training](central.json) · [FedAvg](federated.json)

## Regenerate the charts

The plot script reads the checked-in JSON reports. To draw the same charts from your own benchmark output, pass `--results runs`.

```sh
python -m pip install 'matplotlib>=3.7'
python scripts/plot_results.py
```
