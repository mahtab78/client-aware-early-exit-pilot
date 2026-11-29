# Test crop examples

![Three held-out test crops and the decisions made by the shared-threshold policy](crop-workflow.png)

These are three hand-picked held-out examples, one from each exit of the central BranchyAlexNet with shared thresholds of 0.90 and 0.65. The model reached the final exit in the low-contrast example and predicted no crack even though its mask shows a crack.

Coordinates give the top-left pixel of each 128 × 128 crop in its 512 × 512 source image. Confidence is the predicted class probability at the exit that returned the answer.

| Source ID | Top left (x, y) | Condition | Ground truth | Prediction | Exit | Confidence |
|---|---:|---|---|---|---|---:|
| `crack_1171` | (0, 256) | Clear | Crack | Crack | First | >99.9% |
| `crack_0366` | (0, 0) | Reduced detail | No crack | No crack | Second | 77.3% |
| `crack_0458` | (128, 0) | Low contrast | Crack | No crack | Final | 51.6% |

Source images and masks are from Deyu Liang, Xiangyu Kong, Jinlong Liu, Xi He, Xingwei Xue and Lei Xu. The figure adds crop boxes, extracts and displays the masks, and shows resized inputs with the corresponding client transforms. [PaveCrack1300 v1](https://data.mendeley.com/datasets/8b27pdcxv7/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
