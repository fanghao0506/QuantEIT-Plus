# QuantEIT-Plus

PyTorch implementations of **TV, R-SIP, QuantEIT and their accelerated variants** for electrical impedance tomography (EIT). The example reconstructs the five simulated contact patterns in Figure 4 of *Accelerating Iterative EIT Reconstruction for Real-Time Tactile Sensing*. Each fit starts from a fixed state and uses the current voltage measurements.

![Ground truth, QuantEIT and QuantEIT+ for one, two and three disks, a triangle and a rectangle](preview.png)

The preview shows a CPU run. The white contours trace the simulated footprints. Run the demo to compare all six methods on the same inputs.

## Quick start

Use Python 3.10 or newer. From the repository directory, run the following commands in a fresh environment.

```bash
python -m pip install -r requirements.txt
python demo.py --methods QuantEIT QuantEIT+
```

The demo runs offline after installation. It prints Dice scores for each example and saves the comparison to `results/comparison.png`. The file `results/fields.npz` contains the signed conductivity changes before display processing, indexed by method name. Use `--output` to keep separate runs.

```bash
# Run all six methods on CPU
python demo.py

# Check the installation with shorter fits
python demo.py --quick --output smoke

# Use a CUDA-enabled PyTorch installation for graph replay
python demo.py --device cuda --output gpu

# Compare graph replay with eager execution for the same reduced fit
python demo.py --device cuda --methods QuantEIT+ --timing 3 --output graph
python demo.py --device cuda --methods QuantEIT+ --no-graph --timing 3 --output eager

# Run unit tests. The graph test runs when CUDA is available.
python -m unittest -v test_eitplus
```

Tested with Python 3.12, PyTorch 2.5.1, NumPy 2.3.1 and Matplotlib 3.9.2. The CUDA tests used a PyTorch build with CUDA 12.1. CPU execution requires no GPU toolkit.

## How the solvers work

| Pair | Full fit | Accelerated fit |
| --- | --- | --- |
| TV / TV+ | Optimize pixels from zero using automatic differentiation | Cache the transpose and use the analytical gradient with the same 500 Adam steps |
| R-SIP / R-SIP+ | Fit a voltage-conditioned shallow network | Freeze the calibrated weights, compute the feature projection once per frame and update the output bias |
| QuantEIT / QuantEIT+ | Fit two analytic circuit feature pairs and a linear readout | Cache the calibrated feature projection across frames and update the output bias |

[eitplus.py](eitplus.py) contains the models, losses, calibration, Adam updates and CUDA Graph capture. The network priors fit 1,000 updates per full reconstruction. Each accelerated prior first fits a separate two-disk calibration voltage for 1,000 updates. It then resets the output bias and both Adam moments for each frame and performs 250 updates. Calibration uses no image labels. The QuantEIT features are analytic and run on conventional hardware.

On CUDA, each accelerated solver captures five updates and replays the block with new bias-correction factors. The eager path handles a partial final block. Construct a new solver when the operator or grid changes.

```python
import numpy as np
import torch
from eitplus import Solver

with np.load("figure4.npz", allow_pickle=False) as data:
    A, y_cal, y, w = (torch.from_numpy(data[k]) for k in ("A", "y_cal", "y", "weights"))

solve = Solver("QuantEIT+", A, y_cal, weights=w)
images = torch.stack([solve(frame) for frame in y])
print(images.shape)  # torch.Size([5, 32, 32])
```

## Five synthetic inputs

[figure4.npz](figure4.npz) contains the five displayed examples at 40 dB. A nonlinear forward solve on a 64 × 64 mesh produced the measurements. The inverse grid has 32 × 32 pixels. The 16-electrode adjacent protocol gives 104 channels after removing reciprocal duplicates.

| Array | Shape | Contents |
| --- | --- | --- |
| `A` | 104 × 1024 | Jacobian normalized by signed row sums |
| `y_cal` | 104 | Independent calibration voltage change |
| `y` | 5 × 104 | Noisy voltage changes scaled by the same row sums as the Jacobian |
| `weights` | 104 | Residual weights for the network priors |
| `truth` | 5 × 32 × 32 | Conductivity increments for scoring and plotting |
| `labels`, `palette` | 5 and 500 × 3 | Column labels and RGB colormap |

[demo.py](demo.py) computes Dice on the signed field at a fixed threshold of 0.04. For display, it scales each image by its positive peak and hides values below 20% of the peak. These five illustrations do not estimate performance across the full benchmark. The public example runs one frame at a time. Floating-point differences between devices and batched fits can change pixels near the threshold and slightly shift Dice scores.

QuantEIT and QuantEIT+ use the shared objective and update budgets of the distinct-mesh comparison. TV and R-SIP provide additional examples on the same inputs with compact demo settings, including a 128-unit hidden layer for R-SIP. The optional timer measures synchronized solver calls with resident inputs after warm-up. It includes per-frame setup and readout, and excludes calibration, capture, file access and plotting. The timings reflect the local machine.

## License

The source code is available under the [MIT License](LICENSE).
