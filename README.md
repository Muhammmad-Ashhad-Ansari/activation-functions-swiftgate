# ANN Assignment #1: Activation Functions in Feedforward Networks

Muhammad Ashhad | BS(CS) | Iqra University | Artificial Neural Networks

This package compares six activation functions (ReLU, Leaky ReLU, ELU, Swish, Tanh and one custom function, **SwiftGate**) in the same feedforward network on MNIST, Fashion-MNIST and Wine Quality, with 3 random seeds each.

## Results at a glance

Mean ± standard deviation over 3 seeds (42, 123, 999), same network, hyperparameters and data splits for every activation.

| Activation | MNIST accuracy (%) | Fashion-MNIST accuracy (%) | Wine Quality MSE (lower is better) |
| --- | --- | --- | --- |
| ReLU | 97.41 ± 0.14 | 88.37 ± 0.22 | 0.3260 ± 0.0135 |
| Leaky ReLU | 97.71 ± 0.10 | 87.69 ± 0.09 | 0.3351 ± 0.0264 |
| ELU | 97.34 ± 0.24 | 87.94 ± 0.20 | 0.3535 ± 0.0146 |
| Swish | 97.49 ± 0.14 | 88.19 ± 0.46 | 0.3214 ± 0.0135 |
| Tanh | 97.08 ± 0.17 | 86.62 ± 0.28 | 0.3596 ± 0.0130 |
| **SwiftGate** | 97.73 ± 0.36 | 88.13 ± 0.17 | 0.3139 ± 0.0136 |

- **No single winner.** SwiftGate has the best mean on MNIST and Wine Quality and is third on Fashion-MNIST, but its margin to the best baseline is smaller than the seed-to-seed spread. It is competitive with ReLU, Leaky ReLU and Swish, not clearly better.
- **Clear differences.** Tanh is the weakest on all three datasets and trains the slowest. SwiftGate is clearly ahead of Tanh everywhere and ahead of ELU on Wine Quality.
- **Cost.** SwiftGate is the slowest activation when timed on its own on CPU (about 4.5 times Tanh and 8 times ReLU for forward plus backward in eager PyTorch), because it is built from about six elementwise operations. It uses no exponential, but that did not translate into speed in this implementation.

![Convergence on MNIST](results/plots/Q4_3_convergence_mnist.png)

![Radar chart](results/plots/Q4_4_radar_chart.png)

## Files

| File | Purpose |
| --- | --- |
| `data_loader.py` | Downloads and prepares the three datasets, fixed train/validation/test split, normalisation, shape checks |
| `activations.py` | Registry of activation functions. The activation is a configurable name, so adding one is a single dictionary entry |
| `swiftgate.py` | Custom activation (Question 3): `nn.Module`, hand-derived backward pass, analytic derivative, self-tests |
| `run_experiments.py` | Trains every activation on every dataset for every seed, saves one JSON per run, then builds the tables and loss curves |
| `results_utils.py` | Aggregation to `Results.csv` (Mean +/- Std) and the loss-curve plots |
| `make_plots.py` | The four plots required in Question 4 |
| `benchmark_activations.py` | Times each activation on its own (forward and forward+backward) |
| `Report.pdf` | Report with all answers, tables and plots |
| `results/Results.csv` | Summary table, Mean +/- Std over the 3 seeds |
| `results/Results_per_seed.csv` | Raw numbers, one row per run (54 rows) |
| `results/activation_benchmark.csv` | Output of the activation benchmark |
| `results/runs/*.json` | Full history of every run (loss curves, epoch times) |
| `results/plots/` | All generated plots: 8 of them are embedded in `Report.pdf`, plus `convergence_wine_quality.png`, which is generated but not embedded |

## Setup

Python 3.14 was used for the reported runs (Windows, CPU only, 4 threads).

```
py -3.14 -m pip install -r requirements.txt
```

Use the same interpreter for installing and running (`py -3.14 ...`). A plain `python` command may point to a different installation.

## Reproduce everything

Run these from the folder that contains the `.py` files.

```
py -3.14 data_loader.py                          # downloads the data and verifies shapes (a few minutes, first run only)
py -3.14 swiftgate.py                            # self-test of the custom activation and its derivative
py -3.14 run_experiments.py                      # 6 activations x 3 datasets x 3 seeds = 54 runs
py -3.14 benchmark_activations.py                # speed of each activation on its own
py -3.14 make_plots.py --dataset mnist           # Q4 plots (convergence plot for MNIST)
```

The full set of 54 runs took roughly 1.5 to 2 hours on the author's CPU. Every finished run is written to `results/runs/`, so if the script is stopped it continues from where it stopped. Add `--force` to repeat finished runs.

Useful options of `run_experiments.py`:

```
--datasets mnist fashion_mnist wine_quality
--activations relu leaky_relu elu swish tanh swiftgate
--seeds 42 123 999
--max_epochs 100  --patience 10
--aggregate_only      # only rebuild Results.csv and the loss curves from the saved runs
```

Quick test (about 1 minute): `py -3.14 run_experiments.py --datasets wine_quality --seeds 42 --max_epochs 5`.

`results/runs/` is pre-populated with the 54 completed runs, so that command skips every run and trains nothing until the folder is moved aside. Back it up first, for example:

```
move results\runs results\runs_backup
py -3.14 run_experiments.py --datasets wine_quality --seeds 42 --max_epochs 5
del /q results\runs\*
move results\runs_backup results\runs
```

The short test therefore writes 6 throwaway JSON files that the two `move` commands remove again, and the 54 finished runs come back untouched.

Do not use `--force` for a quick test: it would overwrite the finished runs.

## Experimental setup

Fixed by the assignment: input -> 128 -> 64 -> 32 -> output, Adam with learning rate 0.001, batch size 32, up to 100 epochs, early stopping with patience 10, cross-entropy loss for MNIST and Fashion-MNIST, MSE loss for Wine Quality.

Choices that the assignment leaves open (identical for every activation):

- **Wine Quality is a regression task** (one output neuron, MSE loss). The red wine file is used (1,599 samples, 11 features). `load_wine_quality("both")` merges red and white wine if wanted. The target keeps its original units, so the reported MSE is in quality points squared.
- **Splits are fixed** (seed 0) and the same for every activation and every model seed. MNIST and Fashion-MNIST: 54,000 train, 6,000 validation, 10,000 test. Wine: 70/15/15. Only weight initialisation and batch order change with the model seed (42, 123, 999).
- **Normalisation statistics come from the training split only.** Images use one mean and one standard deviation over all training pixels. Wine features are standardised with `StandardScaler`.
- **Early stopping** watches the validation loss and restores the best weights. Test results come from those weights.
- **Epochs to Convergence** is the epoch with the lowest validation loss.
- **Time per epoch** is the wall-clock time of the training loop only (no evaluation). It varies between runs on a shared computer, which is why `benchmark_activations.py` measures the activations separately.
- **Weight initialisation** is the PyTorch default for `nn.Linear`.
- **Std** in all tables is the sample standard deviation (ddof = 1) over the 3 seeds.
- The reported accuracy is in percent. For Wine, the MSE of always predicting the training mean is 0.5285 on the test set, as a reference point.

## Custom activation: SwiftGate

```
f(x)  = x * 0.5 * (1 + x / (1 + |x|))  =  max(x, 0) - |x| / (2 (1 + |x|))
f'(x) = 1 - 1 / (2 (1 + x)^2)  for x >= 0,     1 / (2 (1 - x)^2)  for x < 0
```

The derivation, properties and design rationale are in Section 3 of the report. `swiftgate.py` checks the forward pass against the definition, the hand-derived derivative against autograd and `torch.autograd.gradcheck`.

## Notes

- Results can differ slightly on other machines or PyTorch versions, because floating-point operations are not guaranteed to give bitwise identical results everywhere.
- With 3 seeds, differences smaller than the standard deviation should not be read as a real ranking.
