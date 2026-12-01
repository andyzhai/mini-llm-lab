# mini-llm-lab

## M0 · Learn arithmetic from examples

Start with two inputs, one output and three trainable numbers. Can gradient descent recover addition? What happens if the training labels change to products? This lab follows the weights from their first random values to the function they compute after training.

The implementation lives directly in [m0/](m0/). The four [recorded CPU experiments](experiments/m0/) include every parameter, prediction and plotted data point.

### Run it on Windows

From the project directory, use the existing environment or create one with these PowerShell commands. The recorded runs used Python 3.14.7 and the versions in [requirements.txt](requirements.txt). Training, plotting, inspection and tests run locally.

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Trace a saved multiplication model immediately, then train your first addition model.

~~~powershell
.\.venv\Scripts\python.exe -m m0 inspect experiments/m0/multiply-tanh -0.7 0.4
.\.venv\Scripts\python.exe -m m0 train --task add --out runs/add
.\.venv\Scripts\python.exe -m pytest -q
~~~

### Follow one gradient

The addition model computes `prediction = w₀ a + w₁ b + c`. Its training objective is the mean squared error between predictions and labels. The optimizer can change either weight and the bias. Only the dataset generator knows which arithmetic operation produced a label.

1. **Forward pass.** At initialization, the input pair `(-0.3, 0.2)` produced `0.541669`. Its label was `-0.1`, giving a squared error of `0.411739`.
2. **Backward pass.** The derivative of this squared error with respect to the prediction is twice the residual, or `1.283337`. Multiplying by the first input gives this example’s gradient for `w₀`, or `-0.385001`.
3. **Update.** Averaging over all 306 training examples gave a gradient of `-0.901140` for `w₀`. SGD applied `w₀ ← w₀ − 0.1 × gradient`, moving it from `-0.312003` to `-0.221889` on the first step.
4. **Convergence.** After 400 updates, the learned weights were `0.9999999999997036` and `0.9999999999997033`. The bias was `2.24e-14`. Because the entire model is affine, these three numbers describe its behavior even between sampled grid points.

The first example’s derivatives and the full-batch update are both in the [addition report](experiments/m0/add-linear/report.json). Follow the subsequent updates in its [weight trajectories](experiments/m0/add-linear/weights.png) and [loss curve](experiments/m0/add-linear/loss.png). For a debugger, set breakpoints on the prediction, `loss.backward()` and `optimizer.step()` lines in the [training loop](m0/experiment.py).

### Change the labels to multiplication

A single affine layer has the same slope in `a` for every value of `b`. The target product has slope `b`. Adding a hidden layer lets the network bend its response. Each hidden unit computes `tanh(u a + v b + d)`, and the readout learns a weighted sum of those activations. Both architectures receive just the two raw inputs.

All three multiplication runs use the same examples, full-batch Adam, learning rate 0.02 and 2,000 updates. The seed is 7 for parameter initialization and 17 for splitting the data.

| Recorded run | Parameters | Train MAE | Validation MAE | Test MAE | Extrapolation MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Addition, linear](experiments/m0/add-linear/report.json) | 3 | 2.04e-13 | 2.04e-13 | 2.28e-13 | 4.76e-13 |
| [Multiplication, linear](experiments/m0/multiply-linear/report.json) | 3 | 0.2734 | 0.2773 | 0.2966 | 1.3280 |
| [Multiplication, 4 tanh units](experiments/m0/multiply-tanh/report.json) | 17 | 0.0207 | 0.0302 | 0.0291 | 0.5725 |
| [Multiplication, same 4 units initialized to zero](experiments/m0/multiply-zero/report.json) | 17 | 0.2752 | 0.2653 | 0.2874 | 1.3254 |

The four randomly initialized units approximated multiplication on unseen pairs in the training range. Their error increased on the wider grid. There is also a mathematical limit here. Each tanh output is bounded, so this finite weighted sum is bounded, while the magnitude of a product can grow arbitrarily large. Four units are an observed working example for this error level. Establishing a minimum width would require a defined success threshold and a sweep over widths and seeds.

The zero-initialized run explains one way learning can stall. All hidden activations start at zero, so the readout weight gradients are zero. All readout weights start at zero, so the hidden units also receive zero gradient. Only the output bias moves. Compare the [randomly initialized weights](experiments/m0/multiply-tanh/weights.png) with the [zero-initialized weights](experiments/m0/multiply-zero/weights.png).

### Reproduce and vary the experiments

~~~powershell
$python = ".\.venv\Scripts\python.exe"
$product = @("--task", "multiply", "--optimizer", "adam", "--learning-rate", "0.02", "--steps", "2000")
& $python -m m0 train @product --out runs/multiply-linear
& $python -m m0 train @product --hidden 4 --out runs/multiply-tanh
& $python -m m0 train @product --hidden 4 --init zeros --out runs/multiply-zero
~~~

Each run takes a fresh output directory. To investigate capacity, hold the split and optimizer fixed and change `--hidden` to 1, 2 or 8. To investigate initialization, repeat a width with different `--seed` values. Use `--activation relu` to change the hidden units’ response. Compare variants on validation data, reserving a fresh, untouched holdout for a new study if prior test results informed the choices.

### How the evidence is produced

- **Inputs and labels.** The default in-range grid contains 21 evenly spaced values per axis from −1 to 1. The generator shuffles unordered pairs, assigns about 70%, 15% and 15% to training, validation and test, then expands each pair into both orders. This keeps `(a,b)` and `(b,a)` together. For split seed 17 the three sets contain 306, 65 and 70 ordered examples. [Dataset generator](m0/data.py)
- **Extrapolation.** An additional 1,240 pairs use the same grid spacing across [−2, 2], with at least one operand outside [−1, 1]. None occurs in any in-range split. MAE in the table is the average absolute difference in output units. The evaluator also reports mean squared error and maximum absolute error. [Evaluator](m0/evaluate.py)
- **Training.** PyTorch initializes each affine layer from a uniform distribution scaled by its input width. A full-batch update uses training labels only. Train and validation MSE are logged before training, after the first step, at the configured interval and at the end. Both holdouts are scored after the fixed training budget. [Network](m0/model.py) · [Training loop](m0/experiment.py)
- **Inspection.** `report.json` records configuration, software versions, the first forward and backward pass, first-update gradients and weights, final weights, learned equations and metrics. `history.csv` contains losses and every parameter at logged steps. `predictions.csv` contains every split, input, label and final prediction. `loss.png` and `weights.png` visualize the history. The `inspect` command reloads the full-precision weights and shows a new input’s forward pass.
