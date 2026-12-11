# MLDS 490 - Assignment 4: AutoML

**Author:** Hao Wang  
**GitHub:** [haowang20261-ui](https://github.com/haowang20261-ui)  
**Repository:** [Assignment-4--AutoM](https://github.com/haowang20261-ui/Assignment-4--AutoM)

## 1. Project Overview

This project compares a Genetic Algorithm (GA), implemented from scratch, and Bayesian Optimization (BO), implemented using the `bayesian-optimization` package, for neural network hyperparameter optimization on the digit subset of Federated EMNIST. The objective is to maximize validation macro-F1 by selecting an integer mini-batch size from 16 to 1024 and a hidden-layer activation from ReLU, Sigmoid, and Tanh (3,027 possible configurations).

Both methods use a 784-128-10 multilayer perceptron, cross-entropy loss, mini-batch SGD, and a formal learning rate of 0.01. The digit-only training data are divided into 7,613 training and 1,904 validation samples using a stratified 80/20 split (seed 42). Final models are trained from scratch on all 9,517 samples and evaluated on 1,049 independent test samples. Test results are not used for hyperparameter selection.

## 2. Files and Environment

Expected local directory layout:

```text
Assignment-4--AutoM/
|-- README.md
|-- Assignment 4- AutoM.ipynb
|-- train_data.npy
|-- test_data.npy
`-- Output/                     # Generated automatically
    |-- GA_Formal_<timestamp>/
    |   `-- Final_Model/
    |-- BO_Formal_<timestamp>/
    |   `-- Final_Model/
    `-- Figures and validation CSV files
```

Use the original course-provided Assignment 3 data files (`train_data.npy` and `test_data.npy`). The notebook expects exactly one file matching each of `train_data*.npy` and `test_data*.npy`. The data are loaded with `allow_pickle=True`; use only trusted course-provided files. Obtain the data from the course if they are not included in the repository.

### Dependencies

The recorded experiment used Python 3.11.15, Windows, an NVIDIA GeForce RTX 4090 Laptop GPU (approximately 16 GiB VRAM), 32 GB system RAM, and PyTorch with CUDA 12.6.

| Package | Recorded version |
|---|---|
| NumPy | 2.4.6 |
| PyTorch | 2.14.1+cu126 |
| scikit-learn | 1.9.0 |
| Matplotlib | 3.11.0 |
| pandas | 3.0.5 |
| psutil | 7.2.2 |
| bayesian-optimization | 3.4.0 |
| SciPy, Jupyter, ipykernel | Required; versions not recorded |

Create an environment and install the dependencies:

```bash
conda create -n automl python=3.11 -y
conda activate automl
python -m pip install numpy scikit-learn matplotlib pandas psutil scipy jupyter ipykernel
python -m pip install bayesian-optimization==3.4.0
```

Install PyTorch separately using the instructions appropriate for your operating system and GPU at <https://pytorch.org/get-started/locally/>. Match the recorded versions where available for closer reproduction. A CUDA-enabled GPU is strongly recommended; the notebook selects CPU if CUDA is unavailable, but CPU execution will take longer.

```bash
python -m ipykernel install --user --name automl --display-name "Python (AutoML)"
jupyter notebook
```

## 3. How to Run

1. Clone or download this repository. Place both course data files in the project directory.
2. Open `Assignment 4- AutoM.ipynb` and select the `Python (AutoML)` kernel (or the existing compatible environment).
3. Restart the kernel and execute cells in order, from Step 0 through Step 18E. If Step 0 prompts for a project directory, enter the absolute path containing the notebook and both data files.
4. Inspect the printed summaries and generated CSV files before continuing to the next stage. Part 2 reuses the data, model, training functions, and results created in Part 1; do not restart the kernel between the two parts.

| Notebook steps | Purpose |
|---|---|
| 0-3B.3 | Environment, data preparation, MLP, runtime and convergence calibration |
| 4-9 | GA implementation and component/synthetic validation |
| 10 | Formal GA hyperparameter search |
| 11A-12 | Final GA training, independent testing, and required plots |
| 13A-13E | GA edge cases, operator experiments, synthetic comparisons, and diagnostic plots |
| 14A-14D | BO package compatibility, GP/UCB setup, convergence pilots, and synthetic validation |
| 15 | Formal BO search (reuses three pilot evaluations) |
| 16A-17B | Final BO training, independent testing, plots, and GA/BO comparison |
| 18A-18E | BO edge cases, predictive validation, UCB sensitivity, matched-budget experiments, and diagnostic plots |

The recorded GA search took 24.72 minutes, and the formal BO search took 26.88 minutes excluding the three earlier pilots. Additional setup, calibration, final training, and validation require extra time. Results and runtimes may vary with hardware and software. Step 16A includes assertions for the recorded BO optimum (batch size 16, ReLU, 90,000 updates); if a legitimate rerun produces a different optimum, review the search results and adapt those run-specific assertions to the newly selected configuration before proceeding. No automatic recovery of an interrupted formal search is implemented; completed evaluations are saved incrementally.

## 4. Algorithm Pseudocode

### Part 1 - Genetic Algorithm

Each chromosome contains an integer batch size and a one-hot activation group. Roulette selection uses normalized fitness, with uniform probabilities when all fitness values are zero. Crossover occurs between the two logical genes to preserve valid categorical encodings. Random resetting mutation changes one logical gene to a different valid value. Age-based replacement removes the oldest individuals, breaking age ties by birth generation and ID.

```text
Initialize 10 unique chromosomes using seed 42
Evaluate each chromosome using a fresh MLP and validation data
    Use SGD and record the best sampled validation macro-F1
    Stop using the progress rule or the 60,000-update cap
    Cache fitness and training metadata for repeated chromosomes

Record population mean and maximum fitness
For generation = 1 to 15:
    Select two parents using roulette selection
    Apply one-point crossover (probability = 1.0)
    For each of the two offspring:
        Apply random resetting mutation (probability = 0.2)
        Evaluate fitness or reuse the cached result
    Remove the two oldest individuals
    Increment surviving individuals' ages and insert newborns
    Record population fitness and search history

Select the highest-fitness individual in the FINAL population
Train a fresh MLP on the combined training and validation data
    Use the selected configuration and its best recorded update count
Evaluate the final model on the independent test set
```

The formal GA uses a minimum of 20,000 updates, validation checks every 1,000 updates, and an eight-check patience rule based on meaningful F1 or validation-loss improvement. The formal search does not use elitism; elitism is evaluated separately in Step 13D.

### Part 2 - Bayesian Optimization

BO uses native integer and categorical parameters, a Gaussian Process with a Matern kernel (nu = 2.5), and Upper Confidence Bound (UCB), `UCB(x) = mean(x) + kappa * std(x)`, with kappa = 2.576. Each candidate's objective is its terminal validation macro-F1, rather than its historical maximum.

```text
Initialize the GP-based Bayesian optimizer with seed 42
Register 3 convergence-pilot results and 7 random unique configurations
For each new configuration:
    Train a fresh MLP with SGD
    Check convergence every 1,000 updates
    Stop when the convergence rule is met or at 90,000 updates
    Return terminal validation macro-F1

For iteration = 1 to 8:
    Fit the GP to all registered observations
    Suggest a candidate using UCB
    If the candidate has already been evaluated:
        Rank all remaining configurations by UCB
        Choose the highest-ranked unseen configuration
    Evaluate the black-box objective
    Register the new observation and record the best observed fitness

Select the best observed configuration among all 18 evaluations
Train a fresh MLP on the combined training and validation data
    Use the selected candidate's actual stopping update count
Evaluate the final model on the independent test set
```

The BO convergence heuristic compares consecutive five-check windows using F1 mean change (<= 0.002), recent F1 standard deviation (<= 0.004), and relative validation-loss change (<= 0.02). Three consecutive stable checks are required after at least 20,000 updates. Candidates reaching the cap without satisfying the heuristic receive their finite-budget terminal F1; convergence is not guaranteed.

## 5. Validation Experiments

Run these cells after completing the preceding formal experiments. The additional Steps 13A-13E and 18A-18E use existing observations or inexpensive synthetic objectives and do not require additional neural network training.

| Step | Experiment and purpose | Recorded result |
|---|---|---|
| 13A | GA edge cases: zero fitness, boundary mutation, duplicates, age ties, budget limits | 9/9 checks passed |
| 13B | Compare roulette frequencies, crossover inheritance, and mutation rates with theory | 7/7 checks passed; maximum selection error 0.003937; observed mutation rate 19.97% |
| 13C | Compare GA, GA without mutation, and random search across 30 seeds | 90 runs; mutation reduced mean optimality gap |
| 13D | Test whether elitism prevents the loss of the best individual | 30 paired seeds; mean final best 0.860506 vs. 0.948166 with elitism |
| 13E | Visualize individual survival and paired elitism results | Historical best removed at generation 4 |
| 17B | Compare paired independent test predictions | McNemar p = 0.016125 (accuracy comparison) |
| 18A | BO boundaries, duplicate suggestions, constant objectives, near-zero uncertainty, and stopping safeguards | 8/8 checks passed |
| 18B | GP leave-one-out and sequential predictive validation | Sequential interval coverage 62.5%; activation-mean baseline had lower LOO error than GP |
| 18C | Compare four UCB exploration parameters over 10 seeds | 40 runs; kappa = 1 had the highest mean synthetic fitness |
| 18D | Compare GA, BO, and random search with identical initial points and 18 unique evaluations | 30 runs; BO won 9/10 paired comparisons against each baseline, with one tie |
| 18E | Plot the GP landscape and sequential prediction calibration | Trial 17 prediction error was 433.9 predictive standard deviations |

The shared synthetic objective is `f(B,A) = 1 - 0.65 * abs(B-256)/768 - 0.2 * I(A != tanh)`, with known maximum 1 at `(256, tanh)`. The synthetic experiments diagnose search behavior, not generalization on unseen datasets. The negative GP calibration findings are retained rather than treated as failed code checks.

## 6. Sample Output

The following results are from the completed notebook run, not guaranteed outcomes for every rerun.

| Metric | GA | BO |
|---|---:|---:|
| Selected batch size | 828 | 16 |
| Selected activation | Tanh | ReLU |
| Selected validation macro-F1 | 0.944447 | 0.959668 |
| Final training macro-F1 | 0.969842 | 0.978861 |
| Independent test macro-F1 | 0.947031 | 0.959989 |
| Test accuracy | 0.946616 | 0.959962 |
| Test loss | 0.204290 | 0.172119 |
| Evaluation requests | 40 | 18 |
| Unique evaluations | 18 | 18 |
| Search SGD updates | 1,080,000 | 1,459,000 |
| Search model-training time (min) | 24.66 | 31.90 |
| Final training updates | 60,000 | 90,000 |
| Incorrect test predictions | 56 | 42 |

BO produced a higher test macro-F1 in this run. It corrected 22 GA errors and introduced 8 new errors. The formal methods had the same number of unique evaluations but different initial designs, objective definitions, and SGD budgets, so the difference cannot be attributed solely to the search algorithms. All 18 GA candidates and 11 of 18 BO candidates reached their respective update caps without meeting their stopping criteria.

### Matched-budget synthetic comparison (Step 18D)

| Method | Mean historical best fitness | Mean optimality gap | Fitness >= 0.99 |
|---|---:|---:|---:|
| GA | 0.922559 | 0.077441 | 2/10 |
| BO | 0.998646 | 0.001354 | 10/10 |
| Random search | 0.877337 | 0.122663 | 1/10 |

This comparison uses 10 paired seeds, identical initial configurations, and 18 unique evaluations per method. The structured synthetic landscape favors effective surrogate modeling; the result does not establish universal BO superiority.

## 7. Output Files

All generated results are saved in `Output/`. Timestamped formal-run directories contain candidate evaluations, training histories, search summaries, validation checks, and final model checkpoints. Each `Final_Model/` directory includes `final_model.pt`, `final_training_history.csv`, `test_summary.json`, `test_predictions.csv`, and classification/confusion-matrix outputs. The root output directory also contains `GA_BO_Comparison.csv`, additional validation CSV files, and the following figures (PNG and PDF):

| GA | BO |
|---|---|
| `GA_Population_Fitness` | `BO_Search_Progress` |
| `GA_Final_Training_F1` | `BO_Final_Training_F1` |
| `GA_Population_Survival_Map` | `BO_Surrogate_Landscape` |
| `GA_Elitism_Paired_Comparison` | `BO_Prediction_Calibration` |

### Example figures

After generating or uploading the figures, the following images show the formal search progress.

![GA population fitness](Output/GA_Population_Fitness.png)

![BO search progress](Output/BO_Search_Progress.png)

## 8. Further Validation

With three additional months, investigate GA mutation, selection pressure and elitism; improve GP kernels, noise modeling and uncertainty calibration; and compare both algorithms with random search under identical objective definitions and compute budgets across multiple seeds, architectures and datasets.

## Reference

Bayesian Optimization package: <https://github.com/bayesian-optimization/BayesianOptimization>.
