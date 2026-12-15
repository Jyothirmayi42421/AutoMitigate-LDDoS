
# AutoMitigate-LDDoS

AutoMitigate-LDDoS is a Python framework for studying how to detect low-rate distributed denial-of-service (DDoS) attacks while keeping services available to legitimate users. It combines a temporal anomaly detector with a reinforcement learning policy that chooses how to respond when the detector is uncertain.

**Scope:** The framework reads recorded flow data and evaluates defensive actions in a simulated enterprise network. It does not capture traffic or change live network settings.

---

## Quick Start

Use Python 3.11 or 3.12. Open a terminal in the repository root, where `main.py` is located. The demo runs on a CPU and includes all required sample data.

### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

On Linux or macOS, run:

```bash
source .venv/bin/activate
```

In Windows PowerShell, run:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies and Check the Setup

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

### 3. Score the Sample Without Training

```bash
python predict.py --output scores.csv
```

Open `scores.csv` to inspect 15 generated traffic windows scored by the bundled checkpoint.

To print the same predictions in the terminal, run:

```bash
python predict.py
```

### 4. Train and Evaluate the Complete Demo

```bash
python main.py --mode demo
```

The demo trains fresh models and writes results to:

```text
results/demo/42/
```

Start with `detection.csv` and `mitigation.csv`.

To repeat the experiment without overwriting the first run, add `--out results/demo2`.

```bash
python main.py --mode demo --out results/demo2
```

### Google Colab

Open the demo notebook in Google Colab:

```text
notebooks/AutoMitigate_LDDoS_Colab.ipynb
```

Upload the project ZIP when prompted. The notebook expects an archive with an `AutoMitigate-LDDoS/` top-level folder.

---

## How the Framework Works

### Detection and Calibration

Five independently trained persistence-aware temporal deep autoencoders (PA-TDAE) learn patterns from benign traffic. Each model processes 32 observations spaced 250 milliseconds apart. This gives an eight-second window with a new score every four seconds.

The detector combines reconstruction error, distance from typical benign representations and persistence across windows. A separate validation split converts each model's score into an attack probability. The ensemble reports the mean probability and the disagreement between models.

### Reading a Prediction

| Field | Meaning |
| --- | --- |
| `p` | Mean calibrated attack probability across the ensemble. |
| `u` | Standard deviation of the five probabilities. Larger values indicate more disagreement. |
| `P` | Persistence of unusual reconstruction errors within the session. |
| `pred` | Binary decision at the validation-selected cutoff. A value of 1 indicates an attack prediction. |
| `state` | 0 normal, 1 suspicious, 2 confirmed risk, 3 recovery. |
| `risk` | Operational score computed as p × (1 − u). |

In the seventh example window, `pred` is 1 while `state` is 1 (suspicious). The eighth window reaches state 2. The distinction matters because a positive prediction alone does not authorize temporary blocking.

### Mitigation and Service Protection

The uncertainty-constrained proximal policy optimization (UC-PPO) agent makes a decision every second. It uses the latest detector output, traffic load, queue utilization, delay, estimated delivery and previous action. It can monitor, inspect, limit traffic, prioritize service or temporarily block an attributable simulated source.

A separate model estimates how much legitimate workload an action might reject. A conformal correction adjusts this estimate before the policy chooses an action. The default 5% budget applies to predicted loss. Actual loss can exceed it, particularly when demand changes.

See [Methodology and Assumptions](docs/methodology.md) for the scoring rules, simulator design and baseline adaptations.

---

## Run Experiments with Research Data

Download the flow CSVs separately. Keep the two collections in different directories and preserve their capture identifiers.

| Dataset and Location | Role |
| --- | --- |
| [LDDoS 2025](https://data.mendeley.com/datasets/hgv6c8j7b7/1) in `data/raw/primary/` | Train, calibrate and test the detector. Build workload profiles for simulation. |
| [HLD-DDoSDN 2024](https://sites.google.com/view/hld-ddosdn-datasets/home) in `data/raw/external/` | Evaluate transfer to a separate collection with the detector frozen. |

Read the [Data Preparation Guide](docs/data.md) before training.

Verify labels, feature units, session boundaries and timestamps. The default configuration uses pointwise detection when chronology is unverified and skips temporal mitigation.

Use [verified.yaml](configs/verified.yaml) only when its time and duration settings match your files.

### Audit the Inputs Before Training

```bash
python main.py --mode quick --stage audit --config configs/verified.yaml --out results/audit
```

Review `results/audit/42/partitions.csv` for session assignments and `distribution.csv` for observed class counts.

Resolve missing features or overlapping captures before continuing.

### Choose an Experiment

**Quick Experiment**

```bash
python main.py --mode quick --config configs/verified.yaml
```

**Full Experiment**

```bash
python main.py --mode full --config configs/verified.yaml --extended --both
```

The first command runs a reduced experiment. The second runs ten seeds, adds ablations and sensitivity tests, and compares temporal and pointwise detectors.

Full mode requires both collections and allocates 500,000 transitions per learned policy per seed.

Use `--seeds 42` to start with one seed.

```bash
python main.py --mode full --config configs/verified.yaml --extended --both --seeds 42
```

### Interpret the Results

Compare F1, precision, recall and calibration error in `detection.csv`.

In `mitigation.csv`, examine the following metrics together:

| Metric | Description |
| --- | --- |
| AS | Attack Suppression |
| LP | Legitimate Workload Admission |
| BSD | Completed Benign Service |
| P95 | 95th-Percentile Service Latency |

An admitted request can still wait in the queue or be dropped.

The output root contains `summary.csv` for up to five seeds.

Ten complete paired runs enable `paired.csv` with exact Wilcoxon tests, Holm-adjusted p-values and effect sizes.

Per-seed plots are available in `figures/` as PNG and PDF files.

---

## Verification and Reuse

The CPU test suite passed all 17 tests on Python 3.12. The demo uses generated data. Full public-dataset experiments remain unverified.

See the [Verification Record](docs/verification.md) for test coverage and the [License](LICENSE) for reuse terms.

Cite the original datasets when publishing results.
