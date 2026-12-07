# ThermoPlace — Thermal-Aware VM Scheduling Simulator

ThermoPlace is a Python-based simulator for evaluating thermal-aware Virtual Machine (VM) placement across a configurable, multi-rack data centre infrastructure.

It compares two VM scheduling approaches:

- **First-Fit:** Places each VM on the first server that satisfies the resource constraints.
- **Tabular Q-Learning:** Uses a reinforcement-learning policy to select a feasible server while considering thermal conditions, resource utilization, and load balance.

The project uses workload data derived from **Azure Public Dataset V2** and includes configurable infrastructure, server power states, thermal modelling, energy estimation, and chronological workload simulation.

## Project Objectives

- Simulate VM placement across multiple racks and physical servers.
- Compare First-Fit and Q-Learning scheduling strategies.
- Account for CPU and memory capacity constraints.
- Model server and rack temperature changes.
- Estimate energy consumption using a reference server power model.
- Evaluate scheduling behaviour over workload time snapshots.
- Support configurable workload sizes, infrastructure, and experiment parameters.

## Scheduling Approaches

### First-Fit

First-Fit examines available servers in order and places a VM on the first server with sufficient CPU and memory capacity.

### Tabular Q-Learning

The Q-Learning scheduler learns a placement policy using a state representation that includes resource utilization and thermal information.

Its reward function considers thermal conditions, resource utilization, and load balance. The implementation is experimental: Q-Learning is not assumed to outperform First-Fit, and its performance must be evaluated using simulation results.

## Dataset

The project uses workload data derived from **Azure Public Dataset V2**.

Processed files included in the repository:

- `data/processed/azure_cpu_sample.csv`
- `data/processed/azure_workload.csv`

The raw Azure dataset files are not included in this repository. Refer to the [Azure Public Dataset](https://github.com/Azure/AzurePublicDataset) for information about the original data.

The processed workload contains VM resource information and CPU utilization observations used by the simulator.

The number of VMs selected for an experiment can be configured, subject to the available processed workload and infrastructure capacity. Unsupported resource configurations are handled by the workload processing and validation logic.

## Infrastructure and Simulation

The infrastructure model supports configurable:

- Number of racks.
- Number of servers per rack.
- Server CPU and memory capacity.
- Ambient and inlet temperatures.
- Warm, hot, and hotspot temperature thresholds.
- Server heating and cooling parameters.
- Rack-level thermal behaviour.
- Thermal simulation intervals.

The simulator also models server power states, including active, idle, starting, and off states.

## Energy and Thermal Modelling

### Energy model

The energy model uses a reference server power curve based on Dell PowerEdge R770 SPECpower-style data.

This is a modelling reference, not a measurement of Azure server power consumption.

Power Usage Effectiveness (PUE) values used in experiments are illustrative assumptions, not measured Azure data-centre values.

### Thermal model limitations

The thermal model is simplified and has not been validated against physical server temperature measurements or a real data-centre cooling system.

Simulated temperatures should therefore be interpreted as model outputs, not actual Azure temperatures.

## Project Structure

```text
ThermoPlace/
├── data/
│   └── processed/
│       ├── azure_cpu_sample.csv
│       └── azure_workload.csv
├── src/
│   ├── models.py
│   ├── infrastructure.py
│   ├── simulator.py
│   ├── q_learning_scheduler.py
│   ├── train_q_learning.py
│   ├── compare_schedulers.py
│   ├── train_q_learning_timeseries.py
│   ├── compare_schedulers_timeseries.py
│   ├── dashboard_runner.py
│   └── ...
├── scripts/
│   └── plot_multiseed_results.py
├── tests/
├── outputs/
│   └── ... (generated experiment results)
├── .github/
│   └── workflows/
│       └── tests.yml
├── app.py
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.12 or Python 3.14 (versions verified for this project)
- pip
- Git

The project has been tested locally with Python 3.12 and Python 3.14. GitHub Actions is configured to run the test suite with Python 3.12.

## Installation (Windows PowerShell)

Clone the repository:

```powershell
git clone https://github.com/Sneha-Yakkundi/ThermoPlace.git
cd ThermoPlace
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Streamlit Dashboard

Launch the interactive dashboard from the project root:

```powershell
python -m streamlit run app.py
```

Streamlit opens the dashboard in your browser. The dashboard provides controls for configuring and running experiments, including workload, infrastructure, thermal settings, Q-Learning training parameters, PUE, and random seed.

Each dashboard experiment is saved in its own output directory so that results from separate runs can be kept distinct.

To stop the dashboard, press `Ctrl+C` in the terminal.
## Running Tests

Run the complete test suite from the project root:

```powershell
python -m pytest -q
```

The test suite covers project models, infrastructure, scheduling algorithms, simulation behaviour, and other implemented functionality.

GitHub Actions also runs the test suite automatically when changes are pushed to the repository.

## Running Experiments

Run all commands from the project root with the virtual environment activated.

Use Python module execution (`python -m`) rather than running files directly from the `src` directory. This ensures that project imports resolve correctly.

### 1. One-time VM placement experiment

This workflow trains a Q-Learning policy and compares it with First-Fit using the workload selected for the experiment.

**Step 1 — Train Q-Learning**

```powershell
python -m src.train_q_learning
```

**Step 2 — Compare First-Fit and Q-Learning**

```powershell
python -m src.compare_schedulers
```

The scheduler comparison also generates `server_utilization_details.csv`, which records the final allocation details for each server under both scheduling approaches. It includes VM assignments, allocated and remaining CPU and memory resources, utilization percentages, final modeled temperature, and thermal zone. These are final-state details, not per-timestamp utilization measurements.

Generated files:

- `outputs/q_learning_table.json`
- `outputs/q_learning_training_history.csv`
- `outputs/scheduler_comparison.csv`
- `outputs/server_utilization_details.csv`

The comparison script loads the Q-table generated by the corresponding training script.

### 2. Chronological Azure time-series experiment

This workflow trains and evaluates the schedulers using chronological CPU utilization observations from the Azure-derived workload.

**Step 1 — Train Q-Learning**

```powershell
python -m src.train_q_learning_timeseries
```

**Step 2 — Compare First-Fit and Q-Learning**

```powershell
python -m src.compare_schedulers_timeseries
```

Generated files:

- `outputs/q_learning_timeseries_warm_table.json`
- `outputs/q_learning_timeseries_warm_history.csv`
- `outputs/scheduler_timeseries_warm_comparison.csv`
- `outputs/scheduler_timeseries_warm_metrics.csv`

The chronological workflow uses its own Q-table. Do not substitute the Q-table from the one-time experiment because the two workflows use different state representations.

### 3. Configuring experiments

The experiment scripts support command-line arguments for changing workload and infrastructure settings.

For example, a one-time training experiment can be configured as follows:

```powershell
python -m src.train_q_learning --vms 100 --episodes 20 --servers 10 --racks 2 --server-vcpus 32 --server-memory 128 --seed 42
```

The corresponding comparison can use the same infrastructure settings:

```powershell
python -m src.compare_schedulers --vms 100 --servers 10 --racks 2 --server-vcpus 32 --server-memory 128 --seed 42
```

These values are example experiment settings, not fixed simulator limits.

Other configurable parameters include:

- Workload size and random seed.
- Number of training episodes.
- Server and rack configuration.
- Server CPU and memory capacity.
- Ambient and inlet temperatures.
- Thermal thresholds and heating/cooling rates.
- Q-Learning learning rate, discount factor, and exploration settings.
- Reward weights are defined by the QLearningConfig defaults and recorded in experiment metadata. They are not currently exposed as CLI or dashboard inputs.
- PUE and output file locations.

For the chronological workflow, timestamp ranges can also be configured.

Inspect the available arguments for any experiment using:

```powershell
python -m src.train_q_learning --help
python -m src.compare_schedulers --help
python -m src.train_q_learning_timeseries --help
python -m src.compare_schedulers_timeseries --help
```

**Important:** For a meaningful comparison, use matching workload, infrastructure, and timestamp settings during training and evaluation. Retrain the policy when changing settings that affect its state representation or compatibility. Each comparison should load the Q-table generated by its corresponding training workflow.

## Reproducibility

Experiments may depend on workload size, simulation intervals, infrastructure settings, and Q-Learning parameters.

Where randomization is used, configure the random seed to make runs reproducible.

When reporting results, record:

- Workload size and selected workload.
- Random seed.
- Number of racks and servers.
- Server CPU and memory capacities.
- Thermal parameters and simulation interval.
- Q-Learning training parameters.
- PUE assumption.
- Generated result files.

Use identical evaluation conditions when comparing scheduling algorithms.

## Limitations

- The simulator does not represent the complete physical infrastructure of Azure.
- The thermal model is simplified and is not validated against physical temperature measurements.
- The server power curve is a reference model, not Azure telemetry.
- PUE values are illustrative assumptions.
- The Q-Learning implementation is experimental.
- A scheduling algorithm's effectiveness must be established from experimental results; no algorithm is assumed to be universally superior.
- Simulation results depend on the selected workload, infrastructure configuration, and modelling assumptions.


## Five-Seed Evaluation

A five-seed experiment was conducted to examine variation in Q-Learning training randomness and VM placement order.

### Validating and plotting five-seed results

After generating the five-seed comparison CSV files, run:

```powershell
python scripts/plot_multiseed_results.py
```

This validates the experiment results and generates aggregate plots in `outputs/multiseed/plots/`.

### Experimental configuration

- Workload: 120 VMs selected from the processed Azure-derived workload.
- Random seeds: 42, 43, 44, 45, and 46.
- Training episodes: 30 per seed.
- Infrastructure: 12 servers across 3 racks.
- Server capacity: 32 vCPUs and 128 GB memory per server.
- Ambient temperature: 26°C.
- Inlet temperature: 27°C.
- Temperature thresholds: 29°C warm, 33°C hot, and 36°C hotspot.
- PUE: 1.5 (illustrative assumption).

The same selected VM population and infrastructure configuration were used across seeds. The seeds varied training randomness and VM placement order; they did not represent independently sampled workloads.

### Running one seed

Example training command for seed 42:

```powershell
python -m src.train_q_learning --vms 120 --episodes 30 --seed 42 --servers 12 --racks 3 --server-vcpus 32 --server-memory 128 --ambient-temperature 26 --inlet-temperature 27 --warm-threshold 29 --hot-threshold 33 --hotspot-threshold 36 --output-dir outputs/multiseed/seed_42
```

### Aggregate results

| Metric | First-Fit (mean ± SD) | Q-Learning (mean ± SD) |
|---|---:|---:|
| Facility energy (kWh) | 45.1652 ± 0.0000 | 45.4887 ± 0.1394 |
| Maximum modeled temperature (°C) | 27.2468 ± 0.0000 | 27.3442 ± 0.2004 |
| Maximum CPU utilization (%) | 14.8992 ± 0.0000 | 17.6751 ± 1.9963 |
| Maximum memory utilization (%) | 100.0000 ± 0.0000 | 92.5000 ± 3.4799 |
| Servers used | 11.0000 ± 0.0000 | 12.0000 ± 0.0000 |

Both schedulers placed all 120 VMs in every run, with no rejected VMs and no hotspot servers.

First-Fit achieved lower mean facility energy, maximum modeled temperature, maximum CPU utilization, and server count. Q-Learning achieved lower maximum memory utilization. These results indicate a trade-off rather than an overall advantage for Q-Learning.

Standard deviation (SD) is the population standard deviation across the five seeds.

### Limitations

- The five seeds use the same selected VM population; they do not represent independent workload samples.
- The thermal model is simplified and is not validated against physical Azure server temperature measurements.
- Energy estimates use a reference server power model and an illustrative PUE of 1.5, not measured Azure facility energy.
- The results describe controlled simulator experiments and should not be interpreted as measurements of actual Azure infrastructure.


## License

No license has been selected for this project yet. Unless a license is added, the repository should be treated as having all rights reserved.
