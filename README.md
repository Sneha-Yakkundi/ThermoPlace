# ThermoPlace — Thermal-Aware VM Scheduling Simulator

ThermoPlace is a Python-based simulator for evaluating thermal-aware Virtual Machine (VM) placement in a multi-rack data centre.

It compares two VM scheduling approaches:

- **First-Fit:** Places each VM on the first server that satisfies the resource constraints.
- **Tabular Q-Learning:** Uses a reinforcement-learning policy to select a feasible server while considering thermal conditions, resource utilization, and load balance.

The project uses workload data derived from the Azure Public Dataset V2 and includes configurable infrastructure, server power states, thermal modelling, and energy estimation.

## Project Objectives

- Simulate VM placement across multiple racks and physical servers.
- Compare First-Fit and Q-Learning scheduling strategies.
- Account for CPU and memory capacity constraints.
- Model server and rack temperature changes.
- Estimate energy consumption using a reference server power model.
- Evaluate scheduling behaviour over workload time snapshots.
- Support configurable infrastructure and experiment parameters.

## Scheduling Approaches

### First-Fit

First-Fit examines available servers in order and places a VM on the first server with sufficient CPU and memory capacity.

### Tabular Q-Learning

The Q-Learning scheduler learns a placement policy using a state representation that includes resource utilization and thermal information. Its reward function considers thermal conditions, utilization, and load balance.

The implementation is experimental. Q-Learning is not assumed to outperform First-Fit; its performance must be evaluated using the simulation results.

## Dataset

The project uses workload data derived from **Azure Public Dataset V2**.

Processed files included in this repository:

- `data/processed/azure_cpu_sample.csv`
- `data/processed/azure_workload.csv`

The raw Azure dataset files are not included in the repository. Refer to the Azure Public Dataset documentation for information about the original data.

The processed workload contains VM resource information and CPU utilization observations used by the simulator.

## Infrastructure and Simulation

The infrastructure model supports configurable:

- Number of racks.
- Number of servers per rack.
- Server CPU and memory capacity.
- Ambient and inlet temperatures.
- Warm, hot, and hotspot temperature thresholds.
- Server heating and cooling parameters.
- Rack-level thermal behaviour.

The simulator also models server power states, including active, idle, starting, and off states.

## Energy and Thermal Modelling Limitations

The energy model uses a reference server power curve based on Dell PowerEdge R770 SPECpower-style data. It is a modelling reference, not a measurement of Azure server power consumption.

Power Usage Effectiveness (PUE) values used in experiments are illustrative assumptions, not measured Azure data-centre values.

The thermal model is simplified and has not been validated against physical server temperature measurements or a real data-centre cooling system. Simulated temperatures should therefore be interpreted as model outputs, not actual Azure temperatures.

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
│   └── ...
├── tests/
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or later
- pip

Python 3.10+ is recommended. The project should be tested with the Python version used for your experiments.

## Installation (Windows PowerShell)

Clone the repository:

```powershell
git clone <REPOSITORY_URL>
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

## Running Tests

Run the complete test suite from the project root:

```powershell
python -m pytest -q
```

The tests cover the project models, infrastructure, scheduling algorithms, simulation behaviour, and experiment outputs.

## Running Experiments

Experiment scripts are located in `src/`.

Run a script's help command, where supported, to inspect its available arguments:

```powershell
python src/<script_name>.py --help
```

Use the experiment scripts and their configured parameters to run the desired workload and scheduling comparisons. Check each script's configuration before running it.

## Reproducibility

Experiments may depend on configurable workload sizes, simulation intervals, infrastructure settings, and Q-Learning parameters.

Where randomization is used, configure the random seed to make runs reproducible. Record the workload, infrastructure configuration, and algorithm parameters when comparing experiment results.

## Limitations

- The simulator does not represent the complete physical infrastructure of Azure.
- The thermal model is simplified and is not validated against physical temperature measurements.
- The server power curve is a reference model, not Azure telemetry.
- PUE values are illustrative assumptions.
- A scheduling algorithm's effectiveness must be established from experimental results; no algorithm is assumed to be universally superior.

## License

No license has been selected for this project yet. Unless a license is added, the repository should be treated as having all rights reserved.
