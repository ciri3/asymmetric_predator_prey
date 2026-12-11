# Asymmetric Predator-Prey

## Project Overview

This project investigates competitive coevolution in asymmetric predator-prey systems using Genetic Programming (GP).

Two populations of GP controllers evolve simultaneously in a continuous two-dimensional environment, where multiple predators attempt to capture a single, faster prey. The project investigates the emergence of cooperative hunting strategies in predators and adaptive evasion strategies in prey through competitive coevolution.

The project includes:

- Competitive coevolution of predator and prey controllers.
- Configurable simulation environment with optional static obstacles.
- Local numerical optimization of Ephemeral Random Constants (ERCs).
- Preservation of generation champions.
- Interactive graphical replay.
- External fitness and cross-generational evaluation.

## 1. Installation

### Install uv

The project uses `uv` for Python environment and dependency management.

If `uv` is not already installed, use one of the following commands.

**macOS and Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Restart the terminal if necessary and verify the installation:

```bash
uv --version
```

Further installation instructions are available in the [official uv documentation](https://docs.astral.sh/uv/getting-started/installation/).

### Set up the project

Download and extract the project, then open a terminal in its root directory, containing `pyproject.toml` and `uv.lock`.

Install the project and its dependencies:

```bash
uv sync --locked --extra visualization
```

The project requires Python 3.11 or later. The Python environment and dependencies are managed automatically by `uv`.

The `visualization` extra installs Pygame, which is required for graphical replay. For headless execution only, use:

```bash
uv sync --locked
```

## 2. Command Line Interface

The application provides four commands:

| Command | Description |
|---|---|
| `train` | Evolve predator and prey populations. |
| `replay` | Visualize saved generation champions. |
| `evaluate` | Evaluate champions against fixed benchmark controllers. |
| `cross-evaluate` | Evaluate champions against opponents from different generations. |

Display the general help:

```bash
uv run predator-prey --help
```

Display the available parameters and default values for each command:

```bash
uv run predator-prey train --help
uv run predator-prey replay --help
uv run predator-prey evaluate --help
uv run predator-prey cross-evaluate --help
```

All commands should be executed from the project root.

## 3. Running an Experiment

### Quick execution check

A small experiment can be executed using the `--smoke` preset:

```bash
uv run predator-prey train results/smoke --smoke
```

This preset uses four individuals per population and six generations by default. It is intended to verify that the application works correctly rather than assess evolutionary performance.

### Training

The following command runs a complete evolutionary experiment with 35 generations:

```bash
uv run predator-prey train results/experiment --generations 35 --seed 0 --show-diversity
```

The experiment uses the following configuration:

| Parameter | Value |
|---|---:|
| Predators in the arena | 3 |
| Prey in the arena | 1 |
| Predator population size | 50 |
| Prey population size | 50 |
| Generations | 35 |
| Scenarios per matchup | 3 |
| Maximum episode length | 300 steps |
| Parallel workers | 4 |
| Master seed | 0 |
| Static obstacles | 0 |
| External fitness | Enabled |
| Local ERC refinement | Enabled |

Training runs without a graphical interface. Fitness statistics and execution progress are displayed in the terminal.

The output directory is created automatically and must not already exist. Use a different directory for each experiment.

### Output files

After training, the output directory contains:

```text
results/experiment/
├── run.json
├── G0.json
├── G1.json
├── ...
└── G34.json
```

- `run.json`: experiment configuration and seeds.
- `G<N>.json`: generation statistics, fitness measurements and saved GP champions for both roles.

Generations are indexed starting from zero.

## 4. Visualizing Results

### Graphical replay

To visualize the champions of the first and last generations:

```bash
uv run --extra visualization predator-prey replay results/experiment 0 34
```

Multiple generation indices can be provided to compare their behavior under the same initial conditions.

Replay reconstructs the saved GP controllers and executes a new simulation episode. It does not replay a video recorded during training.

A different initial scenario can be selected using:

```bash
uv run --extra visualization predator-prey replay results/experiment 0 34 --seed 42
```

### Replay controls

| Key | Action |
|---|---|
| Space | Play or pause |
| Left arrow | Previous simulation step |
| Right arrow | Next simulation step |
| Up arrow | Increase playback speed |
| Down arrow | Decrease playback speed |
| R | Restart the episode |
| T | Toggle recent agent trajectories |
| Esc | Close the current replay |

The viewer starts paused. When multiple generations are selected, closing the current replay opens the next one.

## 5. Evaluating Results

### External fitness

Evaluate all saved generation champions against three fixed benchmark controllers: Random, Simple Heuristic and Advanced Heuristic.

```bash
uv run predator-prey evaluate results/experiment
```

External evaluation provides a fixed reference for comparing controllers across generations, independently of their competitive fitness during training.

The results are saved in a new evaluation directory inside the experiment directory.

External fitness is computed during training by default. The `evaluate` command allows saved champions to be reassessed using different evaluation settings without modifying the original training reports.

### Cross-generational evaluation

Compare historical predator and prey champions against each other:

```bash
uv run predator-prey cross-evaluate results/experiment
```

The evaluation generates:

- `matrix.json`: numerical cross-generational fitness matrix.
- `heatmap.png`: graphical representation of the matrix.

Predator generations occupy the rows, while prey generations occupy the columns.

For longer experiments, the evaluation cost can be reduced by sampling generations:

```bash
uv run predator-prey cross-evaluate results/experiment --stride 5
```

## 6. Precomputed Examples

Two precomputed experiments are provided in the `examples/` directory, allowing the application to be explored without running a new training session.

| Example | Generations | Obstacles | Master seed |
|---|---:|---:|---:|
| `examples/without_obstacles/` | 35 | 0 | 0 |
| `examples/with_obstacles/` | 35 | 5 | 0 |

Both experiments use the same evolutionary configuration, differing only in the number of static obstacles in the environment.

### Without obstacles

```bash
uv run --extra visualization predator-prey replay examples/without_obstacles 0 10 20 34
```

### With obstacles

```bash
uv run --extra visualization predator-prey replay examples/with_obstacles 0 10 20 34
```

### External evaluation

```bash
uv run predator-prey evaluate examples/without_obstacles
uv run predator-prey evaluate examples/with_obstacles
```

### Cross-generational evaluation

```bash
uv run predator-prey cross-evaluate examples/without_obstacles
uv run predator-prey cross-evaluate examples/with_obstacles
```

The original training configuration and generation reports are available inside each example directory.

---

## 7. Project Structure

```text
asymmetric-predator-prey/
├── predator_prey/
│   ├── simulation/
│   ├── gp/
│   ├── coevolution/
│   ├── evaluation/
│   ├── replay/
│   ├── fitness.py
│   ├── app01.py
│   ├── app01_reports.py
│   ├── _workers.py
│   └── __init__.py
├── examples/
├── pyproject.toml
├── uv.lock
└── README.md
```

| Component | Responsibility |
|---|---|
| `simulation/` | Arena, agents, observations, movement, controllers and episode execution. |
| `gp/` | GP representation, primitives, genetic operators, controller compilation and numerical constant optimization. |
| `coevolution/` | Population management, matchmaking, scenario generation, competitive evaluation and evolutionary orchestration. |
| `evaluation/` | Benchmark controllers, external fitness, cross-generational evaluation and heatmap generation. |
| `replay/` | Simulation trajectory recording and graphical visualization. |
| `fitness.py` | Survival-based fitness functions. |
| `app01.py` | Command line interface and application orchestration. |
| `app01_reports.py` | Serialization and restoration of experiment configurations and historical champions. |
| `_workers.py` | Shared multiprocessing infrastructure. |
| `__init__.py` | Public package interface. |
| `examples/` | Precomputed demonstration experiments. |
| `pyproject.toml` | Project metadata, dependencies and CLI entry point. |
| `uv.lock` | Locked dependency versions for reproducible installation. |

## Main Technologies

- **Python**
- **DEAP** — Genetic Programming
- **SciPy** — Numerical optimization
- **NumPy** — Numerical computation
- **Pygame** — Interactive visualization
- **Matplotlib** — Fitness heatmaps
- **uv** — Environment and dependency management
