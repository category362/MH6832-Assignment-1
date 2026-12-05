# MH6832 Assignment 1: Portfolio Optimization in a Binomial Market

In this assignment, I compare value iteration (VI), policy iteration (PI), and first-visit Monte Carlo (MC) control. I use the same market, wealth grid, portfolio menu, and discount factor across all three tasks.

I keep the market model, algorithms, and presentation functions in separate modules. Each task can be launched independently from the complete project folder; it imports the shared modules it needs.

## Project structure

```text
MH6832_mysleflearn/
|-- README.md                 # Setup, reproduction commands, and reference results
|-- requirements.txt          # Pinned Python dependencies
|-- market.py                 # Market parameters, settlement, transitions, and evaluation
|-- presentation.py           # JSON output, PDF plots, and inline image display
|-- pilot.py                  # Episode-length pilot experiment
|-- task1_vi.py               # Value iteration and Figure 1
|-- task2_pi.py               # Policy iteration, Figure 2, and Table 1
|-- task3_mc.py               # First-visit MC control, Figure 3, and Table 2
|-- test_assignment.py        # Numerical and algorithm checks
|-- report_numbers.py         # Report annotations generated from task JSON records
|-- reproduce.py              # Full experiment, validation, and report pipeline
|-- report/
|   |-- report.pdf            # My two-page report
|   |-- report.tex            # Report source
|   +-- original_template.tex # The instructor's original template
+-- results/                  # Generated numerical records, figures, and table rows
```

I retain the supporting scripts for studying and checking the implementation. Python may also create `__pycache__/`; it is not part of the source code.

## Environment and setup

My reference environment is macOS arm64 with CPython 3.14.7, NumPy 2.5.3, and Matplotlib 3.11.2. I pin the Python packages in `requirements.txt`. These are my reference versions; I have not verified every operating system or Python version.

From the project directory, create an environment and install the dependencies.

macOS/Linux:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell or Command Prompt:

```text
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use `python` in the activated macOS/Linux environment. On Windows, replace `python` with `.venv\Scripts\python.exe`. In VS Code, I select the same environment with Python: Select Interpreter. Initial installation requires internet access unless compatible packages are already cached.

## Reproduce an individual task

> Quick start: reproduce any one task
>
> 1. Clone this repository, or select **Code → Download ZIP** on GitHub and extract it. Open a terminal in the folder containing `README.md` and `requirements.txt`.
> 2. On macOS or Linux, run `python3 -m venv .venv`, `. .venv/bin/activate`, and `python -m pip install -r requirements.txt`. On Windows, run `py -3 -m venv .venv`, then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
> 3. Run just the command for the task you want to check: `python task1_vi.py`, `python task2_pi.py`, or `python task3_mc.py`. On Windows, replace `python` with `.venv\Scripts\python.exe`. You do not need to run `market.py` or another task first, or install Tectonic.
> 4. Open the generated files in `results/` and compare the figure and, where applicable, the table rows with the submitted report. The table below lists the exact filenames.
>
> If no plot appears in the VS Code terminal, open the generated PDF in `results/`; inline display is optional and requires `terminal.integrated.enableImages`.

| Experiment | Command | Files generated in `results/` |
|---|---|---|
| Task 1: VI | `python task1_vi.py` | `vi.json`, `value_iteration.pdf` |
| Task 2: PI | `python task2_pi.py` | `pi.json`, `policy_iteration.pdf`, `table1.tex` |
| Task 3: MC control | `python task3_mc.py` | `mc.json`, `exploration_sensitivity.pdf`, `table2.tex` |
| Episode-length pilot | `python pilot.py` | `pilot.json` |

I do not need to run the three tasks in sequence. Task 2 recomputes VI in memory for comparison, and Task 3 computes its own PI benchmark. Neither depends on another task's saved results. All project modules must remain available in the same folder.

The scripts locate `results/` relative to their own files and create it automatically. The `.tex` files contain table rows and can be read as plain text. Running the individual tasks does not require a report compiler.

I also display each curve directly in the VS Code integrated Terminal through `presentation.py`, while retaining its saved PDF. For this display, I use Run Python File in Terminal and enable terminal image support:

```json
{
  "terminal.integrated.enableImages": true,
  "terminal.integrated.gpuAcceleration": "auto"
}
```

A new terminal may be needed after changing these settings. The Output and Debug Console panels are not image terminals. The existing `.tex` table rows are not rendered as inline table images by this version.

## Validation and report helpers

I run the numerical and algorithm checks with:

```sh
python -m unittest -v
```

These checks cover settlement and terminal rewards, transition probabilities, first-visit updates, stochastic policy evaluation, and VI/PI agreement.

After generating all three task JSON files, I can update the report annotations with:

```sh
python report_numbers.py
```

This writes `results/numbers.tex`.

For the full pipeline, I use:

```sh
python reproduce.py
```

This runs the tests, pilot, three tasks, and report annotations, then compiles `report/report.pdf`. It additionally requires Tectonic on `PATH`; my reference report build used Tectonic 0.17.0 with its default v33 TeX bundle. Initial compilation may download TeX resources. I keep this report-building dependency separate from the requirements for running the individual tasks.

## My model and algorithm settings

I use ten stocks with independent weekly returns of +10% or −8%. Their up probabilities are 0.45, 0.47, through 0.63. A invests $10 in stock 1, B invests $20 in stock 10, and C invests $2.40 in each stock. Uninvested cash earns zero interest; short sales and transaction costs are excluded.

My wealth grid is 20–30, with initial wealth 25, terminal boundaries below 20 and at or above 31, and 29 feasible state-action pairs. I calculate reward as `1 − exp(−0.05w)` using post-trade wealth before rounding down to the next budget. Money is stored in integer thousandths of a dollar for boundary comparisons. The discount factor is 0.95, and terminal continuation values are zero.

I enumerate all 1,024 joint outcomes for exact transitions. For simulation, I sample only the stocks held and run every episode to termination without a step limit.

For VI, I start from zero values and use synchronous updates with tolerance `1e-10`. For PI, I start with A everywhere, evaluate policies with `numpy.linalg.solve`, and require a residual below `1e-12`. I retain the current action within `1e-12` of the best value; required switches follow A, B, C tie order.

For MC, I initialize action values to zero and greedy actions to A. I compute returns backward, then scan the trajectory forward so each pair updates its sample mean only at its first visit. I improve visited states after the episode; the new policy takes effect in the next episode.

| MC rule | Training seed | Training episodes | Independent test seed |
|---|---:|---:|---|
| Exploring starts | 683201 | 50,000 | 683211 |
| ε = 0.05 | 683202 | 50,000 | 683212 |
| ε = 0.20 | 683203 | 50,000 | Exact evaluation only |

Exploring starts samples uniformly from all 29 feasible pairs. Fixed-ε runs start at wealth 25 and explore uniformly among feasible actions, including the greedy action. I evaluate frozen policies exactly at 100, 500, 2,000, 10,000, and 50,000 episodes, retaining exploration for fixed-ε policies. For Table 2, I use 20,000 fresh episodes per tested final policy.

## My reference results

Policy arrays follow wealth 20–30 and encode A, B, C as 0, 1, 2.

| Check | Result |
|---|---|
| VI updates / PI improvements | 348 / 3 |
| VI and PI optimal policy | `B A B B C C C C C C C` |
| VI at wealth 25 | Value `12.180709089`; action C |
| PI at wealth 25 | Value `12.180709090`; action C |
| Maximum VI–PI value difference | Approximately `1.4623e-9` |
| Final MC value gaps at wealth 25 | ES: `0.021`; ε = 0.05: `0.253`; ε = 0.20: `0.997` |

All three final MC greedy policies agree and differ from PI only at wealth 23, where they select A instead of B. Fixed-ε values include continued exploration. I use one training seed per rule, so these results describe these particular runs.

My pilot uses seed 6832, 2,000 episodes per rule, and initial wealth 25. C falls back to A when unaffordable.

| Episode length in weeks | A | B | C with fallback | Uniform feasible action |
|---|---:|---:|---:|---:|
| Mean | 32.400 | 7.609 | 45.535 | 19.704 |
| 95th percentile | 80 | 19 | 122 | 50 |

For a clean reproduction, I use a fresh environment and an empty `results/` directory. I compare policies, exit counts, simulated weeks, and numerical tolerances. Different linear algebra libraries and font backends may affect trailing digits or PDF bytes. `mc.json` retains checkpoint policies, exact values and gaps, final action-value estimates, visit counts, and raw test statistics for checking the figures and tables.

## Acknowledgements

I did not use other students' code or work. I used OpenAI Codex to assist with model design, implementation, verification, and documentation.
