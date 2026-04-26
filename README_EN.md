# Bayesian Causal Root Cause Tracer for QC Anomalies

A CLI tool that uses Bayesian networks to perform root cause tracing for healthcare quality control (QC) indicator anomalies such as infection rates.

## Project Overview

When QC indicators show anomalies (e.g., a spike in infection rates), this tool takes historical QC indicator data as input and outputs a ranked list of posterior probabilities for each root cause given the observed anomaly pattern (HTML causal graph + CSV list), telling the QC department "what is most likely the cause."

## Core Features

- **Causal DAG Modeling**: Define causal graph structure from root cause nodes → intermediate variables → observed indicators based on medical QC domain knowledge
- **Conditional Probability Learning**: Build Bayesian network Conditional Probability Tables (CPD) from historical data
- **Bayesian Inference Engine**: Given anomalous observations, compute posterior probabilities for each root cause
- **HTML Causal Graph Visualization**: Highlight root cause nodes with high posterior probabilities, annotate edge weights
- **CLI Tool**: One command to complete the full workflow from data to report

## Tech Stack

- Python 3.10+
- pgmpy (Bayesian network modeling and inference)
- pandas / numpy (data processing)
- matplotlib / networkx (visualization)
- Flask (optional API service)

## Installation

```bash
# Clone the project
git clone <repository-url>
cd qc-bayesian-root-causer

# Install dependencies
pip install -r requirements.txt
```

## Data Format

### CSV Data File

Historical QC indicator data file, supporting CSV/Excel/JSON format. Data file should contain:

| Column | Type | Description |
|--------|------|-------------|
| date | string | Time identifier (year-month, e.g., 2024-01) |
| department | string | Department name |
| [indicator column 1-N] | numeric/categorical | QC indicator values |

**Numeric Indicator Processing**: The tool automatically discretizes continuous values into a finite number of states (LOW/MED/HIGH or custom).

**Example CSV Content**:

```csv
date,department,hand_hygiene_rate,device_usage_rate,cross_infection_rate,device_related_infection_rate,infection_rate
2024-01,ICU,0.65,0.82,0.035,0.025,0.045
2024-01,Surgery,0.72,0.75,0.018,0.012,0.028
2024-02,ICU,0.68,0.85,0.038,0.028,0.048
2024-02,Surgery,0.70,0.78,0.020,0.015,0.030
```

**Discretization Rules** (applied automatically):
- Numeric indicators are divided into three tiers based on percentiles: LOW (<33rd percentile), MED (33rd-66th percentile), HIGH (>66th percentile)
- Binary indicators are divided into: NORMAL/HIGH or LOW/NORMAL

### DAG Configuration File (YAML)

DAG definition contains three elements: **node definitions**, **edge definitions**, and **node metadata**.

```yaml
# Node definitions
nodes:
  # Root cause nodes: traceable source factors
  - name: hand_hygiene_rate
    type: root
    states: [LOW, MED, HIGH]
    description: Hand hygiene compliance rate of medical staff

  - name: device_usage_rate
    type: root
    states: [LOW, MED, HIGH]
    description: Invasive device usage rate

  # Intermediate variables: intermediate steps from root cause to observation
  - name: cross_infection_rate
    type: intermediate
    states: [LOW, MED, HIGH]
    description: Cross-infection rate

  - name: device_related_infection_rate
    type: intermediate
    states: [LOW, MED, HIGH]
    description: Device-related infection rate

  # Observed nodes: actually observable QC indicators (trigger points for anomaly alerts)
  - name: infection_rate
    type: observed
    states: [NORMAL, HIGH]
    description: Healthcare-associated infection rate

# Causal edge definitions (from: cause, to: effect)
edges:
  - from: hand_hygiene_rate
    to: cross_infection_rate
  - from: cross_infection_rate
    to: infection_rate
  - from: device_usage_rate
    to: device_related_infection_rate
  - from: device_related_infection_rate
    to: infection_rate
```

**Node Type Description**:

| Type | Description | Can Be Traced as Root Cause |
|------|-------------|------------------------------|
| root | Root cause node, starting point of trace | ✓ (output with highest posterior probability) |
| intermediate | Intermediate variable, transmission node on the path | ✗ (not output) |
| observed | Observed indicator, source of anomaly signal | ✗ (used as evidence input) |

**Node States Description**: Define mutually exclusive states for each node, 2-5 states per node.

## CLI Usage Details

### Complete Parameter List

```bash
python -m src.main [parameters]
```

**Required Parameters**:

| Parameter | Short | Description |
|-----------|-------|-------------|
| --data | -d | QC indicator data file path (CSV/Excel/JSON) |
| --output-dir | -o | Output directory path |

**DAG Configuration (choose one)**:

| Parameter | Short | Description |
|-----------|-------|-------------|
| --dag-config | -c | DAG YAML configuration file path |
| --template | -t | Use preset template (infection/surgery/transfusion/drug_reaction) |

**Anomaly Configuration**:

| Parameter | Short | Description |
|-----------|-------|-------------|
| --anomaly | -a | Anomaly node configuration, format: `node:state` (comma-separated for multiple) |
| --auto-anomaly | | Automatically detect anomaly nodes from data |

**Inference Options**:

| Parameter | Description | Default |
|-----------|-------------|---------|
| --algorithm | Inference algorithm (variable_elimination/belief_propagation/mcmc) | variable_elimination |
| --cpd-method | CPD construction method | discrete |

**Interaction and Output**:

| Parameter | Short | Description |
|-----------|-------|-------------|
| --interactive | -i | Interactive mode, supports what-if analysis |
| --verbose | -v | Show detailed logs |
| --batch | | Batch inference mode |
| --department-column | | Department column name in data (for batch mode) |

### Usage Examples

**Basic Usage (single inference)**:

```bash
python -m src.main \
  --data data/infection_synthetic.csv \
  --dag-config data/example_dag_infection.yaml \
  --anomaly infection_rate:HIGH \
  --output-dir output
```

**Using Preset Template**:

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --output-dir output
```

**Multi-node Anomaly (comma-separated)**:

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH,cross_infection_rate:HIGH \
  --output-dir output
```

**Automatic Anomaly Detection**:

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --auto-anomaly \
  --output-dir output
```

**Interactive What-If Analysis**:

```bash
python -m src.main \
  --interactive \
  --template infection \
  --data data/infection_synthetic.csv \
  --output-dir output
```

In interactive mode, you can input anomaly values for each node step by step and observe posterior probability changes in real time.

**Batch Multi-Department Inference**:

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --batch \
  --department-column department \
  --output-dir output_batch
```

**Specify Inference Algorithm**:

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --algorithm belief_propagation \
  --output-dir output
```

## Output Interpretation

### Output File List

After inference completes, the output directory contains:

| File | Description |
|------|-------------|
| `root_causes.csv` | Root cause ranking detail table |
| `*_dag.html` | Causal graph visualization (HTML) |
| `inference_summary.json` | Inference summary (JSON format) |

### CSV Output Field Description

`root_causes.csv` contains the following columns:

| Column | Description |
|--------|-------------|
| rank | Root cause ranking (1 = most likely) |
| node_id | Root cause node ID |
| description | Node description in Chinese |
| most_likely_state | Most likely state (LOW/MED/HIGH, etc.) |
| probability | Posterior probability (0-1) |
| probability_pct | Posterior probability (percentage) |
| explanation | Structured explanation text |

**Example CSV Content**:

```csv
rank,node_id,description,most_likely_state,probability,probability_pct,explanation
1,hand_hygiene_rate,Hand hygiene compliance rate,HIGH,0.452,45.2%,Abnormally high hand hygiene compliance may lead to increased cross-infection rates
2,device_usage_rate,Invasive device usage rate,MED,0.312,31.2%,Device usage at medium level, relatively smaller impact
3,staff_training_rate,Staff training completion rate,LOW,0.156,15.6%,Insufficient training may indirectly affect hand hygiene compliance
```

### HTML Causal Graph Interpretation

Open `xxx_dag.html` in a browser:

- **Node Color**: Root cause nodes are colored by posterior probability (red = high, yellow = medium, green = low)
- **Node Size**: Observed nodes are enlarged by anomaly degree
- **Edge Weight**: Thickness of causal edges represents the contribution of that path
- **Legend**: Color-to-probability reference table displayed in the upper right corner

### Inference Result Confidence

Confidence assessment of posterior probabilities:

| Confidence Interval | Interpretation |
|---------------------|----------------|
| >80% | High confidence: recommend priority investigation |
| 50%-80% | Medium confidence: needs confirmation with other clues |
| <50% | Low confidence: recommend obtaining more data |

## Project Structure

```
qc-bayesian-root-causer/
├── data/               # Sample data and DAG configurations
│   ├── example_dag_infection.yaml  # Infection DAG configuration
│   ├── example_dag_surgery.yaml   # Surgery DAG configuration
│   ├── infection_synthetic.csv     # Synthetic infection data
│   └── surgery_synthetic.csv      # Synthetic surgery data
├── src/                # Source code
│   ├── main.py         # CLI entry point (argparse)
│   ├── cli.py          # CLI interactive interface class
│   ├── data_loader.py  # Data loading (CSV/Excel/JSON)
│   ├── dag_model.py    # Causal DAG modeling (based on networkx)
│   ├── cpd_builder.py  # Conditional probability table construction
│   ├── inference_engine.py  # Bayesian inference (pgmpy)
│   ├── root_cause_ranker.py # Root cause ranking and explanation
│   ├── visualizer.py   # HTML causal graph visualization
│   └── report_generator.py  # Report generation (CSV/HTML)
├── templates/          # HTML template files
├── tests/              # Unit tests
├── scripts/            # Run scripts and examples
├── README.md
└── requirements.txt
```

## Use Cases

- **Healthcare-associated Infection Root Cause Tracing**: When infection rates are abnormal, trace whether it's hand hygiene,设备, or other causes
- **Surgical Complication Analysis**: Analyze potential root causes of surgical complications
- **Blood Transfusion Reaction Investigation**: Trace possible causes of transfusion reactions
- **Adverse Drug Reaction Analysis**: Analyze causal chains of ADR reports
- **QC Indicator Anomaly Alerting**: Root cause localization when multiple indicators show joint anomalies

## FAQ

**Q: Does the data format need to strictly follow the example?**
A: Not necessarily. As long as it contains date and department columns (if doing batch analysis), other indicator column names can be customized; just reference the corresponding column names in the DAG configuration.

**Q: How to determine the number of states for a node?**
A: It is recommended that root cause nodes have 2-3 states (LOW/HIGH or LOW/MED/HIGH); too many states increase inference complexity.

**Q: How to apply inference results?**
A: Root causes with the highest posterior probability should be investigated first, but final confirmation still requires manual on-site verification.

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
