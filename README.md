# Wine Dataset – MLflow Experiments

Exploring **MLflow** for managing and tracking machine learning experiments using the Wine dataset. The primary objective is to understand experiment management, parameter logging, metric tracking, and model artifact management through MLflow.

## 🎯 Project Objectives

- Understand MLflow experiment tracking and its workflow.
- Log model hyperparameters and evaluation metrics.
- Compare multiple experimental runs.
- Track and organize experiment results.
- Store model artifacts using MLflow.
- Explore the MLflow Tracking UI for experiment visualization.

## 🛠️ Tech Stack

- **Language:** Python
- **Dataset:** Wine Dataset (Scikit-learn)
- **ML Library:** Scikit-learn
- **Experiment Tracking:** MLflow
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

## 🧪 Experimentation Workflow

1. Load and prepare the Wine dataset.
2. Initialize an MLflow experiment.
3. Configure experiment parameters.
4. Execute multiple experimental runs.
5. Log parameters, metrics, and artifacts.
6. Compare runs using the MLflow UI.
7. Analyze experiment results.

## 📂 Project Structure

```text
wine-dataset-mlflow-experiments/
│
├── mlruns/              # MLflow tracking data
├── notebooks/           # Experimentation notebooks
├── src/                 # Experiment scripts
├── requirements.txt     # Project dependencies
└── README.md
```

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone <repository-url>
cd wine-dataset-mlflow-experiments
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch MLflow UI

```bash
mlflow ui
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## 📊 Key Learning Outcomes

- MLflow experiment and run management
- Parameter and metric logging
- Artifact tracking
- Experiment comparison
- Understanding reproducibility in ML workflows

## 🚀 Project Focus

This project emphasizes **experiment tracking and management with MLflow**, demonstrating how machine learning experiments can be systematically recorded, monitored, and compared.

---

*Learning and exploring MLOps through hands-on experimentation.*
