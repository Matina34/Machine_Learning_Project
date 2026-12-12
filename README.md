# Hotel Booking Cancellation Prediction

## Presentation of the Project
Our project predicts whether a hotel booking will be canceled before the guests arrive, using the [Hotel Booking Demand dataset](https://kaggle.com). The objective of our project is to build and compare machine learning classification models that help identify high-risk bookings early and support better overbooking and revenue management.

The target variable is `is_canceled`:
* **`1`**: Booking was canceled
* **`0`**: Booking was not canceled

Since cancellations represent **37%** of bookings, we focus on **Precision, Recall, F1 score, ROC-AUC, PR-AUC, Brier score, Log Loss, and Revenue at Risk** rather than accuracy alone.

## Contributors
* **Matina Ravan** — Data Analysis, Random Forest, XGBoost
* **Arushi Arora** — Logistic Regression, Gradient Boosting, Demo
* **Alvard Harutyunyan** — k-Nearest Neighbors, CatBoost, Soft Voting

## Structure of the GitHub Repository
Instead of splitting the workflow into separate training, splitting, and evaluation scripts, the entire end-to-end modeling pipeline (data preprocessing, chronological train/validation/test splitting, model training, hyperparameter tuning, and evaluation) is consolidated inside `notebooks/final_notebook.ipynb`.

```text
Machine_Learning_Project/
│
├── artifacts/                         # Saved baseline models and experiment settings (gb_model, lr_model, settings)
├── docs/                              # Project documentation (overview.md, data preprocessing.md, training.md, evaluation.md)
├── individual_notebooks/              # Individual experimentation notebooks (Alvard_nb, Arushi_nb, Matina_nb)
├── notebooks/
│   ├── final_notebook.ipynb           # Consolidated end-to-end notebook (preprocessing, split, training, evaluation)
│   ├── preprocess.ipynb               # Data preprocessing exploration notebook
│   └── split-train-eval.ipynb         # Train/validation/test splitting and evaluation notebook
├── src/                               # Source modules (preprocessing, evaluation metrics, and Gradio demo app)
│
├── config.yaml                        # Configuration paths for the demo app (data_path and model_path)
├── hotel_banner.jpg                   # Banner image for documentation / demo interface
├── hotel_bookings.csv                 # Raw dataset from Kaggle
├── hotel_cancellation_logreg.joblib   # Saved Logistic Regression baseline model
├── model.pkl                          # Saved final model (Tuned CatBoost) for the demo app
├── test_data.csv                      # Held-out test dataset used by the demo app
│
├── pyproject.toml                     # Project configuration and Python dependencies
├── uv.lock                            # Locked dependency versions for reproducible environments
├── .python-version                    # Pinned Python version
├── .pre-commit-config.yaml            # Code quality and formatting hooks
└── README.md                          # Project overview and usage instructions
```

## Installation Setup

### Option 1: Using `uv` (Recommended — uses `uv.lock`)
1. Clone the repository:
   ```bash
   git clone https://github.com/Matina34/Machine_Learning_Project.git
   cd Machine_Learning_Project
   ```
2. Install the exact locked dependencies:
   ```bash
   uv sync
   ```

### Option 2: Using `pip`
1. Clone the repository:
   ```bash
   git clone https://github.com/Matina34/Machine_Learning_Project.git
   cd Machine_Learning_Project
   ```
2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   pip install catboost dill graphviz matplotlib numpy pandas scikit-learn seaborn xgboost gradio pyarrow fire jupyter ipykernel pyyaml
   ```

## How to Use It

### 1. Open the Public Interactive Demo
* Access the live Gradio web interface directly in your browser without running any code locally:
  **[https://2babbdc064eb736095.gradio.live/](https://2babbdc064eb736095.gradio.live/)**

### 2. Run the Consolidated Notebook
1. Launch JupyterLab or Jupyter Notebook:
   ```bash
   uv run jupyter lab
   # Or, if using pip: jupyter lab
   ```
2. Open **`notebooks/final_notebook.ipynb`** (or explore the individual notebooks inside `individual_notebooks/`).
3. Run all cells (`Kernel -> Restart & Run All`) to load `hotel_bookings.csv`, run the preprocessing pipeline, train and evaluate all candidate models, and export `model.pkl` and `test_data.csv`.
