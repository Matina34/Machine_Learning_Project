# Hotel Booking Cancellation Prediction

## Presentation of the Project
Our project predicts whether a hotel booking will be canceled before the guests arrive, using the [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). The objective of our project is to build and compare machine learning classification models that help identify high-risk bookings early and support better overbooking and revenue management.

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
│   ├── preprocess.ipynb               # Data exploration and preprocessing notebook
│   └── split-train-eval.ipynb         # Chronological train/validation/test split
├── src/
│   ├── preprocess.py                  # Data cleaning and feature engineering (data_analysis)
│   ├── metrics.py                     # Evaluation functions (base_classif_perf, proba_perf)
│   └── app.py                         # Gradio demo app
│
├── config.yaml                        # Configuration paths for the demo app (data_path and model_path)
├── hotel_banner.jpg                   # Banner image for the demo interface
├── hotel_bookings.csv                 # Raw dataset from Kaggle
├── hotel_cancellation_logreg.joblib   # Saved Logistic Regression baseline model
├── model.pkl                          # Saved final model (calibrated tuned CatBoost) for the demo app
├── test_data.csv                      # Held-out test dataset used by the demo app
│
├── pyproject.toml                     # Project configuration and Python dependencies
├── uv.lock                            # Locked dependency versions for reproducible environments
├── .python-version                    # Pinned Python version (3.12)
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

### Option 2: Using `pip` (requires Python 3.12)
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

### 1. Run the Consolidated Notebook
1. Launch JupyterLab (or open the notebook in VS Code and select the `.venv` kernel):
   ```bash
   uv run jupyter lab
   # Or, if using pip: jupyter lab
   ```
2. Open **`notebooks/final_notebook.ipynb`** (or explore the individual notebooks inside `individual_notebooks/`).
3. Run all cells (`Kernel -> Restart & Run All`) to load `hotel_bookings.csv`, run the preprocessing pipeline, train and evaluate all candidate models, and export `model.pkl` and `test_data.csv`.

### 2. Run the Demo App
From the main project folder:
```bash
uv run python src/app.py
# Or, if using pip: python src/app.py
```
Then open **https://2babbdc064eb736095.gradio.live/** in your browser. The app loads `model.pkl` and `test_data.csv` (paths set in `config.yaml`); a trained model is already included, so the notebook does not need to be run first.