# Hotel Booking Cancellation Prediction

## Presentation of the Project
Our project predicts whether a hotel booking will be canceled before the guests arrive. The objective of our project is to build and compare machine learning classification models that help identify high-risk bookings early and support better overbooking and revenue management.

The target variable is `is_canceled`:
* **`1`**: Booking was canceled
* **`0`**: Booking was not canceled

Since cancellations represent **37%** of bookings, we focus on **Precision, Recall, F1 score, ROC-AUC, PR-AUC, Brier score, Log Loss, and Revenue at Risk** rather than accuracy alone.

## Contributors
* **Matina Ravan** — Data Analysis, Random Forest, XGBoost
* **Arushi Arora** — Logistic Regression, Gradient Boosting
* **Alvard Harutyunyan** — KNN, CatBoost, Soft Voting

## Structure of the GitHub Repository
```text
Machine_Learning_Project/
│
├── artifacts/                         # Saved plots, metrics, and experiment artifacts
├── docs/                              # Project documentation and presentation materials
│
├── transformers.py                    # Data cleaning, feature engineering, and preprocessing pipeline
├── performance_functions.py           # Custom evaluation functions (base_classif_perf, proba_perf) & plots
│
├── final_notebook.ipynb               # Consolidated notebook
├── Alvard_nb.ipynb                    # Individual experimentation notebook
├── Matina_nb.ipynb                    # Individual experimentation notebook
├── Arushi_nb.ipynb                    # Individual experimentation notebook
│
├── hotel_bookings.csv                 # Raw dataset from Kaggle
├── hotel_cancellation_logreg.joblib   # Saved Logistic Regression baseline model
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
   git clone https://github.com/Matina34/Machine_Learning_Project/tree/main
   cd Machine_Learning_Project
   ```
2. Install the exact locked dependencies:
   ```bash
   uv sync
   ```

### Option 2: Using `pip`
1. Clone the repository:
   ```bash
   git clone https://github.com/Matina34/Machine_Learning_Project/tree/main
   cd Machine_Learning_Project
   ```
2. Create a virtual environment and install the dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   pip install catboost dill graphviz matplotlib numpy pandas scikit-learn seaborn xgboost gradio pyarrow fire jupyter ipykernel
   ```

## How to Use It
1. **Launch JupyterLab or Jupyter Notebook:**
   ```bash
   uv run jupyter lab
   # Or, if using pip: jupyter lab
   ```
2. **Open `final_notebook.ipynb`** (or explore the individual notebooks: `Alvard_nb.ipynb`, `Matina_nb.ipynb`, `Arushi_nb.ipynb`).
3. **Run all cells** (`Kernel -> Restart & Run All`) to load `hotel_bookings.csv`, run the preprocessing pipeline from `transformers.py`, train the models, and generate all evaluation metrics and plots via `performance_functions.py`.
