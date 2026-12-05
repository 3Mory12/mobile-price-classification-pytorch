# 📱 Mobile Price Classification with PyTorch

An end-to-end deep learning project that predicts the **price range** of a mobile phone (4 classes) from its hardware specifications, using a fully connected neural network built with **PyTorch**.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-EE4C2C)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

Given 20 features describing a phone (RAM, battery power, screen resolution, memory, camera, connectivity, etc.), the model classifies the device into one of four price categories:

| Label | Price Range |
|:-----:|-------------|
| 0 | Cheap |
| 1 | Medium |
| 2 | Expensive |
| 3 | Very Expensive |

## 📂 Dataset

- **File:** `mobiles.csv`
- **Samples:** 2,000 phones
- **Features:** 20 (numeric and binary)
- **Target:** `price_range` (0–3)
- **Class balance:** perfectly balanced, 500 samples per class

Main features include `battery_power`, `ram`, `int_memory`, `px_height`, `px_width`, `mobile_wt`, `n_cores`, `fc`, `pc`, `talk_time`, `sc_h`, `sc_w`, plus binary features such as `blue`, `dual_sim`, `four_g`, `three_g`, `touch_screen`, and `wifi`.

> The dataset is not included in this repository. Place `mobiles.csv` inside a `data/` folder and update the path in the notebook:
> ```python
> df = pd.read_csv("data/mobiles.csv")
> ```

## 🔍 Workflow

1. **Exploratory Data Analysis**
   - Data types, missing values, summary statistics
   - Feature histograms and target distribution
   - Box plots (RAM, battery power, pixel resolution vs. price)
   - Count plots for binary features
   - Correlation heatmap (RAM is the strongest predictor of price)
2. **Preprocessing**
   - Stratified split: **80% train / 10% validation / 10% test**
   - `StandardScaler` fitted on the training set only (no data leakage)
   - Conversion to PyTorch tensors, `TensorDataset`, and `DataLoader` (batch size 32)
3. **Modeling**
   - Fully connected network with Batch Normalization and Dropout
   - Training with Adam, learning-rate scheduling, and early stopping
   - Best checkpoint saved as `best_model.pth`
4. **Evaluation**
   - Confusion matrix and classification report on the test set
   - Comparison against a Random Forest baseline

## 🧠 Model Architecture

```
Input (20)
  → Linear(128) → BatchNorm → ReLU → Dropout(0.3)
  → Linear(64)  → BatchNorm → ReLU → Dropout(0.2)
  → Linear(32)  → ReLU
  → Linear(4)   (class logits)
```

| Setting | Value |
|---------|-------|
| Loss | CrossEntropyLoss |
| Optimizer | Adam (lr = 0.001, weight decay = 1e-4) |
| Scheduler | ReduceLROnPlateau (patience = 10, factor = 0.5) |
| Max epochs | 100 |
| Early stopping | Patience 20 on validation accuracy |
| Batch size | 32 |

## 📊 Results

| Model | Test Accuracy |
|-------|:-------------:|
| **PyTorch Neural Network** | **92%** |
| Random Forest (200 trees) | 87.5% |

Classification report for the neural network (test set, 200 samples):

| Class | Precision | Recall | F1-score |
|-------|:---------:|:------:|:--------:|
| Cheap (0) | 0.96 | 0.94 | 0.95 |
| Medium (1) | 0.83 | 0.96 | 0.89 |
| Expensive (2) | 1.00 | 0.78 | 0.88 |
| Very Expensive (3) | 0.93 | 1.00 | 0.96 |
| **Macro avg** | **0.93** | **0.92** | **0.92** |

The model performs best on the extreme classes (Cheap and Very Expensive) and makes most of its mistakes between neighboring price ranges.

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install torch pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Add the dataset
Put `mobiles.csv` in the `data/` folder and update the file path in the notebook.

### 4. Run the notebook
```bash
jupyter notebook Mobiles__PyTorch_Task_.ipynb
```

## 📁 Project Structure

```
├── Mobiles__PyTorch_Task_.ipynb   # Main notebook
├── data/
│   └── mobiles.csv                # Dataset (add manually)
├── best_model.pth                 # Saved best model (generated after training)
└── README.md
```

## 🔮 Future Improvements

- Hyperparameter tuning (layers, learning rate, dropout)
- K-fold cross-validation for more robust estimates
- Feature importance and feature selection analysis
- Comparing with other models (XGBoost, SVM)
- Exporting the model for deployment (for example, a Gradio or Streamlit app)

## 🛠️ Tech Stack

Python · PyTorch · scikit-learn · pandas · NumPy · Matplotlib · Seaborn

## 📄 License

This project is licensed under the MIT License. Feel free to use and adapt it.
