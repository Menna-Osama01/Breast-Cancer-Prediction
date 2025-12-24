# Breast Cancer Prediction using Neural Networks (TensorFlow)

## Project Overview

This project implements a neural network to predict **Breast Cancer** diagnosis (Benign or Malignant) based on the **Breast Cancer Wisconsin (Diagnostic) dataset**.  

The project includes:  

- **Data preprocessing** (handling missing columns, encoding labels, scaling features)  
- **Exploratory data analysis** (feature distributions and correlation)  
- **Neural network implementation using TensorFlow/Keras**  
- **Model training with regularization, dropout, and early stopping**  
- **Evaluation metrics** (accuracy, confusion matrix, precision, recall, F1-score)  
- **Visualization of training curves and model performance**  

---

## Dataset

- **Name:** Breast Cancer Wisconsin (Diagnostic) Dataset  
- **Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)  
- **Features:** 30 numeric features (mean, standard error, worst)  
- **Target:** `diagnosis` → Benign (`B`) or Malignant (`M`)  

---

## Features / Columns

- radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, …  
- The dataset also contains `id` and `Unnamed: 32`, which were dropped during preprocessing.  

---

## Project Structure


---

## Implementation Steps

### 1. Data Preprocessing
- Drop irrelevant columns (`id`, `Unnamed: 32`)  
- Encode target labels: `M → 1`, `B → 0`  
- Split dataset into training (80%) and testing (20%)  
- Standardize features using `StandardScaler`  

### 2. Exploratory Data Analysis
- Plot histograms for all 30 features  
- Plot feature correlation heatmap  

### 3. Neural Network Model
- Input layer → 30 features  
- Hidden layers → Dense layers with **ReLU** activation  
- Output layer → Dense with **Sigmoid** activation (binary classification)  
- **Regularization:** L2 + Dropout to prevent overfitting  
- **Optimizer:** Adam  
- **Loss Function:** Binary cross-entropy  
- **Early stopping:** Monitor validation loss to stop training early  

### 4. Training
- Train the model for 300 epochs (with early stopping)  
- Batch size = 32  
- Validation split = 0.1  

### 5. Evaluation
- Metrics: Accuracy, Precision, Recall, F1-score  
- Confusion matrix heatmap  
- Training & validation curves for loss and accuracy  

---

## Results

- **Test Accuracy:** 98.2%  
- **Confusion Matrix:**  


- **Classification Report:**  
  - Class 0 (Benign): Precision=0.99, Recall=0.99, F1-score=0.99  
  - Class 1 (Malignant): Precision=0.98, Recall=0.98, F1-score=0.98  

- Visualizations include:
  - Training & validation loss curve  
  - Training & validation accuracy curve  
  - Confusion matrix heatmap  
  - Feature correlation heatmap  

---

## How to Run

1. Clone the repository:  
```bash
git clone <repository_url>

2. Install required packages:
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow

3. Run the script:
python breast_cancer_tf.py
