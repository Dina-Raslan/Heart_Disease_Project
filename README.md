# ❤️ Heart Disease Prediction Project

## 📌 Overview
This project aims to build machine learning models for predicting **heart disease severity** using the **UCI Heart Disease dataset**.  
The prediction target (`num`) has **5 classes (0–4)**:
- **0** → No heart disease  
- **1–4** → Different levels of heart disease severity  

The project includes **data preprocessing, dimensionality reduction, feature selection, supervised and unsupervised learning, hyperparameter tuning, and deployment** via a Streamlit web application.

---

## ⚙️ Project Workflow

### 1. Data Preprocessing & Cleaning
- Loaded dataset using `ucimlrepo`.
- Handled missing values (`ca` imputed with mean, `thal` with mode).
- Encoded categorical features using `get_dummies`.
- Scaled numerical features using **MinMaxScaler**.
- Performed EDA (histograms, correlation heatmap, boxplots).

### 2. Dimensionality Reduction (PCA)
- Applied PCA to reduce dimensionality.
- Selected the optimal number of components covering **95% variance**.
- Visualized cumulative variance and PCA scatter plots.

### 3. Feature Selection
- Random Forest feature importance.
- Recursive Feature Elimination (RFE).
- Chi-Square test.
- Selected top 10 features and created a reduced dataset.

### 4. Supervised Learning
- Trained **Logistic Regression, Decision Tree, Random Forest, and SVM**.
- Evaluated using **Accuracy, Precision, Recall, F1-Score, and Multiclass AUC**.
- Plotted ROC curves.
- Saved evaluation metrics.

### 5. Unsupervised Learning
- Applied **K-Means clustering** with the elbow method.
- Applied **Hierarchical clustering** with dendrograms.
- Compared results using Silhouette Score.

### 6. Hyperparameter Tuning
- Used **GridSearchCV** and **RandomizedSearchCV**.
- Tuned Logistic Regression, Decision Tree, Random Forest, and SVM.
- Selected the best-performing model.

### 7. Model Export & Deployment
- Exported the best model as `final_model.pkl`.
- Built a **Streamlit app (`app.py`)** where users can input patient data and get predictions (Class 0–4).

---

## 🚧 Challenges Faced

1. **Multiclass Classification Performance**  
   - When treating the problem as **multiclass (0–4)**, the models struggled to achieve high accuracy (~0.5).  
   - This is mainly due to the dataset being **small** (303 samples) and **imbalanced** (Class 0 has far more samples than Classes 1–4).  
   - Metrics like Precision, Recall, and F1 were lower in multiclass settings.

2. **Binary vs. Multiclass Results**  
   - When reframing the target into **binary classification (0 = no disease, 1 = presence of disease)**, models achieved **significantly better accuracy (~0.8+)**.  
   - However, the project requirement was to use **multiclass classification (0–4)**, so the reported results reflect that.

3. **Chi-Square Feature Selection**  
   - Required all features to be non-negative.  
   - This was solved by using **MinMaxScaler** instead of StandardScaler.

4. **ROC Curve for Multiclass**  
   - Needed to use `label_binarize` and `roc_auc_score(..., multi_class="ovr")` to correctly compute multiclass ROC AUC.

5. **AgglomerativeClustering Parameter Update**  
   - The latest version of `scikit-learn` uses `metric` instead of the deprecated `affinity`.  
   - Fixed by replacing `affinity="euclidean"` with `metric="euclidean"`.

---

## 📊 Key Results

- **Binary Classification (0 vs. 1–4)**  
  - Accuracy: ~0.82  
  - Precision, Recall, and F1 also much higher.  

- **Multiclass Classification (0–4)**  
  - Accuracy: ~0.5  
  - AUC remained high (~0.8), but Precision/Recall/F1 were weaker.  
  - This shows that while models can distinguish between “disease” and “no disease”, they struggle to separate disease severity levels.

---

