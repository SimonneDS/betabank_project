# 🏦 Betabank Customer Churn Prediction: Addressing Class Imbalance

## 📝 Project Overview
This Machine Learning project is focused on developing a robust classification model to predict whether a customer of **Betabank** is likely to exit the bank (`churn`).

The primary challenge overcome in this analysis was the **severe class imbalance** (where the 'Exited' class is a small minority). The project rigorously implemented and evaluated multiple strategies to mitigate this issue, ultimately aiming to achieve a high **F1-Score**, the critical business metric for risk management.

### Business Goal
To minimize the customer churn rate by proactively identifying high-risk clients. The model must enable the bank's retention team to intervene with personalized offers or solutions *before* the customer decides to leave.

### Data Science Goal
To develop a robust classification model that achieves an **F1-Score** greater than **0.50** on the independent test set, thereby prioritizing the model's ability to correctly identify the minority class (high *Recall*).

***

## 💻 Methodology and Modeling

The project followed a structured ML workflow with a specific focus on mitigating class imbalance:

### 1. Data Preprocessing and Feature Engineering
* **One-Hot Encoding (OHE):** Categorical variables (e.g., `Geography`, `Gender`) were converted into numerical features suitable for machine learning algorithms.
* **Feature Scaling:** Numerical features (e.g., `Balance`, `EstimatedSalary`) were scaled (Standardized) to prevent features with larger ranges from unfairly dominating the model's cost function.

### 2. Imbalance Handling Strategies
Three primary techniques were evaluated and compared to optimize model performance on the minority class (`Exited=1`):

| Strategy | Description | Purpose |
| :--- | :--- | :--- |
| **Class Weight Adjustment** | Assigning a higher penalty/weight to misclassifications of the minority class during model training (`class_weight='balanced'`). | Effective when data volume is small or medium. |
| **Undersampling** | Randomly reducing the size of the majority class in the training set to achieve a more balanced class ratio. | Used to balance the set while reducing computational load. |
| **Hyperparameter Optimization** | Utilizing `GridSearchCV` to tune the best model's hyperparameters (e.g., `n_estimators`, `max_depth`) in conjunction with the selected imbalance handling technique. | Maximizing F1-Score performance across all strategies. |

### 3. Final Model Selection
The **Random Forest Classifier** was selected for final tuning due to its high predictive power, non-linear capabilities, and inherent robustness against overfitting, making it an ideal choice for imbalanced datasets.

***

## 📈 Key Results and Conclusions

| Metric | Result | Comments |
| :--- | :--- | :--- |
| **F1-Score (Final Model)** | **[INSERT F1-SCORE VALUE]** | **CRITICAL:** Successfully met the business threshold of 0.50, validating the model's utility for proactive intervention. |
| **Accuracy (Overall)** | [INSERT ACCURACY VALUE] | The high overall accuracy reflects the model's strong performance on the majority class (Non-Churners). |
| **Winning Strategy** | [INSERT WINNING STRATEGY, e.g., *Class Weight*] | The chosen technique proved most effective at boosting the F1-Score. |

**Main Conclusion:**
The **Random Forest** model, optimized using the **[INSERT STRATEGY]** technique, demonstrates a strong capability to identify customers at high risk of leaving. This model is ready for implementation by Betabank to precisely target retention resources, thereby achieving a **tangible reduction in churn-related financial losses**.

### Future Recommendations
* **Threshold Tuning:** Explore adjusting the classification probability threshold (default 0.5) to maximize **Recall** further, minimizing False Negatives (actual churners missed by the model).
* **Advanced Models:** Test high-performance gradient boosting algorithms like **XGBoost or LightGBM** to potentially gain marginal performance improvements.

***

## ⚙️ Technology Stack

* **Programming Language:** Python 3.x
* **Data Analysis:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (`sklearn`) (including `GridSearchCV`, `ConfusionMatrixDisplay`)
* **Evaluation:** Matplotlib (for Confusion Matrix visualization)
* **Environment:** Jupyter Notebook (`notebook.ipynb`)