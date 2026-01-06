Loan Default Prediction using Machine Learning
📌 Project Overview
This project focuses on predicting loan default risk using supervised machine learning techniques.
The goal is not only to maximize accuracy but also to identify high-risk borrowers, which is critical in real-world financial systems.
Two models were implemented and compared:
Logistic Regression



Random Forest



Special emphasis was placed on handling class imbalance and choosing appropriate evaluation metrics beyond accuracy.
A basic implementation of logistic regression using Numpy is also included as main\_sigmoid.py

Dataset Description
Dataset: Loan\_default.csv



Target variable: Default



0 → No Default



1 → Default



Dataset characteristics:



Highly imbalanced



Majority of customers do not default



Features include:



Age, Income, LoanAmount



CreditScore, InterestRate, LoanTerm



Debt-to-Income Ratio (DTIRatio)



Mortgage, Dependents, Co-Signer status



Categorical Yes/No features were encoded into binary values.

🛠 Data Preprocessing
Steps applied:
Binary encoding (Yes → 1, No → 0)



Removal of weak categorical features:



Education



MaritalStatus



EmploymentType



LoanPurpose



Selection of numeric features only



Feature scaling using StandardScaler (applied only to Logistic Regression)



Train-test split:



70% training



30% testing



Fixed random\_state for reproducibility



Models Implemented
Logistic Regression
Linear classification model



Requires feature scaling



Strong baseline model



Performs well when data is nearly linearly separable



Random Forest
Ensemble learning model



Combines multiple decision trees



Handles non-linear feature interactions



Robust to noisy and weakly correlated features



No feature scaling required



📈 Evaluation Metrics
Due to class imbalance, accuracy alone is misleading.
The following metrics were considered:
Accuracy
Confusion Matrix
Recall (Default = 1)
Precision



🔍 Key Observations
Logistic Regression
Achieved high accuracy



Predicted most samples as non-default



Failed to detect defaulters



Very low recall for Default class (~2.7%)



Random Forest
Lower accuracy due to more positive predictions



Much higher recall for Default class (~60%)



Detected a significantly larger number of defaulters



Better suited for real-world loan risk prediction



⚠ Why Accuracy Is Not Enough
In financial risk modeling:
Missing a defaulter (false negative) is far more costly



Accuracy favors majority-class predictions



Therefore, recall and ROC-AUC are more meaningful metrics than accuracy.



Final Conclusion
Although Logistic Regression achieved higher accuracy, it failed to identify high-risk borrowers due to severe class imbalance. Random Forest significantly improved recall and overall risk detection, making it the preferred model for loan default prediction despite lower accuracy.
Final Recommendation:
Use Logistic Regression as a baseline model



Use Random Forest for practical deployment and risk assessment



Technologies Used
Python



Pandas, NumPy



Scikit-learn



Machine Learning (Supervised Classification)



📜 License
This project is intended for educational and research purposes.

