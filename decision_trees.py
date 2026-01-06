import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt

data = pd.read_csv("Loan_default.csv")
df = pd.DataFrame(data)

df["HasMortgage"] = df["HasMortgage"].map({'Yes': 1, 'No': 0})
df["HasDependents"] = df["HasDependents"].map({'Yes': 1, 'No': 0})
df["HasCoSigner"] = df["HasCoSigner"].map({'Yes': 1, 'No': 0})


le_education = LabelEncoder()
le_employment = LabelEncoder()
le_marital = LabelEncoder()
le_purpose = LabelEncoder()

df['Education_Encoded'] = le_education.fit_transform(df['Education'])
df['EmploymentType_Encoded'] = le_employment.fit_transform(df['EmploymentType'])
df['MaritalStatus_Encoded'] = le_marital.fit_transform(df['MaritalStatus'])
df['LoanPurpose_Encoded'] = le_purpose.fit_transform(df['LoanPurpose'])

df['Income_to_Loan'] = df['Income'] / (df['LoanAmount'] + 1)
df['Credit_to_Age'] = df['CreditScore'] / (df['Age'] + 1)
df['Loan_to_Credit'] = df['LoanAmount'] / (df['CreditScore'] + 1)


df.drop(['Education', 'MaritalStatus', 'EmploymentType', 'LoanPurpose', 'LoanID'],
        axis=1, inplace=True)

df = df.select_dtypes(include=[np.number])

x = df.drop('Default', axis=1).values
y = df['Default'].values

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=5,
    min_samples_split=20,
    random_state=42
)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
