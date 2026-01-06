import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("Loan_default.csv")
df = pd.DataFrame(data)

df["HasMortgage"] = df["HasMortgage"].map({'Yes': 1, 'No': 0})
df["HasDependents"] = df["HasDependents"].map({'Yes': 1, 'No': 0})
df["HasCoSigner"] = df["HasCoSigner"].map({'Yes': 1, 'No': 0})

df.drop(['Education', 'MaritalStatus', 'EmploymentType', 'LoanPurpose'],
        axis=1, inplace=True)

df = df.select_dtypes(include=[np.number])

x = df.drop('Default', axis=1)
y = df['Default']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

lr = LogisticRegression(max_iter=1000)
lr.fit(x_train_scaled, y_train)
lr_pred = lr.predict(x_test_scaled)
lr_acc = accuracy_score(y_test, lr_pred)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_split=10,
    class_weight='balanced',
    random_state=42
)
rf.fit(x_train, y_train)
rf_pred = rf.predict(x_test)
rf_acc = accuracy_score(y_test, rf_pred)

print("Logistic Regression Accuracy :", round(lr_acc, 3))
print("Random Forest Accuracy       :", round(rf_acc, 3))
print("Logistic Regression")
print(confusion_matrix(y_test, lr_pred))

print("\nRandom Forest")
print(confusion_matrix(y_test, rf_pred))