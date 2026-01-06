import pandas as pd
import numpy as np


data = pd.read_csv("Loan_default.csv")
df = pd.DataFrame(data)
df["HasMortgage"]=df["HasMortgage"].map({'Yes':1 , 'No':0})
df["HasDependents"]=df["HasDependents"].map({"Yes":1 , "No":0})
df["HasCoSigner"]=df["HasCoSigner"].map({"Yes":1 , "No":0})
df.drop(['Education', 'MaritalStatus', 'EmploymentType','LoanPurpose'], axis=1, inplace=True)
x = df[['Age','Income','LoanAmount','CreditScore','MonthsEmployed','NumCreditLines','InterestRate','LoanTerm','DTIRatio','HasMortgage']].values
y = df['Default'].values

xm = x.mean(axis = 0)
xs = x.std(axis = 0)
xs[xs==0] = 1
x = (x-xm)/xs

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1/(1+np.exp(-z))


weights = np.zeros(x.shape[1])
bias = 0
lr = 0.5  
its = 50000  
for i in range(its):
    linear_output = np.dot(x, weights) + bias
    predictions = sigmoid(linear_output)

    dw = (1 / len(y)) * np.dot(x.T, (predictions - y))
    db = (1 / len(y)) * np.sum(predictions - y)

    weights -= lr * dw
    bias -= lr * db



linear_output = np.dot(x, weights) + bias
predictions = sigmoid(linear_output)


best_threshold = 0.5
best_accuracy = 0
for threshold in np.arange(0.3, 0.7, 0.01):
    predicted_classes = (predictions >= threshold).astype(int)
    accuracy = np.mean(predicted_classes == y)
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_threshold = threshold


print(f"Final Results:")
print(f"Best Accuracy: {best_accuracy:.4f} ({best_accuracy*100:.2f}%)")
print(f"Total samples: {len(y)}")
print(f"Correct predictions: {np.sum((predictions >= best_threshold).astype(int) == y)}")


def predict(sample):
    sample = (sample - xm) / xs
    z = np.dot(sample, weights) + bias
    prob = sigmoid(z)
    return 1 if prob >= best_threshold else 0, prob


test_sample = np.array([
    26,     # age
    9500,   # income
    2500,   # loan amount
    60,     # credit score
    10,     # months employed
    4,      # credit lines
    1.5,    # interest rate
    10,     # loan term
    0.4,    # DTI ratio
    0,      # has mortgage
])
prediction, probability = predict(test_sample)

print("Test Sample Prediction:")
print(f"  Loan Default: {'Yes' if prediction == 1 else 'No'}")
print(f"  Risk Probability: {round(probability, 3)}")
