import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
#load dataset
data = pd.read_csv("mnist_train_small.csv")
# features and target
X = data.iloc[:, 1:]
y = data.iloc[:, 0]
# split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,random_state=42)
# create model
model = LogisticRegression(max_iter=3000)
#train model
model.fit(X_train, y_train)
# make predictions
predictions = model.predict(X_test)
#calculate accuracy
accuracy = accuracy_score(y_test,predictions)
#display results
print("Predictions: ")
print(predictions)
print("Accuracy: ")
print(accuracy)
print("Classification Report: ")
print(classification_report(y_test,predictions))