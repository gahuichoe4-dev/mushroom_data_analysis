import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from mushrooms_preprocessing import preprocess_data

X_train, X_test, y_train, y_test, mushrooms = preprocess_data()

models = { "Logistic Regression": LogisticRegression(max_iter=1000), "Decision Tree": DecisionTreeClassifier(),
          "Random Forest": RandomForestClassifier(), "SVM": SVC()} #ictionary {key:value}

results = []

for name, model in models.items(): #items() 딕셔너리에서 (key, value)를 쌍으로 꺼내는 함수
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1 Score": f1})
    
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1 Score", ascending=False)

print(results_df)

best_model = results_df.iloc[0]
print("\nBest Model:\n", best_model)

from sklearn.metrics import classification_report

for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print(classification_report(y_test, y_pred))