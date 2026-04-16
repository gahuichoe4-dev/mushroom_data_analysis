from mushrooms_preprocessing import preprocess_data
from mushrooms_model import ML
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

X_train, X_test, y_train, y_test, mushrooms = preprocess_data()
model_RandomForest, y_prediction = ML()

accuracy = accuracy_score(y_test, y_prediction)
print("Accuracy:", accuracy)
confusion = confusion_matrix(y_test,y_prediction)
print("\nConfusion Matrix:",confusion)
classification = classification_report(y_test,y_prediction)
print("\nclassification Report:",classification)
f1 = f1_score(y_test, y_prediction)
print("\nf1 score",f1)
plt.figure(figsize=(6, 5))
sns.heatmap(confusion, annot=True, fmt='d', cmap='Blues', xticklabels=['Edible', 'Poisonous'], yticklabels=['Edible', 'Poisonous'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


importance = pd.Series(model_RandomForest.feature_importances_, index= X_train.columns).sort_values(ascending=False)
print("\ntop10 importance:")
print(importance.head(10))

#SHAP====================================================================================================
explainer = shap.TreeExplainer(model_RandomForest)
shap_values = explainer(X_test)
shap_values_target = shap_values[:, :, 1]

# print(shap_values.shape)
# print(X_test.shape)
# shap_values[i][j][k]
# i → 데이터 (버섯)
# j → 변수 (odor_n 등)
# k → 클래스 (0=식용, 1=독)
# shap_values
#  ├── values        → 영향력 (핵심)
#  ├── base_values   → 기본값
#  ├── data          → 입력 데이터
#  └── feature_names → 변수 이름

shap.summary_plot(shap_values_target, X_test)
shap.summary_plot(shap_values_target, X_test, plot_type="bar")


#shap_df = pd.DataFrame(shap_values_target.values, columns=X_test.columns)

#odor crosstab============================================================================================
odor_class = pd.crosstab(mushrooms['odor'],mushrooms['class'])
odor_class.plot(kind='bar', stacked=True)

plt.title('Odor vs Class')
plt.xlabel('Odor')
plt.ylabel('Count')
plt.show()

odor_ratio = odor_class.div(odor_class.sum(axis=1), axis=0)

odor_ratio.plot(kind='bar', stacked=True)

plt.title('Odor vs Class (Ratio)')
plt.xlabel('Odor')
plt.ylabel('Ratio')
plt.show()

odor_importance = importance[importance.index.str.contains('odor')].sum()
print("total odor importance:", odor_importance)

#odor shap====================================================================================================
odor_cols = [col for col in X_test.columns if 'odor' in col]

for col in odor_cols:
    shap.dependence_plot(col, shap_values_target.values, X_test, show= False) #특정 변수 값의 영향력
    plt.title(f"Dependence Plot: {col}")
    plt.show()
#가로 독성유무 세로 영향력