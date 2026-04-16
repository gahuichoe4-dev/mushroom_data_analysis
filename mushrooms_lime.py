from mushrooms_preprocessing import preprocess_data
from mushrooms_model import ML
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import warnings

warnings.filterwarnings('ignore', category=UserWarning)

X_train, X_test, y_train, y_test, mushrooms = preprocess_data()
model_RandomForest, _ = ML()

explainer = LimeTabularExplainer( training_data=np.array(X_train), feature_names=X_train.columns, class_names=['edible', 'poisonous'], mode='classification')

# 특정 샘플 분석할 때
i = 0
exp = explainer.explain_instance( X_test.iloc[i].values, model_RandomForest.predict_proba, num_features=10)            
#('odor_n <= 0.00', 0.1672882056559878) odor_n 이 아닐 때 독성
print(exp.as_list())
fig = exp.as_pyplot_figure()
fig.set_size_inches(5, 5)
plt.show()

np.random.seed(1)
random_idx = np.random.choice(len(X_test), size=30, replace=False)

results = []

for i in random_idx:
    exp = explainer.explain_instance(X_test.iloc[i].values,model_RandomForest.predict_proba,num_features=10)
    results.append(exp.as_list()) 

# 여러 피처 저장 됨. 빈도 높은 게 중요도 높음.

positive_features = []  # p
negative_features = []  # e

for r in results:                                 # ex) [('odor_foul', 0.3), ('gill_size_narrow', 0.2)]
    for feature, value in r: # feature in sample
        if value > 0:
            positive_features.append(feature)
        else:
            negative_features.append(feature)

# pos_counter = Counter(positive_features) #리스트에서 빈도 수 세주는 함수
# neg_counter = Counter(negative_features)


def clean_feature_name(feature):
    return feature.replace(" > 0.00", "").replace(" <= 0.00", "").replace("0.00 <", "").replace("<= 1.00","")

cleaned_pos = [clean_feature_name(f) for f in positive_features]
cleaned_neg = [clean_feature_name(f) for f in negative_features]

print("독버섯 방향 TOP 10")
print(Counter(cleaned_pos).most_common(10))
print("\n식용 방향 TOP 10")
print(Counter(cleaned_neg).most_common(10)) #가장 많은 10개 출력

print("\n독버섯 방향 하위 10")
print(Counter(cleaned_pos).most_common()[-10:])
print("\n식용 방향 하위 10")
print(Counter(cleaned_neg).most_common()[-10:])