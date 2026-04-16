from mushrooms_preprocessing import preprocess_data
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test, mushrooms = preprocess_data()

def ML():

    model_RandomForest = RandomForestClassifier(random_state=0)
    model_RandomForest.fit(X_train,y_train)


    y_prediction = model_RandomForest.predict(X_test)
    return model_RandomForest, y_prediction

ML()
