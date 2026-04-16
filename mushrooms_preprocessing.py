import pandas as pd
#Classify detailed physical characteristics of mushrooms as edible or poisonous


def preprocess_data():
    mushrooms = pd.read_csv('mushrooms.csv')
    mushrooms = mushrooms.fillna("unknown")
    
    X = mushrooms.drop('class',axis=1)

    X = pd.get_dummies(X,dtype=int)
    y = mushrooms['class'].map({'p':1,'e':0})

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=0)
    return X_train, X_test, y_train, y_test, mushrooms
