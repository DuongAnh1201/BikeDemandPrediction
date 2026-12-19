'''
This models is created using scikit learn as the benchmark for the evaluation stage later
'''
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


class BaseModel:
    def __init__(self, data, feature: list[str], target: str):
        self.__regressor = LinearRegression()
        X = data[feature]
        y = data[target]
        self.__X_train, self.__y_train, self.__X_test, self.__y_test = train_test_split(X, y, test_size =0.2, stratify=y, random_state = 1)
        self.__model = self.__regressor.fit(self.__X_train, self.__y_train)
        self.__y_pred = self.__model.predict(self.__X_test)
        
    def mean_squre_root_error(self):
        
        mse_base_model = mse(self.__y_test, self.__y_pred)
        return mse_base_model

    def accuracy(self):
        return accuracy_score(self.__y_test, self.__y_pred)

    


