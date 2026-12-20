import numpy as np
from src.optimization.gradient_descent import GradientDescent


class LinearRegression:
    def __init__(self, X_train, y_train):
        self._gradient = GradientDescent(X_train, y_train)
        self._LEARNING_RATE = 0.005
        self._y_train = y_train
        self._X_train = X_train
        self._m = len(y_train)
        self._y_pred = self._gradient.hypothesis_model()
    def train_batch(self, epoch: int):
        for i in range(epoch):
            self._gradient.gradient_linear_regression(self._y_pred)
            self._gradient.gradient_descent_linear_regression(self._LEARNING_RATE)
            self._y_pred = self._gradient.hypothesis_model()
            print(f"Epoch : {i} ------ Loss Function: {self.mean_square_error()} ------ {self._y_pred}")

    def mean_square_error(self):
        error = self._y_train - self._y_pred
        error_square = np.square(error)
        mse = 1/self._m * np.sum(error_square)
        return mse

def main():
    X = np.array([[1,2,3], [2,3,4]])
    Y = np.array([1,2])
    linear_regression = LinearRegression(X, Y)
    linear_regression.train_batch(10)

if __name__ == "__main__":
    main()