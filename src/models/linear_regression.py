import numpy as np
from src.optimization.gradient_descent import GradientDescent


class LinearRegression:
    def __init__(self, X_train, y_train):
        self._gradient = GradientDescent(X_train, y_train)
        self._LEARNING_RATE = 0.001
        self._y_train = y_train
        self._X_train = X_train
        self._m = len(y_train)
        self._y_pred = self._gradient.hypothesis_model()
    def train_batch(self, epochs: int):
        for i in range(epochs):
            self._gradient.gradient_linear_regression(self._y_pred)
            self._gradient.gradient_descent_linear_regression(self._LEARNING_RATE)
            self._y_pred = self._gradient.hypothesis_model()
            print(f"Epoch : {i} ------ Loss Function: {self.mean_square_error()} ------ {self._y_pred}")

    def train_mini_batch(self, epochs: int, batch_size: int):
        for i in range(epochs):
            indices = np.random.permutation(self._m)
            X_train_shuffled = self._X_train[indices]
            y_train_shuffled = self._y_train[indices]
            for start in range(0, self._m, batch_size):
                end = start + batch_size
                self._gradient.set_X_train(X_train_shuffled[start:end])
                self._gradient.set_y_train(y_train_shuffled[start:end])
                self._gradient.gradient_linear_regression(self._y_pred)
                self._gradient.gradient_descent_linear_regression(self._LEARNING_RATE)
                self._y_pred = self._gradient.hypothesis_model()
            print(f"Epoch : {i} ------ Loss Function: {self.mean_square_error()} ------ {self._y_pred}")

    def train_stochastic(self, epochs: int):
        for epoch in range(epochs):
            indices = np.random.permutation(self._m)
            for i in indices:
                new_X_train = self._X_train[i:i+1]
                new_y_train = self._y_train[i:i+1]
                self._gradient.set_X_train(new_X_train)
                self._gradient.set_y_train(new_y_train)
                self._gradient.gradient_linear_regression(self._y_pred)
                self._gradient.gradient_descent_linear_regression(self._LEARNING_RATE)
                self._y_pred = self._gradient.hypothesis_model()
            print(f"Epoch : {epoch} ------ Loss Function: {self.mean_square_error()} ------ {self._y_pred}")

    def mean_square_error(self):
        error = self._y_train - self._y_pred
        error_square = np.square(error)
        mse = 1/self._m * np.sum(error_square)
        return mse

def main():
    # X = np.array([[1,2,3], [2,3,4]])
    # Y = np.array([1,2])
    # linear_regression = LinearRegression(X, Y)
    # linear_regression.train_batch(10)
    # 6 samples, 3 features (so batch_size=2 creates 3 mini-batches per epoch)
    X = np.array([
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
        [5, 6, 7],
        [6, 7, 8],
    ], dtype=float)
    Y = np.array([1, 2, 3, 4, 5, 6], dtype=float)

    linear_regression = LinearRegression(X, Y)
    linear_regression.train_mini_batch(epochs=10, batch_size=4)


if __name__ == "__main__":
    main()