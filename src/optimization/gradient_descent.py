import numpy as np
class GradientDescent:
    def __init__(self, x_train: np.array, y_train: np.array, weights: np.array = None):
        self.__X_train = x_train #m*n 
        self.__y_train = y_train #m*1
        self._m = len(y_train)
        self._weights = weights
        if weights == None:
            self._weights = np.zeros(len(self.__X_train[0]))
        self._b = 0

    def set_X_train(self, new_X_train):
        self.__X_train = new_X_train

    def set_y_train(self, new_y_train):
        self.__y_train = new_y_train
        self._m = len(new_y_train)
    def hypothesis_model(self):
        self._y_pred = self.__X_train@self._weights + self._b
        return self._y_pred
    def gradient_linear_regression(self, y_pred:np.array):
        error = y_pred - self.__y_train
        self._theta_b = 1/self._m * np.sum(error) 
        self._theta_w = 1/self._m * self.__X_train.T@(error) #n*m@m -> n*1
        
    def gradient_descent_linear_regression(self, learning_rate: float):
        self._weights = self._weights - learning_rate*self._theta_w
        self._b = self._b - learning_rate*self._theta_b
        return self._weights, self._b
def main():
    X = np.array([[1,2,3], [2,3,4]])
    Y = np.array([1,2])
    W = np.array([0,0,0])
    
    gradient_descent = GradientDescent(X, Y, W)
    y_pred = X@W + gradient_descent._b
    print("old y_pred: ", y_pred )
    gradient_descent.gradient_linear_regression(y_pred)
    w,b = gradient_descent.gradient_descent_linear_regression(0.001)

    print("W: ", w)
    print("B: ", b)
    print("New y_pred: ", X@w + b)

if __name__=="__main__":
    main()