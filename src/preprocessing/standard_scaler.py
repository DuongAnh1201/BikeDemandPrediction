import numpy as np

class StandardScaler:
    def fit(self, X):
        '''
        Store the mean and std of each column (feature) of X 
        '''
        self._mean = np.mean(X, axis = 0)
        self._std = np.std(X, axis = 0)
        return self

    def transform(self, X):
        '''
        return (X-mean)/std, using the stored values
        '''
        return (X-self._mean)/self._std

    def fit_transform(self, X):
        return self.fit(X).transform(X)