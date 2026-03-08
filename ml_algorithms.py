"""
@author kelby.mace

This script attempts to replicate popular ML algorithms.

"""

import numpy as np
import pandas as pd

############################################################################################################################
###############################            LINEAR REGRESSION           #####################################################
############################################################################################################################


# Use the housing prediction dataset as an example
df = pd.read_csv("train.csv")


# Drop na and null for now
df = df[['LotArea', 'LotFrontage', '1stFlrSF', '2ndFlrSF', 'SalePrice']]
df.dropna(axis=0, inplace=True)

# Add a column of ones to X for the y-intercept, make it the first column
df['b'] = 1

# Start with just numerical features
X = df[['b', 'LotArea', 'LotFrontage', '1stFlrSF', '2ndFlrSF']]
y = df['SalePrice']

X_train, X_test = X.loc[:1000, :], X.loc[1000:, :]

y_train, y_test = y.loc[:1000], y.loc[1000:]

class LinearRegression:

    def __init__(self):
        self.X = None
        self.y = None
        self.beta = None
    
    def fit(self, X, y):
        """
        Linear regression has a closed form solution: beta = ((X^T*X)^-1)*(X^T)*y
        beta: weights vector (number of fetures by 1)
        X: input matrix (number of samples by number of features)
        y: target vector (number of samples by 1)

        returns beta
        
        """

        self.X = X.to_numpy(dtype=int)
        self.y = y.to_numpy(dtype=int)

        self.beta = np.linalg.inv((X.T @ X)) @ (X.T) @ y # @ is used for matrix multiplication in numpy (* is element-wise multiplication)

        return self.beta
    
    def predict(self, X_test):

        # Convert to numpy array
        X_test = X_test.to_numpy(dtype=int)

        # Add column for y-intercept
        b = np.ones((X_test.shape[0], 1))
        X_test = np.hstack((b, X_test))

        return X_test @ self.beta

model = LinearRegression()

weights = model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_test - y_pred)


