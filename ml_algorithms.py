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

# Identify categorical and numerical columns
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = df.select_dtypes(include=['int', 'float']).columns.tolist()

# Simple imputing strategy assumes missing values are intentional: 0 for numerical, missing for categorical
df[categorical_cols] = df[categorical_cols].fillna("Missing")
df[numerical_cols] = df[numerical_cols].fillna(0)

# One-hot encoding for categorical columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

# Create X and y
X = df.drop(columns=['Id', 'SalePrice'])
y = df['SalePrice']

X_train, X_test = X[:1000], X[1000:]
y_train, y_test = y[:1000], y[1000:]

# Drop constant columns from train and test splits

def get_dependent_cols(df):

    current_cols = []
    current_rank = 0
    drop_cols = []

    for col in df.columns:
        trial_cols = current_cols + [col]
        trial_rank = np.linalg.matrix_rank(df[trial_cols])

        if trial_rank > current_rank:
            current_cols = trial_cols
            current_rank = trial_rank
        else:
            drop_cols.append(col)
            # print(f"Dependent column: {col}")
    return drop_cols

drop_cols = get_dependent_cols(X_train)
X_train = X_train.drop(columns=drop_cols)
X_test = X_test.drop(columns=drop_cols)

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

        self.X = X.to_numpy(dtype=float)
        self.y = y.to_numpy(dtype=float)

        # Add column for y-intercept
        b = np.ones((self.X.shape[0], 1))
        self.X = np.hstack((b, self.X))

        self.beta = np.linalg.inv((self.X.T @ self.X)) @ (self.X.T) @ y # @ is used for matrix multiplication in numpy (* is element-wise multiplication)

        return self.beta
    
    def predict(self, X_test):

        # Convert to numpy array
        X_test = X_test.to_numpy(dtype=float)

        # Add column for y-intercept
        b = np.ones((X_test.shape[0], 1))
        X_test = np.hstack((b, X_test))

        return X_test @ self.beta
    
def get_errors(y_test, y_pred):

    errors_dict = {}
    
    errors = y_test - y_pred
    percent_errors = errors / y_test
    y_mean = np.mean(y_test)
    ss_tot = np.sum((y_pred - y_mean)**2)


    errors_dict['mae'] = np.mean(np.abs(errors))
    errors_dict['mape'] = np.mean(np.abs(percent_errors))
    errors_dict['mpe'] = np.mean(percent_errors)
    errors_dict['mse'] = np.mean(errors**2)
    errors_dict['rmse'] = np.sqrt(errors_dict['mse'])
    errors_dict['r^2'] = 1 - (errors_dict['mse'] / ss_tot)

    return errors_dict



model = LinearRegression()

weights = model.fit(X_train, y_train)

y_pred = model.predict(X_test)

errors_dict = get_errors(y_test, y_pred)

print(errors_dict)