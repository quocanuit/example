import numpy as np
from os.path import dirname, join
from sklearn import linear_model
import joblib

# Load the diabetes dataset
filename = join(dirname(__file__),'..','data','diabetes.txt')
data = np.loadtxt(filename, skiprows=1)

diabetes_X = data[:, :-1] # all but last column
diabetes_y = data[:, -1] # last column

# Use only one feature
diabetes_X = diabetes_X[:, np.newaxis, 2]

# Train on first 422 examples, save last 20 for test
diabetes_X_train = diabetes_X[:-20]
diabetes_y_train = diabetes_y[:-20]

# Create linear regression object
regr = linear_model.LinearRegression()

# Train the model using the training sets
regr.fit(diabetes_X_train, diabetes_y_train)

# Print model coefficients
print('Coefficients: \n', regr.coef_)

# Export model
joblib.dump(regr, 'model.pkl')
