import numpy as np
from os.path import dirname, join
from sklearn import linear_model
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import json

# Load the diabetes dataset
filename = join(dirname(__file__),'..','data','diabetes.txt')
data = np.loadtxt(filename, skiprows=1)

diabetes_X = data[:, :-1] # all but last column
diabetes_y = data[:, -1] # last column

# Use only one feature
diabetes_X = diabetes_X[:, np.newaxis, 2]

# Use last 20 examples for testing
diabetes_X_test = diabetes_X[-20:]
diabetes_y_test = diabetes_y[-20:]

# Import the model
regr = joblib.load('model.pkl')

# Make predictions using the testing set
diabetes_y_pred = regr.predict(diabetes_X_test)

# Calculate metrics
rmse = mean_squared_error(diabetes_y_test, diabetes_y_pred)
r2score = r2_score(diabetes_y_test, diabetes_y_pred)

# Dump metrics to file
metrics = {'rmse': rmse, 'r2score': r2score}
with open('metrics.json', 'w') as outfile:
    json.dump(metrics, outfile)
