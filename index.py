import numpy as np
import pandas as pd

# Just to split the dataset
from sklearn.model_selection import train_test_split

# Just to have the data scaled properly
from sklearn.preprocessing import StandardScaler

# The dataset
from sklearn.datasets import load_breast_cancer

# Load the Dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

# Split into test and train
X = df.drop('target', axis=1).to_numpy()
Y = df['target'].to_numpy().reshape(-1,1)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size= .1, random_state=42)

# Scale the data
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)


class NeuralNetwork:
    def __init__(self, input_layer_size, one_hidden_layer_size, two_hidden_layer_size, output_layer_size):
        self.input_weights = np.random.rand(one_hidden_layer_size,input_layer_size)
        self.one_hidden_weights = np.random.rand(two_hidden_layer_size,one_hidden_layer_size)
        self.two_hidden_weights = np.random.rand(output_layer_size,two_hidden_layer_size)

        self.one_hidden_bias = np.random.rand(one_hidden_layer_size)
        self.two_hidden_bias = np.random.rand(two_hidden_layer_size)
        self.output_bias = np.random.rand(output_layer_size)

    def ReLU(self,x):
        return np.maximum(0,x)
    
    def ReLU_derivative(self,x):
        return (x > 0).astype(float)
    
    def sigmoid(self, x):
        z = x / 90000
        return np.where(
            z >= 0,
            1 / (1 + np.exp(-z)),
            np.exp(z) / (1 + np.exp(z))
        )

    def sigmoid_derivative(self,x):
        return (x * (1-x)) / 90000
    
    def forward(self, input):
        self.one_hidden_output = self.ReLU(np.dot(input, self.input_weights.T) + self.one_hidden_bias)
        self.two_hidden_output = self.ReLU(np.dot(self.one_hidden_output, self.one_hidden_weights.T) + self.two_hidden_bias)
        self.output = self.sigmoid(np.dot(self.two_hidden_output, self.two_hidden_weights.T) + self.output_bias)
        return self.output

    def train(self, input, target, learning_rate, epoches):
        for epoch in range(epoches):
            self.one_hidden_output = self.ReLU(np.dot(input, self.input_weights.T) + self.one_hidden_bias)
            self.two_hidden_output = self.ReLU(np.dot(self.one_hidden_output, self.one_hidden_weights.T) + self.two_hidden_bias)
            self.output = self.sigmoid(np.dot(self.two_hidden_output, self.two_hidden_weights.T) + self.output_bias)
        
            output_layer_error = (self.output - target) * self.sigmoid_derivative(self.output)
            two_hidden_error = (np.dot(output_layer_error, self.two_hidden_weights)) * self.ReLU_derivative(self.two_hidden_output)
            one_hidden_error = (np.dot(two_hidden_error, self.one_hidden_weights)) * self.ReLU_derivative(self.one_hidden_output)

            m = input.shape[0]
            self.two_hidden_weights += np.dot(output_layer_error.T, self.two_hidden_output) * learning_rate
            self.one_hidden_weights += np.dot(two_hidden_error.T, self.one_hidden_output) * learning_rate
            self.input_weights += np.dot(one_hidden_error.T, input) * learning_rate
        
            self.two_hidden_bias += np.sum(two_hidden_error, axis=0) * learning_rate
            self.one_hidden_bias += np.sum(one_hidden_error, axis=0) * learning_rate
            self.output_bias += np.sum(output_layer_error, axis=0) * learning_rate


# Make the network
nn = NeuralNetwork(30,32,16,1)
nn.train(X_train, Y_train, .1, epoches=10000)


# Test it
print("Testing data —>")
y_pred = nn.forward(X_test)
y_pred_labels = (y_pred <= 0.75).astype(int)
accuracy = np.mean(y_pred_labels == Y_test)
print(f"Accuracy: {accuracy}")
