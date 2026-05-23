import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error

def calculate_rmse(y_test, predictions):

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    return rmse

def plot_predictions(y_test, predictions):

    plt.figure(figsize=(14,6))

    plt.plot(y_test, label='Actual')

    plt.plot(predictions, label='Predicted')

    plt.legend()
    plt.title("Apple Stock Price Prediction")
    plt.savefig("visuals/prediction_graph.png")
    plt.show()

def plot_loss(history):

    plt.figure(figsize=(10,5))

    plt.plot(
        history.history['loss']
    )

    plt.title("Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.savefig("visuals/loss_curve.png")
    plt.show()