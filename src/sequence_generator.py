import numpy as np

def create_sequences(dataset, window_size):
    x = []
    y = []
    for i in range(window_size, len(dataset)):
        x.append(dataset[i-window_size:i, 0])
        y.append(dataset[i, 0])
    x = np.array(x)
    y = np.array(y)
    return x, y