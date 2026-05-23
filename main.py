import numpy as np

from src.data_preprocessing import (
    load_data,
    preprocess_data,
    scale_data
)

from src.sequence_generator import (
    create_sequences
)

from src.model_builder import (
    build_lstm_model
)

from src.train import (
    train_model
)

from src.predict import (
    make_predictions,
    predict_next_day
)

from src.evaluate import (
    calculate_rmse,
    plot_predictions,
    plot_loss
)

DATA_PATH = "data/raw/aapl.us.csv"
df = load_data(DATA_PATH)
data = preprocess_data(df)
scaled_data, scaler = scale_data(data)
training_data_len = int(
    len(scaled_data) * 0.8
)
train_data = scaled_data[
    0:training_data_len
]
test_data = scaled_data[
    training_data_len - 60:
]
x_train, y_train = create_sequences(
    train_data,
    60
)
x_train = np.reshape(
    x_train,
    (
        x_train.shape[0],
        x_train.shape[1],
        1
    )
)
model = build_lstm_model(
    (x_train.shape[1], 1)
)
history = train_model(
    model,
    x_train,
    y_train
)
x_test = []

y_test = data.values[training_data_len:]
for i in range(60, len(test_data)):
    x_test.append(
        test_data[i-60:i, 0]
    )
x_test = np.array(x_test)
x_test = np.reshape(
    x_test,
    (
        x_test.shape[0],
        x_test.shape[1],
        1
    )
)
predictions = make_predictions(
    model,
    x_test,
    scaler
)
rmse = calculate_rmse(
    y_test,
    predictions
)

print(f"Model RMSE: {rmse:.2f}")
plot_predictions(
    y_test,
    predictions
)
plot_loss(history)

next_day_price = predict_next_day(
    model,
    scaled_data,
    scaler
)

print(
    f"Predicted Next Day Closing Price: ${next_day_price:.2f}"
)