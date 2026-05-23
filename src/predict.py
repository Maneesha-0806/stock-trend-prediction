import numpy as np

def make_predictions(model, x_test, scaler):

    predictions = model.predict(x_test)

    predictions = scaler.inverse_transform(
        predictions
    )

    return predictions

def predict_next_day(
    model,
    scaled_data,
    scaler,
    window_size=60
):

    last_60_days = scaled_data[-window_size:]

    x_input = np.reshape(
        last_60_days,
        (1, window_size, 1)
    )

    predicted_price = model.predict(
        x_input
    )

    predicted_price = scaler.inverse_transform(
        predicted_price
    )

    return predicted_price[0][0]