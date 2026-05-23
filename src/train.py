def train_model(model, x_train, y_train):

    history = model.fit(
        x_train,
        y_train,
        batch_size=32,
        epochs=10
    )

    model.save(
        "models/stock_lstm_model.h5"
    )

    return history