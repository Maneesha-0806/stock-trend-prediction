# Stock Trend Prediction Using LSTM

## Overview

This project is a Deep Learning-based Predictive Analytics system that forecasts stock price trends using historical stock market data. The model is built using Long Short-Term Memory (LSTM), a powerful Recurrent Neural Network (RNN) architecture designed for time-series forecasting.

The project analyzes historical Apple stock prices and predicts future closing prices based on patterns learned from previous market behavior.

---

## Project Objectives

- Build a predictive analytics model using historical stock market data
- Learn time-series forecasting using LSTM neural networks
- Perform data preprocessing and feature scaling
- Generate future stock price predictions
- Visualize prediction accuracy and trends
- Evaluate model performance using RMSE

---

## Dataset

Dataset Used:

- Huge Stock Market Dataset (Kaggle)

Selected File:

- `aapl.us.csv` (Apple stock data)

Features Used:

- Date
- Open
- High
- Low
- Close
- Volume

Target Variable:

- Closing Price (`Close`)

---

## Technologies Used

| Technology         | Purpose                   |
| ------------------ | ------------------------- |
| Python             | Programming Language      |
| Pandas             | Data Processing           |
| NumPy              | Numerical Operations      |
| Matplotlib         | Data Visualization        |
| Scikit-learn       | Data Scaling & Evaluation |
| TensorFlow / Keras | Deep Learning Model       |

---

## Project Structure

```text
stock-trend-prediction/
│
├── data/
│   ├── raw/
│   │   └── aapl.us.csv
│   │
│   └── processed/
│
├── notebooks/
│   └── stock_analysis.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── sequence_generator.py
│   ├── model_builder.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   └── utils.py
│
├── models/
│   └── stock_lstm_model.h5
│
├── visuals/
│   ├── prediction_graph.png
│   └── loss_curve.png
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Workflow

### 1. Data Collection

Historical Apple stock data is loaded from the dataset.

### 2. Data Preprocessing

- Date conversion
- Indexing by date
- Selecting closing prices
- Min-Max normalization

### 3. Sequence Generation

The model uses the previous 60 days of stock prices to predict the next day's closing price.

### 4. Model Building

An LSTM-based Deep Learning model is created using TensorFlow/Keras.

### 5. Model Training

The model is trained on historical stock price sequences.

### 6. Prediction

The trained model predicts:

- Test dataset prices
- Next-day future stock price

### 7. Evaluation

Model performance is evaluated using:

- RMSE (Root Mean Squared Error)
- Prediction graphs
- Training loss visualization

---

## LSTM Architecture

- LSTM Layer (50 units)
- Dropout Layer
- LSTM Layer (50 units)
- Dropout Layer
- Dense Layer
- Output Layer

Loss Function:

- Mean Squared Error

Optimizer:

- Adam

---

## Results

The model successfully learns stock price patterns and predicts future price trends with reasonable accuracy.

Outputs Generated:

- Actual vs Predicted Price Graph
- Training Loss Curve
- Next-Day Forecasted Price

---

## Sample Output

```python
Predicted Next Day Closing Price: $177.83
```

---

## Prediction Graph

![Prediction Graph](visuals/prediction_graph.png)

## Loss Curve

![Prediction Graph](visuals/loss_curve.png)

---

## Evaluation Metric

The project uses RMSE for evaluation.

Formula:

RMSE = √( Σ(y - ŷ)² / n )

Where:

- y = Actual Values
- ŷ = Predicted Values
- n = Number of Samples

Lower RMSE indicates better prediction accuracy.
Current model RMSE: 5.71

---

## Future Improvements

- Multi-day forecasting
- Real-time stock prediction
- Streamlit web dashboard
- Technical indicators (RSI, EMA, SMA)
- Multiple stock forecasting
- Sentiment analysis using financial news

---

## Learning Outcomes

Through this project, the following concepts were learned:

- Predictive Analytics
- Time-Series Forecasting
- Deep Learning with LSTM
- Data Preprocessing
- Model Evaluation
- Trend Analysis
- Forecast Visualization
- Modular ML Project Architecture

---

## Conclusion

This project demonstrates how Deep Learning and historical stock market data can be used to forecast future price trends. The LSTM model effectively captures temporal dependencies in stock prices and provides meaningful predictions for predictive analytics applications.

---
