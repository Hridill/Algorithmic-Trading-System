from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from src.data.data_collector import DataCollector
from src.features.feature_engineering import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.backtesting.backtester import Backtester
from config import (
    TECHNICAL_INDICATORS, TIMEFRAME, START_DATE, END_DATE,
    LSTM_PARAMS, XGBOOST_PARAMS,
    INITIAL_CAPITAL, COMMISSION, POSITION_SIZE,
    STOP_LOSS, TAKE_PROFIT, MAX_DRAWDOWN
)
import xgboost as xgb
import yfinance as yf

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        symbol = request.json.get('symbol', 'AAPL')
        # Collect data, feature engineering, model training, etc.
        data_collector = DataCollector([symbol], TIMEFRAME, START_DATE, END_DATE)
        data = data_collector.fetch_all_data()
        feature_engineer = FeatureEngineer(TECHNICAL_INDICATORS)
        features = feature_engineer.create_features(data)
        X_sequences, y_sequences = feature_engineer.prepare_features_for_training(
            features, sequence_length=LSTM_PARAMS['sequence_length']
        )
        model_config = {
            'LSTM_PARAMS': LSTM_PARAMS,
            'XGBOOST_PARAMS': XGBOOST_PARAMS
        }
        model_trainer = ModelTrainer(model_config)
        lstm_model, lstm_scaler = model_trainer.train_lstm(X_sequences, y_sequences)
        X_flat = X_sequences.reshape(X_sequences.shape[0], -1)
        xgb_model, xgb_scaler = model_trainer.train_xgboost(X_flat, y_sequences)
        X_pred, _ = feature_engineer.prepare_features_for_training(
            features, sequence_length=LSTM_PARAMS['sequence_length']
        )
        X_pred_scaled = lstm_scaler.transform(
            X_pred.reshape(-1, X_pred.shape[-1])
        ).reshape(X_pred.shape)
        lstm_pred = lstm_model.predict(X_pred_scaled)
        X_pred_flat = X_pred.reshape(X_pred.shape[0], -1)
        X_pred_scaled = xgb_scaler.transform(X_pred_flat)
        xgb_pred = xgb_model.predict(xgb.DMatrix(X_pred_scaled))
        ensemble_pred = (lstm_pred.flatten() + xgb_pred) / 2
        backtester = Backtester({
            'INITIAL_CAPITAL': INITIAL_CAPITAL,
            'COMMISSION': COMMISSION,
            'POSITION_SIZE': POSITION_SIZE,
            'STOP_LOSS': STOP_LOSS,
            'TAKE_PROFIT': TAKE_PROFIT,
            'MAX_DRAWDOWN': MAX_DRAWDOWN
        })
        # Use new signature: returns trade_history, metrics, pred_stats
        trade_history, metrics, pred_stats = backtester.run_backtest(data, ensemble_pred)
        # Remove equity_curve from metrics before returning
        if 'equity_curve' in metrics:
            del metrics['equity_curve']
        # Prepare response
        response = {
            'trade_history': trade_history,
            'metrics': metrics,
            'prediction_stats': pred_stats,
            'latest_prediction': float(ensemble_pred[-1]),
            'recommendation': (
                'Buy' if ensemble_pred[-1] > 0.52 else 'Sell' if ensemble_pred[-1] < 0.48 else 'Hold'
            )
        }
        return jsonify(response)
    except Exception as e:
        app.logger.error(f"Prediction error: {str(e)}")
        import traceback
        app.logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/symbols', methods=['GET'])
def get_symbols():
    # This is a placeholder - you might want to implement a proper symbol lookup
    popular_symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 'JPM', 'V', 'WMT']
    return jsonify(popular_symbols)

@app.route('/paper-trading', methods=['POST'])
def start_paper_trading():
    try:
        symbol = request.json.get('symbol', 'AAPL')
        # Fetch live price data using Yahoo Finance
        stock = yf.Ticker(symbol)
        live_price = stock.info.get('regularMarketPrice', 0)
        return jsonify({'symbol': symbol, 'live_price': live_price})
    except Exception as e:
        app.logger.error(f"Paper trading error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/settings', methods=['POST'])
def save_settings():
    try:
        initial_capital = request.json.get('initial_capital')
        commission = request.json.get('commission')
        # TODO: Save settings to a database or file
        return jsonify({'message': 'Settings saved successfully'})
    except Exception as e:
        app.logger.error(f"Settings error: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True) 