"""
Main script for the algorithmic trading system.
"""

import os
import logging
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
from src.data.data_collector import DataCollector
from src.features.feature_engineering import FeatureEngineer
from src.models.model_trainer import ModelTrainer
from src.backtesting.backtester import Backtester
from config import (
    SYMBOLS, TIMEFRAME, START_DATE, END_DATE,
    TECHNICAL_INDICATORS, LSTM_PARAMS, XGBOOST_PARAMS,
    INITIAL_CAPITAL, COMMISSION, POSITION_SIZE,
    STOP_LOSS, TAKE_PROFIT, MAX_DRAWDOWN,
    DATA_DIR, MODELS_DIR, LOGS_DIR
)
from typing import Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def ensure_directories():
    """Create necessary directories if they don't exist."""
    for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
        os.makedirs(directory, exist_ok=True)

def prepare_sequence_data(X: np.ndarray, y: np.ndarray, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare sequence data for LSTM model.
    
    Args:
        X: Feature matrix
        y: Target values
        sequence_length: Length of input sequences
        
    Returns:
        Tuple of (X_sequences, y_sequences)
    """
    X_sequences = []
    y_sequences = []
    
    for i in range(len(X) - sequence_length):
        X_sequences.append(X[i:(i + sequence_length)])
        y_sequences.append(y[i + sequence_length])
        
    return np.array(X_sequences), np.array(y_sequences)

def main():
    try:
        # Ensure directories exist
        ensure_directories()
        
        # Initialize components
        data_collector = DataCollector(SYMBOLS, TIMEFRAME, START_DATE, END_DATE)
        feature_engineer = FeatureEngineer(TECHNICAL_INDICATORS)
        
        # Create model configuration
        model_config = {
            'LSTM_PARAMS': LSTM_PARAMS,
            'XGBOOST_PARAMS': XGBOOST_PARAMS
        }
        model_trainer = ModelTrainer(model_config)
        
        # Collect market data
        logger.info("Collecting market data...")
        data = data_collector.fetch_all_data()
        if data.empty:
            logger.error("No data collected. Exiting.")
            return
            
        # Save the collected data
        data_collector.save_data(data, os.path.join(DATA_DIR, 'stock_data.csv'))
        
        # Perform feature engineering
        logger.info("Performing feature engineering...")
        features = feature_engineer.create_features(data)
        
        # Prepare data for training
        logger.info("Preparing data for training...")
        X_sequences, y_sequences = feature_engineer.prepare_features_for_training(
            features, 
            sequence_length=LSTM_PARAMS['sequence_length']
        )
        
        # Train models
        logger.info("Training LSTM model...")
        lstm_model, lstm_scaler = model_trainer.train_lstm(X_sequences, y_sequences)
        
        logger.info("Training XGBoost model...")
        # Reshape X_sequences for XGBoost
        X_flat = X_sequences.reshape(X_sequences.shape[0], -1)
        xgb_model, xgb_scaler = model_trainer.train_xgboost(X_flat, y_sequences)
        
        # Generate predictions
        logger.info("Generating predictions...")
        # Prepare data for prediction
        X_pred, _ = feature_engineer.prepare_features_for_training(
            features,
            sequence_length=LSTM_PARAMS['sequence_length']
        )
        
        # LSTM predictions
        X_pred_scaled = lstm_scaler.transform(
            X_pred.reshape(-1, X_pred.shape[-1])
        ).reshape(X_pred.shape)
        lstm_pred = lstm_model.predict(X_pred_scaled)
        
        # XGBoost predictions
        X_pred_flat = X_pred.reshape(X_pred.shape[0], -1)
        X_pred_scaled = xgb_scaler.transform(X_pred_flat)
        xgb_pred = xgb_model.predict(xgb.DMatrix(X_pred_scaled))
        
        # Combine predictions
        ensemble_pred = (lstm_pred.flatten() + xgb_pred) / 2
        
        # Run backtest
        logger.info("Running backtest...")
        backtester = Backtester({
            'INITIAL_CAPITAL': INITIAL_CAPITAL,
            'COMMISSION': COMMISSION,
            'POSITION_SIZE': POSITION_SIZE,
            'STOP_LOSS': STOP_LOSS,
            'TAKE_PROFIT': TAKE_PROFIT,
            'MAX_DRAWDOWN': MAX_DRAWDOWN
        })
        
        # Log data shapes before backtest
        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Predictions shape: {ensemble_pred.shape}")
        
        trade_history, metrics, _ = backtester.run_backtest(data, ensemble_pred)
        
        # Log backtest results
        logger.info(f"Number of trades: {len(trade_history)}")
        if trade_history:
            logger.info(f"First trade: {trade_history[0]}")
            logger.info(f"Last trade: {trade_history[-1]}")
        
        # Plot results
        logger.info("Plotting results...")
        backtester.plot_results(trade_history, metrics['equity_curve'])
        
        # Print performance metrics
        logger.info("\nPerformance Metrics:")
        logger.info(f"Total Return: {metrics['total_return']:.2%}")
        logger.info(f"Annual Return: {metrics['annual_return']:.2%}")
        logger.info(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
        logger.info(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
        logger.info(f"Win Rate: {metrics['win_rate']:.2%}")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    main() 