"""
Configuration settings for the algorithmic trading system.
"""

# Data settings
SYMBOLS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'NVDA', 'JPM', 'V', 'WMT',
    # Popular Indian stocks
    'RELIANCE', 'TCS', 'INFY', 'HDFCBANK', 'ICICIBANK', 'HINDUNILVR', 'SBIN', 'BHARTIARTL', 'KOTAKBANK', 'ASIANPAINT'
]  # Stock symbols to track
TIMEFRAME = '1d'  # Data timeframe (1d, 1h, 15m, etc.)
START_DATE = '2020-01-01'
END_DATE = '2023-12-31'

# Feature engineering
TECHNICAL_INDICATORS = {
    'RSI': {'window': 14},
    'MACD': {
        'fast_period': 12,
        'slow_period': 26,
        'signal_period': 9
    },
    'MOVING_AVERAGES': {
        'periods': [20, 50, 200]  # Multiple periods for different timeframes
    },
    'BOLLINGER_BANDS': {
        'window': 20,
        'num_std': 2
    }
}

# Model parameters
LSTM_PARAMS = {
    'sequence_length': 60,
    'n_features': 10,
    'n_units': 50,
    'dropout': 0.2,
    'batch_size': 32,
    'epochs': 100
}

XGBOOST_PARAMS = {
    'max_depth': 6,
    'learning_rate': 0.1,
    'n_estimators': 100,
    'objective': 'binary:logistic'
}

# Backtesting parameters
INITIAL_CAPITAL = 100000
COMMISSION = 0.001  # 0.1% commission per trade
POSITION_SIZE = 0.1  # 10% of capital per trade

# Risk management
STOP_LOSS = 0.02  # 2% stop loss
TAKE_PROFIT = 0.04  # 4% take profit
MAX_DRAWDOWN = 0.15  # 15% maximum drawdown

# Paths
DATA_DIR = 'data'
MODELS_DIR = 'models'
LOGS_DIR = 'logs' 