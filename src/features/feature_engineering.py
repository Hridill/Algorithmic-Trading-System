"""
Feature engineering module for calculating technical indicators.
"""

import pandas as pd
import numpy as np
import logging
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from typing import Dict, List

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self, config):
        self.config = config
        logger.info("FeatureEngineer initialized with configuration")

    def calculate_rsi(self, df, window):
        """Calculate Relative Strength Index"""
        try:
            rsi = RSIIndicator(close=df['close'], window=window)
            return rsi.rsi()
        except Exception as e:
            logger.error(f"Error calculating RSI: {str(e)}")
            raise

    def calculate_macd(self, df, fast_period, slow_period, signal_period):
        """Calculate MACD (Moving Average Convergence Divergence)"""
        try:
            macd = MACD(
                close=df['close'],
                window_slow=slow_period,
                window_fast=fast_period,
                window_sign=signal_period
            )
            return macd.macd(), macd.macd_signal(), macd.macd_diff()
        except Exception as e:
            logger.error(f"Error calculating MACD: {str(e)}")
            raise

    def calculate_ma(self, df, period):
        """Calculate Simple Moving Average"""
        try:
            sma = SMAIndicator(close=df['close'], window=period)
            return sma.sma_indicator()
        except Exception as e:
            logger.error(f"Error calculating MA: {str(e)}")
            raise

    def calculate_bollinger_bands(self, df, window, num_std):
        """Calculate Bollinger Bands"""
        try:
            bb = BollingerBands(
                close=df['close'],
                window=window,
                window_dev=num_std
            )
            return bb.bollinger_hband(), bb.bollinger_mavg(), bb.bollinger_lband()
        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands: {str(e)}")
            raise

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add basic price-based features."""
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['volatility'] = df['returns'].rolling(window=20).std()
        return df

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features."""
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_std'] = df['volume'].rolling(window=20).std()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        return df

    def create_features(self, df):
        """Create technical indicators and features"""
        try:
            # Make a copy to avoid modifying the original
            df = df.copy()
            
            # Add basic price and volume features
            df = self.add_price_features(df)
            df = self.add_volume_features(df)
            
            # Calculate RSI
            df['rsi'] = self.calculate_rsi(df, self.config['RSI']['window'])
            
            # Calculate MACD
            macd_params = self.config['MACD']
            df['macd'], df['macd_signal'], df['macd_hist'] = self.calculate_macd(
                df, 
                macd_params['fast_period'],
                macd_params['slow_period'],
                macd_params['signal_period']
            )
            
            # Calculate Moving Averages
            ma_params = self.config['MOVING_AVERAGES']
            for period in ma_params['periods']:
                df[f'ma_{period}'] = self.calculate_ma(df, period)
            
            # Calculate Bollinger Bands
            bb_params = self.config['BOLLINGER_BANDS']
            df['bb_upper'], df['bb_middle'], df['bb_lower'] = self.calculate_bollinger_bands(
                df,
                bb_params['window'],
                bb_params['num_std']
            )
            
            # Drop NaN values
            df = df.dropna()
            
            logger.info("Features created successfully")
            return df
            
        except Exception as e:
            logger.error(f"Error creating features: {str(e)}")
            raise

    def prepare_features_for_training(self, df: pd.DataFrame, sequence_length: int = 60) -> tuple:
        """
        Prepare features for model training.
        
        Args:
            df: DataFrame with features
            sequence_length: Length of sequences for time series models
            
        Returns:
            Tuple of (X, y) for model training
        """
        # Select features for training
        feature_columns = [
            'returns', 'log_returns', 'volatility',
            'rsi', 'macd', 'macd_signal', 'macd_hist',
            'ma_20', 'ma_50', 'ma_200',  # Using the periods from config
            'bb_upper', 'bb_middle', 'bb_lower',
            'volume_ratio'
        ]
        
        # Create target variable (1 if price goes up, 0 if down)
        df['target'] = (df['close'].shift(-1) > df['close']).astype(int)
        
        # Prepare feature matrix
        X = df[feature_columns].values
        y = df['target'].values
        
        # Create sequences for time series models
        X_sequences = []
        y_sequences = []
        
        for i in range(len(X) - sequence_length):
            X_sequences.append(X[i:(i + sequence_length)])
            y_sequences.append(y[i + sequence_length])
            
        return np.array(X_sequences), np.array(y_sequences)

if __name__ == "__main__":
    # Example usage
    config = {
        'RSI': {'window': 14},
        'MACD': {'fast_period': 12, 'slow_period': 26, 'signal_period': 9},
        'MOVING_AVERAGES': {'periods': [20]},
        'BOLLINGER_BANDS': {'window': 20, 'num_std': 2}
    }
    
    # Load your data here
    # df = pd.read_csv('data/stock_data.csv')
    # feature_engineer = FeatureEngineer(config)
    # df_with_features = feature_engineer.create_features(df)
    # X, y = feature_engineer.prepare_features_for_training(df_with_features) 