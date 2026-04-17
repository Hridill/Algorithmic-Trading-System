"""
Backtesting module for evaluating trading strategies.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import logging
from datetime import datetime

class Backtester:
    def __init__(self, config: Dict):
        """
        Initialize backtester with configuration.
        
        Args:
            config: Dictionary containing backtesting parameters
        """
        self.initial_capital = config['INITIAL_CAPITAL']
        self.commission = config['COMMISSION']
        self.position_size = config['POSITION_SIZE']
        self.stop_loss = config['STOP_LOSS']
        self.take_profit = config['TAKE_PROFIT']
        self.max_drawdown = config['MAX_DRAWDOWN']
        self.logger = logging.getLogger(__name__)

    def calculate_position_size(self, capital: float, price: float) -> int:
        """
        Calculate the number of shares to trade based on position size.
        
        Args:
            capital: Current capital
            price: Current price
            
        Returns:
            Number of shares to trade
        """
        position_value = capital * self.position_size
        return int(position_value / price)

    def calculate_metrics(self, equity_curve: pd.Series) -> Dict:
        """
        Calculate performance metrics from equity curve.
        
        Args:
            equity_curve: Series of equity values
            
        Returns:
            Dictionary of performance metrics
        """
        if len(equity_curve) <= 1:
            return {
                'total_return': 0.0,
                'annual_return': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0,
                'equity_curve': equity_curve
            }
            
        # Calculate returns
        returns = equity_curve.pct_change().dropna()
        
        # Calculate metrics
        total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1
        
        # Annual return (assuming daily data)
        try:
            start_date = pd.to_datetime(equity_curve.index[0])
            end_date = pd.to_datetime(equity_curve.index[-1])
            days = (end_date - start_date).days
            annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        except (ValueError, TypeError):
            # If we can't calculate days, use number of data points as proxy
            days = len(equity_curve)
            annual_return = (1 + total_return) ** (365 / days) - 1 if days > 0 else 0
        
        # Sharpe ratio (assuming risk-free rate of 0)
        sharpe_ratio = np.sqrt(252) * returns.mean() / returns.std() if len(returns) > 0 else 0
        
        # Maximum drawdown
        rolling_max = equity_curve.expanding().max()
        drawdowns = (equity_curve - rolling_max) / rolling_max
        max_drawdown = abs(drawdowns.min())
        
        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': 0.0,  # Will be updated in run_backtest
            'equity_curve': equity_curve
        }

    def run_backtest(self, data: pd.DataFrame, predictions: np.ndarray) -> Tuple[List[Dict], Dict, Dict]:
        """
        Run backtest on historical data using model predictions.
        
        Args:
            data: DataFrame with historical price data
            predictions: Array of model predictions
            
        Returns:
            Tuple of (trade history, performance metrics, prediction stats)
        """
        # Log prediction distribution
        self.logger.info(f"Prediction stats: min={predictions.min():.3f}, max={predictions.max():.3f}, mean={predictions.mean():.3f}, std={predictions.std():.3f}")
        hist, bin_edges = np.histogram(predictions, bins=10, range=(0,1))
        self.logger.info(f"Prediction histogram: {hist.tolist()} bins: {bin_edges.tolist()}")

        # Initialize variables
        capital = self.initial_capital
        position = 0
        entry_price = 0
        trade_history = []
        equity_curve = [capital]
        dates = [data.index[0]]
        
        # Ensure data and predictions have the same length
        if len(predictions) != len(data):
            self.logger.warning(f"Predictions length ({len(predictions)}) does not match data length ({len(data)}). Truncating data.")
            data = data.iloc[:len(predictions)]
        
        # Lowered thresholds for more trades
        buy_threshold = 0.52
        sell_threshold = 0.48
        
        # Iterate through data
        for i in range(1, len(data)):
            current_price = data['close'].iloc[i]
            current_date = data.index[i]
            prediction = predictions[i]
            
            # If in position, check for stop loss/take profit or reversal
            if position != 0:
                pnl = (current_price - entry_price) * position
                # Stop loss or take profit
                if pnl <= -self.stop_loss * capital or pnl >= self.take_profit * capital:
                    capital += pnl * (1 - self.commission)
                    trade_history.append({
                        'entry_date': entry_date,
                        'exit_date': current_date,
                        'entry_price': entry_price,
                        'exit_price': current_price,
                        'position': position,
                        'pnl': pnl,
                        'capital': capital
                    })
                    position = 0
                # Reversal: close and open opposite
                elif (position == 1 and prediction < sell_threshold) or (position == -1 and prediction > buy_threshold):
                    capital += pnl * (1 - self.commission)
                    trade_history.append({
                        'entry_date': entry_date,
                        'exit_date': current_date,
                        'entry_price': entry_price,
                        'exit_price': current_price,
                        'position': position,
                        'pnl': pnl,
                        'capital': capital
                    })
                    # Open opposite position
                    position = -position
                    entry_price = current_price
                    entry_date = current_date
            
            # If flat, check for new trade
            if position == 0:
                if prediction > buy_threshold:
                    position = 1
                    entry_price = current_price
                    entry_date = current_date
                elif prediction < sell_threshold:
                    position = -1
                    entry_price = current_price
                    entry_date = current_date
            
            # Update equity
            if position != 0:
                pnl = (current_price - entry_price) * position
                current_equity = capital + pnl
            else:
                current_equity = capital
                
            equity_curve.append(current_equity)
            dates.append(current_date)
            
            # Check maximum drawdown
            if len(equity_curve) > 1:
                drawdown = (max(equity_curve) - current_equity) / max(equity_curve)
                if drawdown > self.max_drawdown:
                    self.logger.warning("Maximum drawdown reached. Stopping backtest.")
                    break
        
        # Close any open position at the end
        if position != 0:
            pnl = (data['close'].iloc[-1] - entry_price) * position
            capital += pnl * (1 - self.commission)
            trade_history.append({
                'entry_date': entry_date,
                'exit_date': data.index[-1],
                'entry_price': entry_price,
                'exit_price': data['close'].iloc[-1],
                'position': position,
                'pnl': pnl,
                'capital': capital
            })
        
        # Calculate win rate
        if trade_history:
            winning_trades = sum(1 for trade in trade_history if trade['pnl'] > 0)
            win_rate = winning_trades / len(trade_history)
        else:
            win_rate = 0.0
        
        # Create equity curve series
        equity_curve = pd.Series(equity_curve, index=dates)
        
        # Calculate metrics
        metrics = self.calculate_metrics(equity_curve)
        metrics['win_rate'] = win_rate
        
        # Return prediction histogram for app
        pred_stats = {
            'min': float(predictions.min()),
            'max': float(predictions.max()),
            'mean': float(predictions.mean()),
            'std': float(predictions.std()),
            'hist': hist.tolist(),
            'bin_edges': bin_edges.tolist()
        }
        
        return trade_history, metrics, pred_stats

    def plot_results(self, trade_history: List[Dict], equity_curve: pd.Series):
        """
        Plot backtest results.
        
        Args:
            trade_history: List of trade dictionaries
            equity_curve: Series of equity values
        """
        if len(equity_curve) <= 1:
            self.logger.warning("No data to plot.")
            return
            
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={'height_ratios': [2, 1]})
        
        # Plot equity curve
        ax1.plot(equity_curve.index, equity_curve.values, label='Equity')
        ax1.set_title('Equity Curve')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Equity')
        ax1.grid(True)
        
        # Plot trades
        if trade_history:
            for trade in trade_history:
                if trade['position'] > 0:  # Long trade
                    ax1.scatter(trade['entry_date'], trade['entry_price'], color='green', marker='^')
                    ax1.scatter(trade['exit_date'], trade['exit_price'], color='red', marker='v')
                else:  # Short trade
                    ax1.scatter(trade['entry_date'], trade['entry_price'], color='red', marker='v')
                    ax1.scatter(trade['exit_date'], trade['exit_price'], color='green', marker='^')
        
        # Plot drawdown
        rolling_max = equity_curve.expanding().max()
        drawdowns = (equity_curve - rolling_max) / rolling_max
        ax2.fill_between(equity_curve.index, drawdowns.values, 0, color='red', alpha=0.3)
        ax2.set_title('Drawdown')
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown')
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    config = {
        'INITIAL_CAPITAL': 100000,
        'COMMISSION': 0.001,
        'POSITION_SIZE': 0.1,
        'STOP_LOSS': 0.02,
        'TAKE_PROFIT': 0.04,
        'MAX_DRAWDOWN': 0.15
    }
    
    # Load your data and predictions here
    # data = pd.read_csv('data/stock_data.csv')
    # predictions = np.load('models/predictions.npy')
    # backtester = Backtester(config)
    # trade_history, metrics = backtester.run_backtest(data, predictions)
    # backtester.plot_results(trade_history, pd.Series(equity_curve)) 