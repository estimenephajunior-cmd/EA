"""
Backtesting Module - Historical Performance Testing
Tests trading strategies on historical data
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
import sqlite3
from pathlib import Path

# Import our modules
from data_fetch import MarketDataFetcher
from ai_analysis import AIAnalysisEngine
from risk_manager import RiskManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Backtester:
    """
    Backtesting engine for the AI trading system
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize backtester"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Initialize components
        self.data_fetcher = MarketDataFetcher(config_path)
        self.ai_engine = AIAnalysisEngine(config_path)
        self.risk_manager = RiskManager(config_path)
        
        # Backtesting parameters
        self.initial_capital = self.config['capital']
        self.max_daily_loss = self.config['max_daily_loss']
        self.target_daily_profit = self.config['target_daily_profit']
        
        # Results storage
        self.trades = []
        self.daily_pnl = []
        self.equity_curve = []
        
        logger.info("Backtester initialized")
    
    def run_backtest(self, start_date: str, end_date: str, 
                    pairs: List[str] = None) -> Dict:
        """
        Run backtest on historical data
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            pairs: List of pairs to test (default: all configured pairs)
            
        Returns:
            Dictionary with backtest results
        """
        try:
            logger.info(f"Starting backtest from {start_date} to {end_date}")
            
            if pairs is None:
                pairs = self.config['forex_pairs']
            
            # Initialize backtest state
            self.trades = []
            self.daily_pnl = []
            self.equity_curve = []
            
            current_capital = self.initial_capital
            current_date = pd.to_datetime(start_date)
            end_date_dt = pd.to_datetime(end_date)
            
            # Generate date range
            date_range = pd.date_range(start=current_date, end=end_date_dt, freq='D')
            
            for date in date_range:
                logger.info(f"Processing date: {date.date()}")
                
                # Reset daily tracking
                daily_pnl = 0
                daily_trades = 0
                
                # Simulate trading for this day
                day_results = self._simulate_trading_day(date, pairs, current_capital)
                
                # Update capital
                current_capital += day_results['daily_pnl']
                daily_pnl = day_results['daily_pnl']
                daily_trades = day_results['trades_count']
                
                # Store daily results
                self.daily_pnl.append({
                    'date': date.date(),
                    'pnl': daily_pnl,
                    'capital': current_capital,
                    'trades': daily_trades
                })
                
                # Store equity curve
                self.equity_curve.append({
                    'date': date.date(),
                    'equity': current_capital
                })
                
                # Check if we should stop (daily loss limit)
                if daily_pnl <= -self.max_daily_loss:
                    logger.warning(f"Daily loss limit reached on {date.date()}")
                    break
                
                # Check if we should stop (daily profit target)
                if daily_pnl >= self.target_daily_profit:
                    logger.info(f"Daily profit target reached on {date.date()}")
                    break
            
            # Calculate final results
            results = self._calculate_results()
            
            logger.info(f"Backtest completed. Final capital: ${current_capital:.2f}")
            return results
            
        except Exception as e:
            logger.error(f"Error running backtest: {e}")
            return {}
    
    def _simulate_trading_day(self, date: datetime, pairs: List[str], 
                            current_capital: float) -> Dict:
        """Simulate trading for a single day"""
        try:
            daily_pnl = 0
            trades_count = 0
            
            # Generate hourly data points for the day
            for hour in range(24):
                current_time = date.replace(hour=hour, minute=0, second=0)
                
                # Skip non-trading hours (simplified)
                if hour < 6 or hour > 22:
                    continue
                
                # Get market data for this time
                market_data = self._get_historical_data_at_time(pairs, current_time)
                if not market_data:
                    continue
                
                # Run AI analysis
                ai_signals = self.ai_engine.score_pairs(market_data)
                
                # Process signals
                for pair, signal_data in ai_signals.items():
                    if (signal_data.get('confidence', 0) >= self.config['ai']['confidence_threshold'] and
                        signal_data.get('signal') != 'HOLD'):
                        
                        # Simulate trade execution
                        trade_result = self._simulate_trade(
                            pair, signal_data, current_time, current_capital
                        )
                        
                        if trade_result:
                            self.trades.append(trade_result)
                            daily_pnl += trade_result['pnl']
                            trades_count += 1
                            
                            # Update capital
                            current_capital += trade_result['pnl']
            
            return {
                'daily_pnl': daily_pnl,
                'trades_count': trades_count
            }
            
        except Exception as e:
            logger.error(f"Error simulating trading day: {e}")
            return {'daily_pnl': 0, 'trades_count': 0}
    
    def _get_historical_data_at_time(self, pairs: List[str], 
                                   timestamp: datetime) -> Dict[str, pd.DataFrame]:
        """Get historical data at specific timestamp"""
        try:
            market_data = {}
            
            for pair in pairs:
                # This would fetch actual historical data
                # For now, we'll generate synthetic data
                data = self._generate_synthetic_data(pair, timestamp)
                if not data.empty:
                    market_data[pair] = data
            
            return market_data
            
        except Exception as e:
            logger.error(f"Error getting historical data: {e}")
            return {}
    
    def _generate_synthetic_data(self, pair: str, timestamp: datetime) -> pd.DataFrame:
        """Generate synthetic market data for backtesting"""
        try:
            # Generate 100 bars of synthetic data
            periods = 100
            base_price = 1.1000 if 'EUR' in pair else 1.2000
            
            # Generate price series with some trend and volatility
            np.random.seed(hash(pair + str(timestamp)) % 2**32)
            returns = np.random.normal(0, 0.001, periods)
            prices = base_price * np.exp(np.cumsum(returns))
            
            # Create OHLCV data
            data = pd.DataFrame({
                'datetime': pd.date_range(
                    start=timestamp - timedelta(minutes=15*periods),
                    periods=periods,
                    freq='15min'
                ),
                'open': prices,
                'high': prices * (1 + np.abs(np.random.normal(0, 0.0005, periods))),
                'low': prices * (1 - np.abs(np.random.normal(0, 0.0005, periods))),
                'close': prices,
                'volume': np.random.randint(1000, 5000, periods)
            })
            
            # Calculate technical indicators
            data = self.data_fetcher.calculate_technical_indicators(data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error generating synthetic data: {e}")
            return pd.DataFrame()
    
    def _simulate_trade(self, pair: str, signal_data: Dict, 
                       timestamp: datetime, current_capital: float) -> Optional[Dict]:
        """Simulate a single trade execution"""
        try:
            # Check risk limits
            proposed_trade = {
                'symbol': pair,
                'volume': 0.1,
                'entry_price': 0,
                'risk_amount': current_capital * 0.01
            }
            
            is_allowed, reason = self.risk_manager.check_risk_limits(proposed_trade)
            if not is_allowed:
                return None
            
            # Generate trade parameters
            entry_price = 1.1000 + np.random.normal(0, 0.001)  # Synthetic price
            direction = signal_data.get('signal', 'BUY')
            
            # Calculate position size
            position_calc = self.risk_manager.calculate_position_size(
                pair, entry_price, entry_price * 0.99  # 1% stop loss
            )
            
            if position_calc['position_size'] <= 0:
                return None
            
            # Simulate price movement
            duration_hours = np.random.exponential(2)  # Average 2 hours
            price_change = np.random.normal(0, 0.002)  # Random price change
            
            if direction == 'BUY':
                exit_price = entry_price * (1 + price_change)
            else:
                exit_price = entry_price * (1 - price_change)
            
            # Calculate P&L
            if direction == 'BUY':
                pnl = (exit_price - entry_price) * position_calc['position_size'] * 100000
            else:
                pnl = (entry_price - exit_price) * position_calc['position_size'] * 100000
            
            # Add some randomness to make it more realistic
            if np.random.random() < 0.4:  # 40% chance of loss
                pnl = -abs(pnl)
            
            trade = {
                'trade_id': f"bt_{timestamp.strftime('%Y%m%d_%H%M%S')}_{pair}",
                'symbol': pair,
                'direction': direction,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'volume': position_calc['position_size'],
                'pnl': pnl,
                'entry_time': timestamp.isoformat(),
                'exit_time': (timestamp + timedelta(hours=duration_hours)).isoformat(),
                'duration_hours': duration_hours,
                'ai_confidence': signal_data.get('confidence', 0),
                'ai_signal_strength': signal_data.get('score', 0)
            }
            
            return trade
            
        except Exception as e:
            logger.error(f"Error simulating trade: {e}")
            return None
    
    def _calculate_results(self) -> Dict:
        """Calculate backtest results and metrics"""
        try:
            if not self.trades:
                return {'error': 'No trades executed'}
            
            trades_df = pd.DataFrame(self.trades)
            daily_df = pd.DataFrame(self.daily_pnl)
            equity_df = pd.DataFrame(self.equity_curve)
            
            # Basic metrics
            total_trades = len(trades_df)
            profitable_trades = len(trades_df[trades_df['pnl'] > 0])
            win_rate = profitable_trades / total_trades if total_trades > 0 else 0
            
            total_pnl = trades_df['pnl'].sum()
            avg_pnl = trades_df['pnl'].mean()
            max_win = trades_df['pnl'].max()
            max_loss = trades_df['pnl'].min()
            
            # Risk metrics
            equity_series = equity_df['equity']
            max_equity = equity_series.max()
            min_equity = equity_series.min()
            max_drawdown = (max_equity - min_equity) / max_equity if max_equity > 0 else 0
            
            # Sharpe ratio (simplified)
            if trades_df['pnl'].std() > 0:
                sharpe_ratio = trades_df['pnl'].mean() / trades_df['pnl'].std() * np.sqrt(252)
            else:
                sharpe_ratio = 0
            
            # Profit factor
            gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
            gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
            
            # Daily metrics
            total_days = len(daily_df)
            profitable_days = len(daily_df[daily_df['pnl'] > 0])
            daily_win_rate = profitable_days / total_days if total_days > 0 else 0
            
            # Final capital
            final_capital = self.initial_capital + total_pnl
            total_return = (final_capital - self.initial_capital) / self.initial_capital * 100
            
            results = {
                'summary': {
                    'initial_capital': self.initial_capital,
                    'final_capital': final_capital,
                    'total_return_pct': total_return,
                    'total_pnl': total_pnl,
                    'total_trades': total_trades,
                    'total_days': total_days
                },
                'performance': {
                    'win_rate': win_rate,
                    'daily_win_rate': daily_win_rate,
                    'avg_pnl': avg_pnl,
                    'max_win': max_win,
                    'max_loss': max_loss,
                    'profit_factor': profit_factor,
                    'sharpe_ratio': sharpe_ratio
                },
                'risk': {
                    'max_drawdown': max_drawdown,
                    'max_equity': max_equity,
                    'min_equity': min_equity
                },
                'trades': trades_df.to_dict('records'),
                'daily_pnl': daily_df.to_dict('records'),
                'equity_curve': equity_df.to_dict('records')
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Error calculating results: {e}")
            return {}
    
    def save_results(self, results: Dict, filename: str = None):
        """Save backtest results to file"""
        try:
            if filename is None:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"backtest_results_{timestamp}.json"
            
            import json
            with open(filename, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            
            logger.info(f"Results saved to {filename}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
    
    def generate_report(self, results: Dict) -> str:
        """Generate a text report of backtest results"""
        try:
            if 'error' in results:
                return f"Backtest Error: {results['error']}"
            
            summary = results['summary']
            performance = results['performance']
            risk = results['risk']
            
            report = f"""
AI Trading System Backtest Report
================================

SUMMARY
-------
Initial Capital: ${summary['initial_capital']:,.2f}
Final Capital: ${summary['final_capital']:,.2f}
Total Return: {summary['total_return_pct']:.2f}%
Total P&L: ${summary['total_pnl']:,.2f}
Total Trades: {summary['total_trades']:,}
Total Days: {summary['total_days']:,}

PERFORMANCE METRICS
-------------------
Win Rate: {performance['win_rate']:.2%}
Daily Win Rate: {performance['daily_win_rate']:.2%}
Average P&L: ${performance['avg_pnl']:.2f}
Max Win: ${performance['max_win']:.2f}
Max Loss: ${performance['max_loss']:.2f}
Profit Factor: {performance['profit_factor']:.2f}
Sharpe Ratio: {performance['sharpe_ratio']:.2f}

RISK METRICS
------------
Max Drawdown: {risk['max_drawdown']:.2%}
Max Equity: ${risk['max_equity']:,.2f}
Min Equity: ${risk['min_equity']:,.2f}

TRADE ANALYSIS
--------------
"""
            
            # Add trade analysis
            trades_df = pd.DataFrame(results['trades'])
            if not trades_df.empty:
                symbol_performance = trades_df.groupby('symbol')['pnl'].agg(['count', 'sum', 'mean'])
                report += "\nSymbol Performance:\n"
                for symbol, stats in symbol_performance.iterrows():
                    report += f"  {symbol}: {stats['count']} trades, ${stats['sum']:.2f} total, ${stats['mean']:.2f} avg\n"
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating report: {e}")
            return f"Error generating report: {e}"

# Example usage and testing
if __name__ == "__main__":
    # Initialize backtester
    backtester = Backtester()
    
    # Run backtest
    results = backtester.run_backtest(
        start_date='2024-01-01',
        end_date='2024-01-31',
        pairs=['EURUSD', 'GBPUSD']
    )
    
    if results:
        # Generate and print report
        report = backtester.generate_report(results)
        print(report)
        
        # Save results
        backtester.save_results(results)
    else:
        print("Backtest failed")
