"""
Risk Management System - Daily P&L Control and Risk Enforcement
Handles risk limits, position sizing, and trading halt conditions
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
import sqlite3
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RiskStatus(Enum):
    """Risk status enumeration"""
    NORMAL = "NORMAL"
    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT"
    DAILY_PROFIT_TARGET = "DAILY_PROFIT_TARGET"
    MAX_POSITIONS = "MAX_POSITIONS"
    INSUFFICIENT_MARGIN = "INSUFFICIENT_MARGIN"
    TRADING_HALTED = "TRADING_HALTED"

class RiskManager:
    """
    Comprehensive risk management system for the AI trading bot
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize risk management system"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Risk parameters
        self.capital = self.config['capital']
        self.max_daily_loss = self.config['max_daily_loss']
        self.target_daily_profit = self.config['target_daily_profit']
        self.max_concurrent_trades = self.config['max_concurrent_trades']
        self.risk_per_trade = self.config['risk_per_trade']
        
        # Risk configuration
        self.risk_config = self.config['risk']
        self.max_position_size = self.risk_config['max_position_size']
        self.trailing_stop_activation = self.risk_config['trailing_stop_activation']
        self.partial_tp_levels = self.risk_config['partial_tp_levels']
        self.max_slippage = self.risk_config['max_slippage']
        
        # Database path
        self.db_path = self.config['data']['database_path']
        
        # Current risk status
        self.risk_status = RiskStatus.NORMAL
        self.trading_halted = False
        self.halt_reason = ""
        
        # Daily tracking
        self.daily_start_balance = self.capital
        self.daily_pnl = 0.0
        self.daily_trades_count = 0
        self.daily_win_count = 0
        self.daily_loss_count = 0
        
        # Position tracking
        self.active_positions = {}
        self.max_drawdown = 0.0
        self.peak_balance = self.capital
        
        # Initialize database
        self._init_risk_database()
        
        # Load current day's data
        self._load_daily_data()
    
    def _init_risk_database(self):
        """Initialize risk management database tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create risk events table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    description TEXT,
                    balance REAL,
                    pnl REAL,
                    trades_count INTEGER,
                    risk_status TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create position tracking table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS position_tracking (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_id TEXT UNIQUE NOT NULL,
                    symbol TEXT NOT NULL,
                    position_size REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    current_price REAL,
                    unrealized_pnl REAL,
                    risk_amount REAL NOT NULL,
                    max_risk REAL NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create daily risk summary table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS daily_risk_summary (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT UNIQUE NOT NULL,
                    starting_balance REAL NOT NULL,
                    ending_balance REAL,
                    daily_pnl REAL,
                    max_drawdown REAL,
                    trades_count INTEGER,
                    win_rate REAL,
                    risk_events_count INTEGER,
                    trading_halted BOOLEAN,
                    halt_reason TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()
            conn.close()
            logger.info("Risk database initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing risk database: {e}")
    
    def _load_daily_data(self):
        """Load current day's risk data"""
        try:
            today = datetime.now().date().isoformat()
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get today's summary
            cursor.execute("""
                SELECT * FROM daily_risk_summary 
                WHERE date = ?
            """, (today,))
            
            result = cursor.fetchone()
            if result:
                self.daily_start_balance = result[2]  # starting_balance
                self.daily_pnl = result[4]  # daily_pnl
                self.daily_trades_count = result[6]  # trades_count
                self.daily_win_count = int(result[7] * result[6]) if result[7] else 0  # win_rate * trades_count
                self.daily_loss_count = self.daily_trades_count - self.daily_win_count
                self.trading_halted = bool(result[9])  # trading_halted
                self.halt_reason = result[10] or ""  # halt_reason
                
                if self.trading_halted:
                    self.risk_status = RiskStatus.TRADING_HALTED
            else:
                # Create new day entry
                self._create_daily_summary()
            
            conn.close()
            
        except Exception as e:
            logger.error(f"Error loading daily data: {e}")
            self._create_daily_summary()
    
    def _create_daily_summary(self):
        """Create new daily summary entry"""
        try:
            today = datetime.now().date().isoformat()
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO daily_risk_summary 
                (date, starting_balance, ending_balance, daily_pnl, max_drawdown, 
                 trades_count, win_rate, risk_events_count, trading_halted, halt_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (today, self.daily_start_balance, self.daily_start_balance, 0.0, 0.0,
                  0, 0.0, 0, False, ""))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error creating daily summary: {e}")
    
    def check_risk_limits(self, proposed_trade: Dict) -> Tuple[bool, str]:
        """
        Check if a proposed trade violates risk limits
        
        Args:
            proposed_trade: Dictionary with trade details
            
        Returns:
            Tuple of (is_allowed, reason)
        """
        try:
            # Check if trading is halted
            if self.trading_halted:
                return False, f"Trading halted: {self.halt_reason}"
            
            # Check daily loss limit
            if self.daily_pnl <= -self.max_daily_loss:
                self._halt_trading(RiskStatus.DAILY_LOSS_LIMIT, 
                                 f"Daily loss limit reached: {self.daily_pnl:.2f}")
                return False, "Daily loss limit reached"
            
            # Check daily profit target
            if self.daily_pnl >= self.target_daily_profit:
                self._halt_trading(RiskStatus.DAILY_PROFIT_TARGET, 
                                 f"Daily profit target reached: {self.daily_pnl:.2f}")
                return False, "Daily profit target reached"
            
            # Check maximum concurrent trades
            if len(self.active_positions) >= self.max_concurrent_trades:
                return False, f"Maximum concurrent trades reached: {self.max_concurrent_trades}"
            
            # Check position size limits
            symbol = proposed_trade.get('symbol', '')
            position_size = proposed_trade.get('volume', 0)
            risk_amount = proposed_trade.get('risk_amount', 0)
            
            # Calculate maximum allowed position size
            max_risk_amount = self.capital * self.risk_per_trade
            if risk_amount > max_risk_amount:
                return False, f"Risk amount exceeds limit: {risk_amount:.2f} > {max_risk_amount:.2f}"
            
            # Check maximum position size
            max_position_value = self.capital * self.max_position_size
            position_value = position_size * proposed_trade.get('entry_price', 0) * 100000  # Approximate
            if position_value > max_position_value:
                return False, f"Position size exceeds limit: {position_value:.2f} > {max_position_value:.2f}"
            
            # Check if symbol already has open position
            if symbol in [pos.get('symbol') for pos in self.active_positions.values()]:
                return False, f"Position already open for {symbol}"
            
            # Check margin requirements (simplified)
            current_balance = self.daily_start_balance + self.daily_pnl
            if current_balance < self.capital * 0.1:  # Minimum 10% of capital
                return False, "Insufficient margin"
            
            return True, "Risk check passed"
            
        except Exception as e:
            logger.error(f"Error checking risk limits: {e}")
            return False, f"Risk check error: {str(e)}"
    
    def calculate_position_size(self, symbol: str, entry_price: float, 
                              stop_loss: float, risk_percentage: float = None) -> Dict:
        """
        Calculate optimal position size based on risk management rules
        
        Args:
            symbol: Trading symbol
            entry_price: Entry price
            stop_loss: Stop loss price
            risk_percentage: Risk percentage (defaults to config value)
            
        Returns:
            Dictionary with position size details
        """
        try:
            if risk_percentage is None:
                risk_percentage = self.risk_per_trade
            
            # Calculate risk amount
            current_balance = self.daily_start_balance + self.daily_pnl
            risk_amount = current_balance * risk_percentage
            
            # Calculate stop loss distance
            stop_loss_distance = abs(entry_price - stop_loss)
            
            # Calculate position size (simplified for forex)
            # Assuming 1 lot = 100,000 units of base currency
            position_size = risk_amount / (stop_loss_distance * 100000)
            
            # Apply position size limits
            min_position = 0.01
            max_position = min(10.0, current_balance * self.max_position_size / (entry_price * 100000))
            
            position_size = max(min_position, min(position_size, max_position))
            
            # Round to 2 decimal places
            position_size = round(position_size, 2)
            
            return {
                'position_size': position_size,
                'risk_amount': risk_amount,
                'stop_loss_distance': stop_loss_distance,
                'risk_percentage': risk_percentage,
                'max_position_allowed': max_position,
                'min_position_allowed': min_position
            }
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return {
                'position_size': 0.01,
                'risk_amount': 0,
                'stop_loss_distance': 0,
                'risk_percentage': 0,
                'max_position_allowed': 0,
                'min_position_allowed': 0.01
            }
    
    def add_position(self, trade_id: str, symbol: str, position_size: float, 
                    entry_price: float, stop_loss: float, take_profit: float):
        """Add a new position to tracking"""
        try:
            current_balance = self.daily_start_balance + self.daily_pnl
            risk_amount = position_size * abs(entry_price - stop_loss) * 100000
            max_risk = current_balance * self.risk_per_trade
            
            position_data = {
                'trade_id': trade_id,
                'symbol': symbol,
                'position_size': position_size,
                'entry_price': entry_price,
                'current_price': entry_price,
                'unrealized_pnl': 0.0,
                'risk_amount': risk_amount,
                'max_risk': max_risk,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }
            
            self.active_positions[trade_id] = position_data
            
            # Store in database
            self._store_position(position_data)
            
            logger.info(f"Position added: {symbol} {position_size} lots")
            
        except Exception as e:
            logger.error(f"Error adding position: {e}")
    
    def update_position(self, trade_id: str, current_price: float):
        """Update position with current price"""
        try:
            if trade_id not in self.active_positions:
                return
            
            position = self.active_positions[trade_id]
            position['current_price'] = current_price
            
            # Calculate unrealized P&L
            if position['entry_price'] > 0:
                price_diff = current_price - position['entry_price']
                position['unrealized_pnl'] = price_diff * position['position_size'] * 100000
            else:
                position['unrealized_pnl'] = 0
            
            position['updated_at'] = datetime.now().isoformat()
            
            # Update database
            self._update_position_db(position)
            
        except Exception as e:
            logger.error(f"Error updating position {trade_id}: {e}")
    
    def close_position(self, trade_id: str, exit_price: float) -> Dict:
        """Close a position and update daily P&L"""
        try:
            if trade_id not in self.active_positions:
                return {'success': False, 'error': 'Position not found'}
            
            position = self.active_positions[trade_id]
            
            # Calculate final P&L
            price_diff = exit_price - position['entry_price']
            final_pnl = price_diff * position['position_size'] * 100000
            
            # Update daily P&L
            self.daily_pnl += final_pnl
            self.daily_trades_count += 1
            
            if final_pnl > 0:
                self.daily_win_count += 1
            else:
                self.daily_loss_count += 1
            
            # Update peak balance and drawdown
            current_balance = self.daily_start_balance + self.daily_pnl
            if current_balance > self.peak_balance:
                self.peak_balance = current_balance
            
            current_drawdown = self.peak_balance - current_balance
            if current_drawdown > self.max_drawdown:
                self.max_drawdown = current_drawdown
            
            # Remove from active positions
            del self.active_positions[trade_id]
            
            # Update database
            self._close_position_db(trade_id, exit_price, final_pnl)
            self._update_daily_summary()
            
            # Check if we need to halt trading
            self._check_daily_limits()
            
            logger.info(f"Position closed: {trade_id} P&L: {final_pnl:.2f}")
            
            return {
                'success': True,
                'trade_id': trade_id,
                'final_pnl': final_pnl,
                'daily_pnl': self.daily_pnl,
                'trades_count': self.daily_trades_count
            }
            
        except Exception as e:
            logger.error(f"Error closing position {trade_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def _check_daily_limits(self):
        """Check if daily limits have been reached"""
        try:
            # Check daily loss limit
            if self.daily_pnl <= -self.max_daily_loss:
                self._halt_trading(RiskStatus.DAILY_LOSS_LIMIT, 
                                 f"Daily loss limit reached: {self.daily_pnl:.2f}")
                return
            
            # Check daily profit target
            if self.daily_pnl >= self.target_daily_profit:
                self._halt_trading(RiskStatus.DAILY_PROFIT_TARGET, 
                                 f"Daily profit target reached: {self.daily_pnl:.2f}")
                return
            
        except Exception as e:
            logger.error(f"Error checking daily limits: {e}")
    
    def _halt_trading(self, status: RiskStatus, reason: str):
        """Halt trading due to risk limit breach"""
        try:
            self.trading_halted = True
            self.risk_status = status
            self.halt_reason = reason
            
            # Log risk event
            self._log_risk_event(status.value, reason)
            
            # Update daily summary
            self._update_daily_summary()
            
            logger.warning(f"Trading halted: {reason}")
            
        except Exception as e:
            logger.error(f"Error halting trading: {e}")
    
    def resume_trading(self):
        """Resume trading (typically at start of new day)"""
        try:
            self.trading_halted = False
            self.risk_status = RiskStatus.NORMAL
            self.halt_reason = ""
            
            # Reset daily tracking
            self.daily_start_balance = self.capital
            self.daily_pnl = 0.0
            self.daily_trades_count = 0
            self.daily_win_count = 0
            self.daily_loss_count = 0
            self.max_drawdown = 0.0
            self.peak_balance = self.capital
            
            # Create new daily summary
            self._create_daily_summary()
            
            logger.info("Trading resumed - new day started")
            
        except Exception as e:
            logger.error(f"Error resuming trading: {e}")
    
    def get_risk_summary(self) -> Dict:
        """Get comprehensive risk summary"""
        try:
            current_balance = self.daily_start_balance + self.daily_pnl
            win_rate = self.daily_win_count / self.daily_trades_count if self.daily_trades_count > 0 else 0
            
            return {
                'current_balance': current_balance,
                'daily_pnl': self.daily_pnl,
                'daily_trades_count': self.daily_trades_count,
                'win_rate': win_rate,
                'max_drawdown': self.max_drawdown,
                'active_positions': len(self.active_positions),
                'max_concurrent_trades': self.max_concurrent_trades,
                'risk_status': self.risk_status.value,
                'trading_halted': self.trading_halted,
                'halt_reason': self.halt_reason,
                'daily_loss_limit': self.max_daily_loss,
                'target_daily_profit': self.target_daily_profit,
                'remaining_loss_capacity': self.max_daily_loss + self.daily_pnl,
                'remaining_profit_capacity': self.target_daily_profit - self.daily_pnl
            }
            
        except Exception as e:
            logger.error(f"Error getting risk summary: {e}")
            return {}
    
    def _store_position(self, position_data: Dict):
        """Store position in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO position_tracking 
                (trade_id, symbol, position_size, entry_price, current_price, 
                 unrealized_pnl, risk_amount, max_risk, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                position_data['trade_id'],
                position_data['symbol'],
                position_data['position_size'],
                position_data['entry_price'],
                position_data['current_price'],
                position_data['unrealized_pnl'],
                position_data['risk_amount'],
                position_data['max_risk'],
                position_data['created_at'],
                position_data['updated_at']
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing position: {e}")
    
    def _update_position_db(self, position_data: Dict):
        """Update position in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE position_tracking 
                SET current_price = ?, unrealized_pnl = ?, updated_at = ?
                WHERE trade_id = ?
            """, (
                position_data['current_price'],
                position_data['unrealized_pnl'],
                position_data['updated_at'],
                position_data['trade_id']
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error updating position in database: {e}")
    
    def _close_position_db(self, trade_id: str, exit_price: float, final_pnl: float):
        """Close position in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                DELETE FROM position_tracking WHERE trade_id = ?
            """, (trade_id,))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error closing position in database: {e}")
    
    def _update_daily_summary(self):
        """Update daily summary in database"""
        try:
            today = datetime.now().date().isoformat()
            current_balance = self.daily_start_balance + self.daily_pnl
            win_rate = self.daily_win_count / self.daily_trades_count if self.daily_trades_count > 0 else 0
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                UPDATE daily_risk_summary 
                SET ending_balance = ?, daily_pnl = ?, max_drawdown = ?, 
                    trades_count = ?, win_rate = ?, trading_halted = ?, halt_reason = ?
                WHERE date = ?
            """, (
                current_balance, self.daily_pnl, self.max_drawdown,
                self.daily_trades_count, win_rate, self.trading_halted, self.halt_reason,
                today
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error updating daily summary: {e}")
    
    def _log_risk_event(self, event_type: str, description: str):
        """Log risk event to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO risk_events 
                (timestamp, event_type, description, balance, pnl, trades_count, risk_status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                event_type,
                description,
                self.daily_start_balance + self.daily_pnl,
                self.daily_pnl,
                self.daily_trades_count,
                self.risk_status.value
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error logging risk event: {e}")

# Example usage and testing
if __name__ == "__main__":
    # Initialize risk manager
    risk_manager = RiskManager()
    
    # Get risk summary
    summary = risk_manager.get_risk_summary()
    print("Risk Summary:", summary)
    
    # Test position size calculation
    position_calc = risk_manager.calculate_position_size('EURUSD', 1.1000, 1.0950)
    print("Position Calculation:", position_calc)
    
    # Test risk check
    proposed_trade = {
        'symbol': 'EURUSD',
        'volume': 0.1,
        'entry_price': 1.1000,
        'risk_amount': 10.0
    }
    
    is_allowed, reason = risk_manager.check_risk_limits(proposed_trade)
    print(f"Trade allowed: {is_allowed}, Reason: {reason}")
