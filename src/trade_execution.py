"""
Trade Execution Layer - MT5 Integration and Order Management
Handles automated trade execution, order management, and position tracking
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
import time
import uuid
from enum import Enum

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OrderType(Enum):
    """Order type enumeration"""
    BUY = "BUY"
    SELL = "SELL"
    BUY_LIMIT = "BUY_LIMIT"
    SELL_LIMIT = "SELL_LIMIT"
    BUY_STOP = "BUY_STOP"
    SELL_STOP = "SELL_STOP"

class OrderStatus(Enum):
    """Order status enumeration"""
    PENDING = "PENDING"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"

class TradeExecution:
    """
    Handles trade execution and order management through MT5
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize trade execution system"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.mt5_config = self.config['mt5']
        self.risk_config = self.config['risk']
        self.orb_config = self.config['orb']
        
        # Connection status
        self.connected = False
        
        # Active trades tracking
        self.active_trades = {}
        self.trade_history = []
        
        # ORB tracking
        self.orb_ranges = {}
        self.session_start_times = {}
        
        # Initialize MT5 connection
        self._connect_mt5()
    
    def _connect_mt5(self) -> bool:
        """Establish connection to MetaTrader 5"""
        try:
            if not mt5.initialize():
                logger.error("MT5 initialization failed")
                return False
            
            # Login to MT5
            if not mt5.login(
                login=self.mt5_config['login'],
                password=self.mt5_config['password'],
                server=self.mt5_config['server']
            ):
                logger.error("MT5 login failed")
                return False
            
            # Verify connection
            account_info = mt5.account_info()
            if account_info is None:
                logger.error("Failed to get account info")
                return False
            
            self.connected = True
            logger.info(f"Connected to MT5 - Account: {account_info.login}, Balance: {account_info.balance}")
            return True
            
        except Exception as e:
            logger.error(f"MT5 connection error: {e}")
            return False
    
    def disconnect_mt5(self):
        """Disconnect from MetaTrader 5"""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")
    
    def get_account_info(self) -> Dict:
        """Get current account information"""
        try:
            if not self.connected:
                return {}
            
            account_info = mt5.account_info()
            if account_info is None:
                return {}
            
            return {
                'login': account_info.login,
                'balance': account_info.balance,
                'equity': account_info.equity,
                'margin': account_info.margin,
                'free_margin': account_info.margin_free,
                'margin_level': account_info.margin_level,
                'currency': account_info.currency,
                'leverage': account_info.leverage,
                'profit': account_info.profit
            }
            
        except Exception as e:
            logger.error(f"Error getting account info: {e}")
            return {}
    
    def get_symbol_info(self, symbol: str) -> Dict:
        """Get symbol information"""
        try:
            if not self.connected:
                return {}
            
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return {}
            
            return {
                'name': symbol_info.name,
                'bid': symbol_info.bid,
                'ask': symbol_info.ask,
                'spread': symbol_info.spread,
                'digits': symbol_info.digits,
                'point': symbol_info.point,
                'trade_mode': symbol_info.trade_mode,
                'trade_stops_level': symbol_info.trade_stops_level,
                'trade_freeze_level': symbol_info.trade_freeze_level,
                'volume_min': symbol_info.volume_min,
                'volume_max': symbol_info.volume_max,
                'volume_step': symbol_info.volume_step
            }
            
        except Exception as e:
            logger.error(f"Error getting symbol info for {symbol}: {e}")
            return {}
    
    def calculate_position_size(self, symbol: str, risk_amount: float, 
                              stop_loss_distance: float) -> float:
        """
        Calculate position size based on risk management
        
        Args:
            symbol: Trading symbol
            risk_amount: Amount to risk in account currency
            stop_loss_distance: Distance to stop loss in price units
            
        Returns:
            Position size in lots
        """
        try:
            symbol_info = self.get_symbol_info(symbol)
            if not symbol_info:
                return 0.0
            
            account_info = self.get_account_info()
            if not account_info:
                return 0.0
            
            # Get current price
            current_price = symbol_info['ask'] if symbol_info['ask'] > 0 else symbol_info['bid']
            
            # Calculate pip value
            pip_value = symbol_info['point'] * 10  # Most pairs have 4-5 digits
            if symbol_info['digits'] == 3 or symbol_info['digits'] == 5:
                pip_value = symbol_info['point'] * 10
            else:
                pip_value = symbol_info['point']
            
            # Calculate position size
            # Position size = Risk amount / (Stop loss distance * Pip value)
            position_size = risk_amount / (stop_loss_distance * pip_value)
            
            # Apply position size limits
            min_volume = symbol_info.get('volume_min', 0.01)
            max_volume = symbol_info.get('volume_max', 100.0)
            volume_step = symbol_info.get('volume_step', 0.01)
            
            # Round to volume step
            position_size = round(position_size / volume_step) * volume_step
            
            # Ensure within limits
            position_size = max(min_volume, min(position_size, max_volume))
            
            # Apply maximum risk per trade
            max_risk_per_trade = account_info['balance'] * self.risk_config['max_position_size']
            max_position_by_risk = max_risk_per_trade / (stop_loss_distance * pip_value)
            position_size = min(position_size, max_position_by_risk)
            
            return position_size
            
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0.0
    
    def execute_trade(self, symbol: str, order_type: OrderType, 
                     entry_price: float, stop_loss: float, take_profit: float,
                     volume: float, comment: str = "") -> Dict:
        """
        Execute a trade order
        
        Args:
            symbol: Trading symbol
            order_type: Type of order
            entry_price: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price
            volume: Position size in lots
            comment: Order comment
            
        Returns:
            Dictionary with order result
        """
        try:
            if not self.connected:
                return {'success': False, 'error': 'Not connected to MT5'}
            
            # Get symbol info
            symbol_info = self.get_symbol_info(symbol)
            if not symbol_info:
                return {'success': False, 'error': f'Symbol {symbol} not found'}
            
            # Prepare order request
            if order_type == OrderType.BUY:
                action = mt5.ORDER_TYPE_BUY
                price = symbol_info['ask']
            elif order_type == OrderType.SELL:
                action = mt5.ORDER_TYPE_SELL
                price = symbol_info['bid']
            else:
                return {'success': False, 'error': f'Unsupported order type: {order_type}'}
            
            # Create order request
            request = {
                "action": action,
                "symbol": symbol,
                "volume": volume,
                "type": action,
                "price": price,
                "sl": stop_loss,
                "tp": take_profit,
                "deviation": self.mt5_config.get('timeout', 10000),
                "magic": 123456,  # Magic number for identification
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Send order
            result = mt5.order_send(request)
            
            if result is None:
                return {'success': False, 'error': 'Order send failed'}
            
            # Process result
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                return {
                    'success': False,
                    'error': f'Order failed: {result.retcode} - {result.comment}',
                    'retcode': result.retcode
                }
            
            # Create trade record
            trade_id = str(uuid.uuid4())
            trade_record = {
                'trade_id': trade_id,
                'symbol': symbol,
                'order_type': order_type.value,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'volume': volume,
                'status': OrderStatus.FILLED.value,
                'entry_time': datetime.now().isoformat(),
                'comment': comment,
                'mt5_ticket': result.order,
                'retcode': result.retcode
            }
            
            # Add to active trades
            self.active_trades[trade_id] = trade_record
            
            logger.info(f"Trade executed: {symbol} {order_type.value} {volume} lots at {entry_price}")
            
            return {
                'success': True,
                'trade_id': trade_id,
                'mt5_ticket': result.order,
                'retcode': result.retcode,
                'trade_record': trade_record
            }
            
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
            return {'success': False, 'error': str(e)}
    
    def close_trade(self, trade_id: str, price: Optional[float] = None) -> Dict:
        """
        Close an active trade
        
        Args:
            trade_id: Trade ID to close
            price: Optional closing price (None for market close)
            
        Returns:
            Dictionary with close result
        """
        try:
            if trade_id not in self.active_trades:
                return {'success': False, 'error': 'Trade not found'}
            
            trade = self.active_trades[trade_id]
            
            # Get current positions
            positions = mt5.positions_get(symbol=trade['symbol'])
            if not positions:
                return {'success': False, 'error': 'Position not found in MT5'}
            
            # Find matching position
            position = None
            for pos in positions:
                if pos.ticket == trade.get('mt5_ticket'):
                    position = pos
                    break
            
            if not position:
                return {'success': False, 'error': 'Matching position not found'}
            
            # Prepare close request
            if position.type == mt5.ORDER_TYPE_BUY:
                action = mt5.ORDER_TYPE_SELL
                close_price = position.bid
            else:
                action = mt5.ORDER_TYPE_BUY
                close_price = position.ask
            
            if price is not None:
                close_price = price
            
            request = {
                "action": action,
                "symbol": trade['symbol'],
                "volume": position.volume,
                "type": action,
                "position": position.ticket,
                "price": close_price,
                "deviation": self.mt5_config.get('timeout', 10000),
                "magic": 123456,
                "comment": f"Close {trade_id}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Send close order
            result = mt5.order_send(request)
            
            if result is None:
                return {'success': False, 'error': 'Close order send failed'}
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                return {
                    'success': False,
                    'error': f'Close order failed: {result.retcode} - {result.comment}',
                    'retcode': result.retcode
                }
            
            # Update trade record
            trade['exit_price'] = close_price
            trade['exit_time'] = datetime.now().isoformat()
            trade['status'] = OrderStatus.FILLED.value
            
            # Calculate P&L
            if position.type == mt5.ORDER_TYPE_BUY:
                pnl = (close_price - trade['entry_price']) * position.volume * 100000
            else:
                pnl = (trade['entry_price'] - close_price) * position.volume * 100000
            
            trade['pnl'] = pnl
            
            # Move to history
            self.trade_history.append(trade)
            del self.active_trades[trade_id]
            
            logger.info(f"Trade closed: {trade_id} P&L: {pnl:.2f}")
            
            return {
                'success': True,
                'trade_id': trade_id,
                'pnl': pnl,
                'close_price': close_price,
                'retcode': result.retcode
            }
            
        except Exception as e:
            logger.error(f"Error closing trade {trade_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def update_stop_loss(self, trade_id: str, new_stop_loss: float) -> Dict:
        """Update stop loss for an active trade"""
        try:
            if trade_id not in self.active_trades:
                return {'success': False, 'error': 'Trade not found'}
            
            trade = self.active_trades[trade_id]
            
            # Get current position
            positions = mt5.positions_get(symbol=trade['symbol'])
            position = None
            for pos in positions:
                if pos.ticket == trade.get('mt5_ticket'):
                    position = pos
                    break
            
            if not position:
                return {'success': False, 'error': 'Position not found'}
            
            # Prepare modify request
            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": trade['symbol'],
                "position": position.ticket,
                "sl": new_stop_loss,
                "tp": trade['take_profit']
            }
            
            # Send modify order
            result = mt5.order_send(request)
            
            if result is None:
                return {'success': False, 'error': 'Modify order send failed'}
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                return {
                    'success': False,
                    'error': f'Modify order failed: {result.retcode} - {result.comment}',
                    'retcode': result.retcode
                }
            
            # Update trade record
            trade['stop_loss'] = new_stop_loss
            
            logger.info(f"Stop loss updated for {trade_id}: {new_stop_loss}")
            
            return {
                'success': True,
                'trade_id': trade_id,
                'new_stop_loss': new_stop_loss,
                'retcode': result.retcode
            }
            
        except Exception as e:
            logger.error(f"Error updating stop loss for {trade_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def get_active_trades(self) -> List[Dict]:
        """Get list of active trades"""
        return list(self.active_trades.values())
    
    def get_trade_history(self) -> List[Dict]:
        """Get trade history"""
        return self.trade_history
    
    def check_orb_breakout(self, symbol: str, current_time: datetime) -> Dict:
        """
        Check for Opening Range Breakout (ORB) pattern
        
        Args:
            symbol: Trading symbol
            current_time: Current time
            
        Returns:
            Dictionary with ORB analysis
        """
        try:
            # Check if we're in a new session
            session_key = f"{symbol}_{current_time.date()}"
            
            if session_key not in self.orb_ranges:
                # Start new ORB session
                self.orb_ranges[session_key] = {
                    'high': None,
                    'low': None,
                    'start_time': current_time,
                    'breakout_detected': False,
                    'breakout_direction': None
                }
                self.session_start_times[session_key] = current_time
            
            orb_data = self.orb_ranges[session_key]
            session_duration = current_time - self.session_start_times[session_key]
            
            # Check if we're still in ORB period
            if session_duration.total_seconds() < self.orb_config['range_minutes'] * 60:
                # Update ORB range
                symbol_info = self.get_symbol_info(symbol)
                if symbol_info:
                    current_price = (symbol_info['bid'] + symbol_info['ask']) / 2
                    
                    if orb_data['high'] is None or current_price > orb_data['high']:
                        orb_data['high'] = current_price
                    
                    if orb_data['low'] is None or current_price < orb_data['low']:
                        orb_data['low'] = current_price
                
                return {
                    'in_orb_period': True,
                    'orb_high': orb_data['high'],
                    'orb_low': orb_data['low'],
                    'breakout_detected': False,
                    'time_remaining': self.orb_config['range_minutes'] * 60 - session_duration.total_seconds()
                }
            
            else:
                # ORB period ended, check for breakout
                if not orb_data['breakout_detected']:
                    symbol_info = self.get_symbol_info(symbol)
                    if symbol_info:
                        current_price = (symbol_info['bid'] + symbol_info['ask']) / 2
                        
                        # Check for breakout
                        if current_price > orb_data['high']:
                            orb_data['breakout_detected'] = True
                            orb_data['breakout_direction'] = 'UP'
                        elif current_price < orb_data['low']:
                            orb_data['breakout_detected'] = True
                            orb_data['breakout_direction'] = 'DOWN'
                
                return {
                    'in_orb_period': False,
                    'orb_high': orb_data['high'],
                    'orb_low': orb_data['low'],
                    'breakout_detected': orb_data['breakout_detected'],
                    'breakout_direction': orb_data['breakout_direction']
                }
            
        except Exception as e:
            logger.error(f"Error checking ORB breakout for {symbol}: {e}")
            return {
                'in_orb_period': False,
                'orb_high': None,
                'orb_low': None,
                'breakout_detected': False,
                'breakout_direction': None
            }
    
    def apply_trailing_stop(self, trade_id: str, trailing_distance: float) -> Dict:
        """
        Apply trailing stop to a trade
        
        Args:
            trade_id: Trade ID
            trailing_distance: Distance for trailing stop in pips
            
        Returns:
            Dictionary with result
        """
        try:
            if trade_id not in self.active_trades:
                return {'success': False, 'error': 'Trade not found'}
            
            trade = self.active_trades[trade_id]
            
            # Get current position
            positions = mt5.positions_get(symbol=trade['symbol'])
            position = None
            for pos in positions:
                if pos.ticket == trade.get('mt5_ticket'):
                    position = pos
                    break
            
            if not position:
                return {'success': False, 'error': 'Position not found'}
            
            # Get current price
            symbol_info = self.get_symbol_info(trade['symbol'])
            if not symbol_info:
                return {'success': False, 'error': 'Symbol info not available'}
            
            current_price = symbol_info['ask'] if position.type == mt5.ORDER_TYPE_BUY else symbol_info['bid']
            
            # Calculate new stop loss
            if position.type == mt5.ORDER_TYPE_BUY:
                new_stop_loss = current_price - trailing_distance * symbol_info['point'] * 10
                # Only update if new stop loss is better (higher)
                if new_stop_loss > trade['stop_loss']:
                    return self.update_stop_loss(trade_id, new_stop_loss)
            else:
                new_stop_loss = current_price + trailing_distance * symbol_info['point'] * 10
                # Only update if new stop loss is better (lower)
                if new_stop_loss < trade['stop_loss']:
                    return self.update_stop_loss(trade_id, new_stop_loss)
            
            return {'success': True, 'message': 'Trailing stop not updated - current stop is better'}
            
        except Exception as e:
            logger.error(f"Error applying trailing stop for {trade_id}: {e}")
            return {'success': False, 'error': str(e)}
    
    def get_daily_pnl(self) -> Dict:
        """Get daily P&L summary"""
        try:
            today = datetime.now().date()
            daily_trades = [t for t in self.trade_history 
                          if datetime.fromisoformat(t['exit_time']).date() == today]
            
            total_pnl = sum(t.get('pnl', 0) for t in daily_trades)
            win_trades = [t for t in daily_trades if t.get('pnl', 0) > 0]
            loss_trades = [t for t in daily_trades if t.get('pnl', 0) < 0]
            
            return {
                'date': today.isoformat(),
                'total_pnl': total_pnl,
                'trades_count': len(daily_trades),
                'win_trades': len(win_trades),
                'loss_trades': len(loss_trades),
                'win_rate': len(win_trades) / len(daily_trades) if daily_trades else 0,
                'active_trades': len(self.active_trades)
            }
            
        except Exception as e:
            logger.error(f"Error calculating daily P&L: {e}")
            return {
                'date': datetime.now().date().isoformat(),
                'total_pnl': 0,
                'trades_count': 0,
                'win_trades': 0,
                'loss_trades': 0,
                'win_rate': 0,
                'active_trades': 0
            }

# Example usage and testing
if __name__ == "__main__":
    # Initialize trade execution
    executor = TradeExecution()
    
    if executor.connected:
        print("MT5 connected successfully")
        
        # Get account info
        account_info = executor.get_account_info()
        print(f"Account Balance: {account_info.get('balance', 0)}")
        
        # Get symbol info
        symbol_info = executor.get_symbol_info('EURUSD')
        print(f"EURUSD Info: {symbol_info}")
        
        # Check ORB breakout
        orb_analysis = executor.check_orb_breakout('EURUSD', datetime.now())
        print(f"ORB Analysis: {orb_analysis}")
        
        # Get daily P&L
        daily_pnl = executor.get_daily_pnl()
        print(f"Daily P&L: {daily_pnl}")
        
        # Disconnect
        executor.disconnect_mt5()
    else:
        print("Failed to connect to MT5")
