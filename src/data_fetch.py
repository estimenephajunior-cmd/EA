"""
Data Layer - Market Data Fetching and Storage
Handles real-time and historical OHLCV data collection for multiple forex pairs
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import sqlite3
import yfinance as yf
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional, Tuple
import yaml
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MarketDataFetcher:
    """
    Centralized data fetching and storage for the AI trading system
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the data fetcher with configuration"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.forex_pairs = self.config['forex_pairs']
        self.timeframes = self.config['timeframes']
        self.db_path = self.config['data']['database_path']
        self.historical_path = self.config['data']['historical_data_path']
        
        # Ensure directories exist
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        os.makedirs(self.historical_path, exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        # MT5 connection status
        self.mt5_connected = False
        
    def _init_database(self):
        """Initialize SQLite database for storing market data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables for different timeframes
        for timeframe in self.timeframes:
            table_name = f"market_data_{timeframe.lower()}"
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    datetime TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, datetime)
                )
            """)
        
        # Create trade logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT UNIQUE NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL,
                stop_loss REAL,
                take_profit REAL,
                volume REAL NOT NULL,
                pnl REAL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                duration_minutes INTEGER,
                ai_confidence REAL,
                ai_signal_strength REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create daily P&L tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_pnl (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT UNIQUE NOT NULL,
                starting_balance REAL NOT NULL,
                ending_balance REAL,
                total_pnl REAL,
                trades_count INTEGER,
                win_rate REAL,
                max_drawdown REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")
    
    def connect_mt5(self) -> bool:
        """Establish connection to MetaTrader 5"""
        try:
            if not mt5.initialize():
                logger.error("MT5 initialization failed")
                return False
            
            # Login to MT5 (using demo credentials from config)
            mt5_config = self.config['mt5']
            if not mt5.login(
                login=mt5_config['login'],
                password=mt5_config['password'],
                server=mt5_config['server']
            ):
                logger.error("MT5 login failed")
                return False
            
            self.mt5_connected = True
            logger.info("Successfully connected to MT5")
            return True
            
        except Exception as e:
            logger.error(f"MT5 connection error: {e}")
            return False
    
    def disconnect_mt5(self):
        """Disconnect from MetaTrader 5"""
        if self.mt5_connected:
            mt5.shutdown()
            self.mt5_connected = False
            logger.info("Disconnected from MT5")
    
    def get_historical_data(self, symbol: str, timeframe: str, 
                          count: int = 1000) -> pd.DataFrame:
        """
        Fetch historical data for a specific symbol and timeframe
        
        Args:
            symbol: Trading pair symbol (e.g., 'EURUSD')
            timeframe: Timeframe ('M1', 'M5', 'M15', 'H1')
            count: Number of bars to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Convert timeframe to MT5 format
            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'H1': mt5.TIMEFRAME_H1
            }
            
            mt5_timeframe = tf_map.get(timeframe)
            if not mt5_timeframe:
                raise ValueError(f"Unsupported timeframe: {timeframe}")
            
            # Fetch data from MT5
            if self.mt5_connected:
                rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, count)
                if rates is None or len(rates) == 0:
                    logger.warning(f"No data received for {symbol} {timeframe}")
                    return pd.DataFrame()
                
                # Convert to DataFrame
                df = pd.DataFrame(rates)
                df['datetime'] = pd.to_datetime(df['time'], unit='s')
                df = df.rename(columns={
                    'time': 'timestamp',
                    'tick_volume': 'volume'
                })
                
                # Store in database
                self._store_data_to_db(df, symbol, timeframe)
                
                return df[['datetime', 'open', 'high', 'low', 'close', 'volume']]
            
            else:
                logger.warning("MT5 not connected, using fallback data source")
                return self._get_fallback_data(symbol, timeframe, count)
                
        except Exception as e:
            logger.error(f"Error fetching historical data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _get_fallback_data(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Fallback data source using yfinance for testing"""
        try:
            # Convert forex symbol for yfinance
            yf_symbol = symbol.replace('USD', '=X')
            
            # Calculate period based on timeframe and count
            if timeframe == 'M1':
                period = f"{count//60}d" if count > 60 else "1d"
            elif timeframe == 'M5':
                period = f"{count//12}d" if count > 12 else "1d"
            elif timeframe == 'M15':
                period = f"{count//4}d" if count > 4 else "1d"
            else:  # H1
                period = f"{count}d"
            
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(period=period, interval=timeframe.lower())
            
            if df.empty:
                logger.warning(f"No fallback data available for {symbol}")
                return pd.DataFrame()
            
            # Resample to exact count
            df = df.tail(count)
            df = df.reset_index()
            df['datetime'] = df['Datetime'] if 'Datetime' in df.columns else df.index
            df['volume'] = 0  # yfinance doesn't provide volume for forex
            
            return df[['datetime', 'Open', 'High', 'Low', 'Close', 'volume']].rename(columns={
                'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close'
            })
            
        except Exception as e:
            logger.error(f"Fallback data fetch failed for {symbol}: {e}")
            return pd.DataFrame()
    
    def _store_data_to_db(self, df: pd.DataFrame, symbol: str, timeframe: str):
        """Store market data to SQLite database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            table_name = f"market_data_{timeframe.lower()}"
            
            for _, row in df.iterrows():
                cursor.execute(f"""
                    INSERT OR REPLACE INTO {table_name} 
                    (symbol, datetime, open, high, low, close, volume)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    symbol,
                    row['datetime'].strftime('%Y-%m-%d %H:%M:%S'),
                    row['open'],
                    row['high'],
                    row['low'],
                    row['close'],
                    row['volume']
                ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing data to database: {e}")
    
    def get_latest_data(self, symbol: str, timeframe: str, 
                       count: int = 100) -> pd.DataFrame:
        """Get latest market data for a symbol"""
        return self.get_historical_data(symbol, timeframe, count)
    
    def get_all_pairs_data(self, timeframe: str = 'M15', 
                          count: int = 100) -> Dict[str, pd.DataFrame]:
        """Fetch data for all configured forex pairs"""
        data = {}
        
        for pair in self.forex_pairs:
            logger.info(f"Fetching data for {pair}")
            df = self.get_latest_data(pair, timeframe, count)
            if not df.empty:
                data[pair] = df
            else:
                logger.warning(f"No data available for {pair}")
        
        return data
    
    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for the given DataFrame
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with additional technical indicators
        """
        if df.empty:
            return df
        
        try:
            # Ensure we have enough data
            if len(df) < 20:
                logger.warning("Insufficient data for technical indicators")
                return df
            
            # Calculate basic indicators
            df = df.copy()
            
            # Simple Moving Averages
            df['sma_20'] = df['close'].rolling(window=20).mean()
            df['sma_50'] = df['close'].rolling(window=50).mean()
            
            # Exponential Moving Averages
            df['ema_12'] = df['close'].ewm(span=12).mean()
            df['ema_26'] = df['close'].ewm(span=26).mean()
            
            # MACD
            df['macd'] = df['ema_12'] - df['ema_26']
            df['macd_signal'] = df['macd'].ewm(span=9).mean()
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            
            # RSI
            delta = df['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['rsi'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            df['bb_middle'] = df['close'].rolling(window=20).mean()
            bb_std = df['close'].rolling(window=20).std()
            df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
            df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
            df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
            
            # Average True Range (ATR)
            high_low = df['high'] - df['low']
            high_close = np.abs(df['high'] - df['close'].shift())
            low_close = np.abs(df['low'] - df['close'].shift())
            true_range = np.maximum(high_low, np.maximum(high_close, low_close))
            df['atr'] = true_range.rolling(window=14).mean()
            
            # Volatility (standard deviation of returns)
            df['returns'] = df['close'].pct_change()
            df['volatility'] = df['returns'].rolling(window=20).std() * np.sqrt(252)
            
            # Price momentum
            df['momentum'] = df['close'] / df['close'].shift(10) - 1
            
            # Candle patterns
            df['body_size'] = abs(df['close'] - df['open'])
            df['upper_shadow'] = df['high'] - np.maximum(df['open'], df['close'])
            df['lower_shadow'] = np.minimum(df['open'], df['close']) - df['low']
            df['total_range'] = df['high'] - df['low']
            df['body_ratio'] = df['body_size'] / df['total_range']
            
            # Trend strength
            df['trend_strength'] = abs(df['close'] - df['sma_20']) / df['atr']
            
            return df
            
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return df
    
    def get_market_overview(self) -> Dict[str, Dict]:
        """
        Get a comprehensive market overview for all pairs
        
        Returns:
            Dictionary with market data and indicators for each pair
        """
        overview = {}
        
        for pair in self.forex_pairs:
            try:
                df = self.get_latest_data(pair, 'M15', 100)
                if not df.empty:
                    df_with_indicators = self.calculate_technical_indicators(df)
                    latest = df_with_indicators.iloc[-1]
                    
                    overview[pair] = {
                        'current_price': latest['close'],
                        'rsi': latest.get('rsi', 50),
                        'atr': latest.get('atr', 0),
                        'volatility': latest.get('volatility', 0),
                        'momentum': latest.get('momentum', 0),
                        'trend_strength': latest.get('trend_strength', 0),
                        'bb_position': self._get_bb_position(latest),
                        'macd_signal': latest.get('macd', 0) - latest.get('macd_signal', 0),
                        'last_update': datetime.now().isoformat()
                    }
                else:
                    overview[pair] = {'error': 'No data available'}
                    
            except Exception as e:
                logger.error(f"Error getting market overview for {pair}: {e}")
                overview[pair] = {'error': str(e)}
        
        return overview
    
    def _get_bb_position(self, row: pd.Series) -> str:
        """Determine position within Bollinger Bands"""
        try:
            if pd.isna(row.get('bb_upper')) or pd.isna(row.get('bb_lower')):
                return 'unknown'
            
            price = row['close']
            upper = row['bb_upper']
            lower = row['bb_lower']
            
            if price > upper:
                return 'above_upper'
            elif price < lower:
                return 'below_lower'
            else:
                return 'within_bands'
        except:
            return 'unknown'
    
    def log_trade(self, trade_data: Dict):
        """Log trade execution data to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT OR REPLACE INTO trade_logs 
                (trade_id, symbol, direction, entry_price, exit_price, stop_loss, 
                 take_profit, volume, pnl, entry_time, exit_time, duration_minutes,
                 ai_confidence, ai_signal_strength)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade_data.get('trade_id'),
                trade_data.get('symbol'),
                trade_data.get('direction'),
                trade_data.get('entry_price'),
                trade_data.get('exit_price'),
                trade_data.get('stop_loss'),
                trade_data.get('take_profit'),
                trade_data.get('volume'),
                trade_data.get('pnl'),
                trade_data.get('entry_time'),
                trade_data.get('exit_time'),
                trade_data.get('duration_minutes'),
                trade_data.get('ai_confidence'),
                trade_data.get('ai_signal_strength')
            ))
            
            conn.commit()
            conn.close()
            logger.info(f"Trade logged: {trade_data.get('trade_id')}")
            
        except Exception as e:
            logger.error(f"Error logging trade: {e}")
    
    def get_trade_history(self, days: int = 30) -> pd.DataFrame:
        """Get trade history for analysis"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = """
                SELECT * FROM trade_logs 
                WHERE entry_time >= datetime('now', '-{} days')
                ORDER BY entry_time DESC
            """.format(days)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching trade history: {e}")
            return pd.DataFrame()

# Example usage and testing
if __name__ == "__main__":
    # Initialize data fetcher
    fetcher = MarketDataFetcher()
    
    # Connect to MT5
    if fetcher.connect_mt5():
        print("MT5 connected successfully")
        
        # Fetch data for EURUSD
        eur_data = fetcher.get_historical_data('EURUSD', 'M15', 100)
        print(f"Fetched {len(eur_data)} bars for EURUSD")
        
        # Calculate indicators
        eur_data_with_indicators = fetcher.calculate_technical_indicators(eur_data)
        print("Technical indicators calculated")
        
        # Get market overview
        overview = fetcher.get_market_overview()
        print("Market overview generated")
        
        # Disconnect
        fetcher.disconnect_mt5()
    else:
        print("MT5 connection failed, using fallback data")
        eur_data = fetcher.get_historical_data('EURUSD', 'M15', 100)
        print(f"Fetched {len(eur_data)} bars using fallback data")
