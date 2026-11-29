"""
Setup script for AI Trading System
Handles installation, configuration, and initial setup
"""

import os
import sys
import subprocess
import yaml
import sqlite3
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingSystemSetup:
    """Setup and configuration manager for the AI trading system"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.config_path = self.project_root / "config.yaml"
        self.db_path = self.project_root / "data" / "trading.db"
        
    def run_setup(self):
        """Run the complete setup process"""
        try:
            logger.info("Starting AI Trading System setup...")
            
            # Step 1: Check Python version
            self.check_python_version()
            
            # Step 2: Install dependencies
            self.install_dependencies()
            
            # Step 3: Create directories
            self.create_directories()
            
            # Step 4: Initialize database
            self.initialize_database()
            
            # Step 5: Create default config
            self.create_default_config()
            
            # Step 6: Test installation
            self.test_installation()
            
            logger.info("Setup completed successfully!")
            self.print_next_steps()
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            sys.exit(1)
    
    def check_python_version(self):
        """Check if Python version is compatible"""
        logger.info("Checking Python version...")
        
        if sys.version_info < (3, 8):
            logger.error("Python 3.8 or higher is required")
            sys.exit(1)
        
        logger.info(f"Python {sys.version_info.major}.{sys.version_info.minor} detected - OK")
    
    def install_dependencies(self):
        """Install required Python packages"""
        logger.info("Installing dependencies...")
        
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            logger.error("requirements.txt not found")
            sys.exit(1)
        
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-r", str(requirements_file)
            ])
            logger.info("Dependencies installed successfully")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to install dependencies: {e}")
            sys.exit(1)
    
    def create_directories(self):
        """Create necessary directories"""
        logger.info("Creating directories...")
        
        directories = [
            "data",
            "data/historical",
            "data/logs",
            "models",
            "tests"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created directory: {directory}")
    
    def initialize_database(self):
        """Initialize SQLite database"""
        logger.info("Initializing database...")
        
        try:
            # Ensure data directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Create database connection
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            
            # Create tables
            self.create_tables(cursor)
            
            conn.commit()
            conn.close()
            
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            sys.exit(1)
    
    def create_tables(self, cursor):
        """Create database tables"""
        # Market data tables
        for timeframe in ['m1', 'm5', 'm15', 'h1']:
            cursor.execute(f"""
                CREATE TABLE IF NOT EXISTS market_data_{timeframe} (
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
        
        # Trade logs table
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
        
        # Daily P&L table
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
        
        # Risk events table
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
        
        # Position tracking table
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
        
        # Trade analyses table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trade_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_id TEXT UNIQUE NOT NULL,
                symbol TEXT NOT NULL,
                profitable BOOLEAN NOT NULL,
                pnl REAL NOT NULL,
                duration_minutes INTEGER,
                ai_confidence REAL,
                ai_signal_strength REAL,
                risk_reward_ratio REAL,
                pnl_per_minute REAL,
                market_volatility REAL,
                market_trend_strength REAL,
                market_volume REAL,
                market_rsi REAL,
                market_atr REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Model performance history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_performance_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                cv_mean REAL,
                cv_std REAL,
                sample_size INTEGER,
                retrain_count INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
    
    def create_default_config(self):
        """Create default configuration file"""
        logger.info("Creating default configuration...")
        
        if self.config_path.exists():
            logger.info("Configuration file already exists, skipping...")
            return
        
        default_config = {
            'capital': 10000,
            'max_daily_loss': 100,
            'target_daily_profit': 150,
            'max_concurrent_trades': 3,
            'risk_per_trade': 0.01,
            
            'forex_pairs': [
                'EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD'
            ],
            
            'timeframes': ['M1', 'M5', 'M15', 'H1'],
            
            'ai': {
                'model_type': 'gradient_boosted_trees',
                'retrain_frequency': 100,
                'confidence_threshold': 0.7,
                'lookback_periods': 100
            },
            
            'orb': {
                'range_minutes': 15,
                'breakout_confirmation_candles': 2,
                'min_breakout_strength': 0.5
            },
            
            'risk': {
                'max_position_size': 0.02,
                'trailing_stop_activation': 0.5,
                'partial_tp_levels': [0.5, 0.8],
                'max_slippage': 3
            },
            
            'data': {
                'database_path': 'data/trading.db',
                'historical_data_path': 'data/historical/',
                'logs_path': 'data/logs/',
                'models_path': 'models/'
            },
            
            'mt5': {
                'server': 'YourBroker-Demo',
                'login': 12345678,
                'password': 'your_password',
                'timeout': 10000
            },
            
            'dashboard': {
                'host': 'localhost',
                'port': 8501,
                'refresh_interval': 1
            }
        }
        
        with open(self.config_path, 'w') as f:
            yaml.dump(default_config, f, default_flow_style=False)
        
        logger.info("Default configuration created")
    
    def test_installation(self):
        """Test if installation is working"""
        logger.info("Testing installation...")
        
        try:
            # Test imports
            import pandas as pd
            import numpy as np
            import sklearn
            import streamlit as st
            import plotly.graph_objects as go
            
            logger.info("All required packages imported successfully")
            
            # Test database connection
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()
            conn.close()
            
            logger.info(f"Database connection successful - {len(tables)} tables found")
            
            # Test configuration loading
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            logger.info("Configuration loaded successfully")
            
        except Exception as e:
            logger.error(f"Installation test failed: {e}")
            sys.exit(1)
    
    def print_next_steps(self):
        """Print next steps for the user"""
        print("\n" + "="*60)
        print("🎉 AI Trading System Setup Complete!")
        print("="*60)
        print("\nNext Steps:")
        print("1. Configure MetaTrader 5:")
        print("   - Install MetaTrader 5 terminal")
        print("   - Create a demo account")
        print("   - Update config.yaml with your MT5 credentials")
        print("\n2. Test the system:")
        print("   python src/main.py --mode dashboard")
        print("\n3. Start trading:")
        print("   python src/main.py --mode both")
        print("\n4. Monitor performance:")
        print("   - Dashboard: http://localhost:8501")
        print("   - Logs: data/logs/trading_system.log")
        print("\n⚠️  IMPORTANT:")
        print("   - Always test with demo accounts first")
        print("   - Never risk more than you can afford to lose")
        print("   - Monitor the system closely during initial runs")
        print("\n📚 Documentation: README.md")
        print("="*60)

def main():
    """Main setup function"""
    setup = TradingSystemSetup()
    setup.run_setup()

if __name__ == "__main__":
    main()
