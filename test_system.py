"""
Test script for AI Trading System
Verifies all components are working correctly
"""

import sys
import os
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test if all modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        from data_fetch import MarketDataFetcher
        from ai_analysis import AIAnalysisEngine
        from trade_execution import TradeExecution
        from risk_manager import RiskManager
        from feedback_loop import FeedbackLoop
        logger.info("✅ All imports successful")
        return True
    except Exception as e:
        logger.error(f"❌ Import failed: {e}")
        return False

def test_data_fetcher():
    """Test data fetcher component"""
    logger.info("Testing data fetcher...")
    
    try:
        from data_fetch import MarketDataFetcher
        fetcher = MarketDataFetcher()
        
        # Test fallback data (no MT5 connection required)
        data = fetcher.get_historical_data('EURUSD', 'M15', 10)
        if not data.empty:
            logger.info("✅ Data fetcher working")
            return True
        else:
            logger.warning("⚠️ Data fetcher returned empty data")
            return False
    except Exception as e:
        logger.error(f"❌ Data fetcher test failed: {e}")
        return False

def test_ai_engine():
    """Test AI analysis engine"""
    logger.info("Testing AI engine...")
    
    try:
        from ai_analysis import AIAnalysisEngine
        import pandas as pd
        import numpy as np
        
        ai_engine = AIAnalysisEngine()
        
        # Create sample data
        dates = pd.date_range(start='2024-01-01', periods=100, freq='15min')
        sample_data = pd.DataFrame({
            'datetime': dates,
            'open': np.random.randn(100).cumsum() + 1.1000,
            'high': np.random.randn(100).cumsum() + 1.1050,
            'low': np.random.randn(100).cumsum() + 1.0950,
            'close': np.random.randn(100).cumsum() + 1.1000,
            'volume': np.random.randint(1000, 5000, 100)
        })
        
        # Test feature extraction
        features = ai_engine.extract_features(sample_data)
        if not features.empty:
            logger.info("✅ AI engine working")
            return True
        else:
            logger.warning("⚠️ AI engine returned empty features")
            return False
    except Exception as e:
        logger.error(f"❌ AI engine test failed: {e}")
        return False

def test_risk_manager():
    """Test risk management system"""
    logger.info("Testing risk manager...")
    
    try:
        from risk_manager import RiskManager
        
        risk_manager = RiskManager()
        
        # Test risk summary
        summary = risk_manager.get_risk_summary()
        if summary:
            logger.info("✅ Risk manager working")
            return True
        else:
            logger.warning("⚠️ Risk manager returned empty summary")
            return False
    except Exception as e:
        logger.error(f"❌ Risk manager test failed: {e}")
        return False

def test_feedback_loop():
    """Test feedback loop system"""
    logger.info("Testing feedback loop...")
    
    try:
        from feedback_loop import FeedbackLoop
        from datetime import datetime, timedelta
        
        feedback = FeedbackLoop()
        
        # Test with sample trade data
        sample_trade = {
            'trade_id': 'test_001',
            'symbol': 'EURUSD',
            'pnl': 15.50,
            'duration_minutes': 45,
            'ai_confidence': 0.75,
            'ai_signal_strength': 0.8,
            'entry_price': 1.1000,
            'exit_price': 1.1015,
            'stop_loss': 1.0980,
            'take_profit': 1.1030,
            'entry_time': datetime.now().isoformat(),
            'exit_time': (datetime.now() + timedelta(minutes=45)).isoformat()
        }
        
        # Test trade analysis
        analysis = feedback.analyze_trade_outcome(sample_trade)
        if analysis:
            logger.info("✅ Feedback loop working")
            return True
        else:
            logger.warning("⚠️ Feedback loop returned empty analysis")
            return False
    except Exception as e:
        logger.error(f"❌ Feedback loop test failed: {e}")
        return False

def test_database():
    """Test database connectivity"""
    logger.info("Testing database...")
    
    try:
        import sqlite3
        
        db_path = "data/trading.db"
        if not os.path.exists(db_path):
            logger.error("❌ Database file not found")
            return False
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Check if tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        
        if len(tables) > 0:
            logger.info(f"✅ Database working - {len(tables)} tables found")
            conn.close()
            return True
        else:
            logger.error("❌ No tables found in database")
            conn.close()
            return False
    except Exception as e:
        logger.error(f"❌ Database test failed: {e}")
        return False

def test_configuration():
    """Test configuration loading"""
    logger.info("Testing configuration...")
    
    try:
        import yaml
        
        config_path = "config.yaml"
        if not os.path.exists(config_path):
            logger.error("❌ Configuration file not found")
            return False
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['capital', 'max_daily_loss', 'target_daily_profit', 'forex_pairs']
        for key in required_keys:
            if key not in config:
                logger.error(f"❌ Missing configuration key: {key}")
                return False
        
        logger.info("✅ Configuration loaded successfully")
        return True
    except Exception as e:
        logger.error(f"❌ Configuration test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    logger.info("Starting AI Trading System tests...")
    print("\n" + "="*50)
    print("🧪 AI Trading System Test Suite")
    print("="*50)
    
    tests = [
        ("Configuration", test_configuration),
        ("Database", test_database),
        ("Imports", test_imports),
        ("Data Fetcher", test_data_fetcher),
        ("AI Engine", test_ai_engine),
        ("Risk Manager", test_risk_manager),
        ("Feedback Loop", test_feedback_loop),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n🔍 Testing {test_name}...")
        if test_func():
            passed += 1
        print()
    
    print("="*50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    print("="*50)
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Configure MetaTrader 5 credentials in config.yaml")
        print("2. Run: python src/main.py --mode dashboard")
        print("3. Start trading: python src/main.py --mode both")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("Run setup.py to fix common issues.")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
