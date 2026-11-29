"""
Main AI Trading System - Orchestrates all components
The central hub that coordinates data fetching, AI analysis, trade execution, and risk management
"""

import time
import logging
import yaml
import threading
import queue
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import signal
import sys

# Import our modules
from data_fetch import MarketDataFetcher
from ai_analysis import AIAnalysisEngine
from trade_execution import TradeExecution, OrderType
from risk_manager import RiskManager, RiskStatus
from dashboard import TradingDashboard

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/logs/trading_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AITradingSystem:
    """
    Main AI Trading System orchestrator
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the AI trading system"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Initialize components
        self.data_fetcher = MarketDataFetcher(config_path)
        self.ai_engine = AIAnalysisEngine(config_path)
        self.trade_executor = TradeExecution(config_path)
        self.risk_manager = RiskManager(config_path)
        
        # System state
        self.running = False
        self.paused = False
        self.emergency_stop = False
        
        # Trading parameters
        self.forex_pairs = self.config['forex_pairs']
        self.timeframes = self.config['timeframes']
        self.primary_timeframe = 'M15'  # Primary timeframe for analysis
        
        # Control queues
        self.signal_queue = queue.Queue()
        self.trade_queue = queue.Queue()
        
        # Performance tracking
        self.cycle_count = 0
        self.last_analysis_time = None
        self.last_trade_time = None
        
        # Setup signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        logger.info("AI Trading System initialized")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.stop()
        sys.exit(0)
    
    def start(self):
        """Start the AI trading system"""
        try:
            logger.info("Starting AI Trading System...")
            
            # Initialize connections
            if not self._initialize_connections():
                logger.error("Failed to initialize connections")
                return False
            
            # Start main trading loop
            self.running = True
            self._main_trading_loop()
            
        except Exception as e:
            logger.error(f"Error starting trading system: {e}")
            self.stop()
            return False
    
    def stop(self):
        """Stop the AI trading system"""
        logger.info("Stopping AI Trading System...")
        self.running = False
        self.emergency_stop = True
        
        # Close all positions if emergency stop
        if self.emergency_stop:
            self._emergency_close_all_positions()
        
        # Disconnect from MT5
        self.trade_executor.disconnect_mt5()
        
        logger.info("AI Trading System stopped")
    
    def pause(self):
        """Pause trading (keep data collection running)"""
        logger.info("Pausing trading...")
        self.paused = True
    
    def resume(self):
        """Resume trading"""
        logger.info("Resuming trading...")
        self.paused = False
    
    def _initialize_connections(self) -> bool:
        """Initialize all system connections"""
        try:
            # Connect to MT5
            if not self.trade_executor.connect_mt5():
                logger.error("Failed to connect to MT5")
                return False
            
            # Test data fetching
            test_data = self.data_fetcher.get_latest_data('EURUSD', self.primary_timeframe, 10)
            if test_data.empty:
                logger.warning("Data fetching test failed, but continuing...")
            
            logger.info("All connections initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing connections: {e}")
            return False
    
    def _main_trading_loop(self):
        """Main trading loop"""
        logger.info("Starting main trading loop...")
        
        while self.running:
            try:
                cycle_start = time.time()
                self.cycle_count += 1
                
                logger.info(f"Starting trading cycle #{self.cycle_count}")
                
                # Step 1: Fetch market data
                market_data = self._fetch_market_data()
                if not market_data:
                    logger.warning("No market data available, skipping cycle")
                    time.sleep(30)
                    continue
                
                # Step 2: AI Analysis
                if not self.paused:
                    ai_signals = self._analyze_market(market_data)
                    if ai_signals:
                        self._process_ai_signals(ai_signals)
                
                # Step 3: Manage existing positions
                self._manage_positions()
                
                # Step 4: Update risk management
                self._update_risk_management()
                
                # Step 5: Log cycle completion
                cycle_duration = time.time() - cycle_start
                logger.info(f"Cycle #{self.cycle_count} completed in {cycle_duration:.2f}s")
                
                # Sleep until next cycle
                sleep_time = max(60 - cycle_duration, 10)  # Minimum 10s between cycles
                time.sleep(sleep_time)
                
            except KeyboardInterrupt:
                logger.info("Received keyboard interrupt")
                break
            except Exception as e:
                logger.error(f"Error in main trading loop: {e}")
                time.sleep(30)  # Wait before retrying
    
    def _fetch_market_data(self) -> Dict[str, pd.DataFrame]:
        """Fetch market data for all pairs"""
        try:
            logger.info("Fetching market data...")
            
            market_data = {}
            for pair in self.forex_pairs:
                try:
                    # Fetch data with technical indicators
                    df = self.data_fetcher.get_latest_data(pair, self.primary_timeframe, 100)
                    if not df.empty:
                        df_with_indicators = self.data_fetcher.calculate_technical_indicators(df)
                        market_data[pair] = df_with_indicators
                    else:
                        logger.warning(f"No data available for {pair}")
                        
                except Exception as e:
                    logger.error(f"Error fetching data for {pair}: {e}")
                    continue
            
            self.last_analysis_time = datetime.now()
            logger.info(f"Fetched data for {len(market_data)} pairs")
            return market_data
            
        except Exception as e:
            logger.error(f"Error fetching market data: {e}")
            return {}
    
    def _analyze_market(self, market_data: Dict[str, pd.DataFrame]) -> Dict:
        """Analyze market using AI engine"""
        try:
            logger.info("Analyzing market with AI...")
            
            # Get AI scores for all pairs
            ai_scores = self.ai_engine.score_pairs(market_data)
            
            # Filter for high-confidence signals
            high_confidence_signals = {}
            for pair, score_data in ai_scores.items():
                if (score_data.get('confidence', 0) >= self.config['ai']['confidence_threshold'] and
                    score_data.get('signal') != 'HOLD'):
                    high_confidence_signals[pair] = score_data
            
            logger.info(f"Found {len(high_confidence_signals)} high-confidence signals")
            return high_confidence_signals
            
        except Exception as e:
            logger.error(f"Error analyzing market: {e}")
            return {}
    
    def _process_ai_signals(self, signals: Dict):
        """Process AI signals and execute trades"""
        try:
            for pair, signal_data in signals.items():
                # Check if we can trade this pair
                if not self._can_trade_pair(pair):
                    continue
                
                # Check ORB breakout
                orb_analysis = self.trade_executor.check_orb_breakout(pair, datetime.now())
                if not orb_analysis.get('breakout_detected', False):
                    continue
                
                # Prepare trade
                trade_data = self._prepare_trade(pair, signal_data, orb_analysis)
                if not trade_data:
                    continue
                
                # Execute trade
                self._execute_trade(trade_data)
                
        except Exception as e:
            logger.error(f"Error processing AI signals: {e}")
    
    def _can_trade_pair(self, pair: str) -> bool:
        """Check if we can trade a specific pair"""
        try:
            # Check if already have position in this pair
            active_trades = self.trade_executor.get_active_trades()
            for trade in active_trades:
                if trade.get('symbol') == pair:
                    return False
            
            # Check risk limits
            proposed_trade = {
                'symbol': pair,
                'volume': 0.1,  # Default volume for risk check
                'entry_price': 0,
                'risk_amount': 10.0
            }
            
            is_allowed, reason = self.risk_manager.check_risk_limits(proposed_trade)
            if not is_allowed:
                logger.info(f"Cannot trade {pair}: {reason}")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking if can trade {pair}: {e}")
            return False
    
    def _prepare_trade(self, pair: str, signal_data: Dict, orb_analysis: Dict) -> Optional[Dict]:
        """Prepare trade data for execution"""
        try:
            # Get current price
            symbol_info = self.trade_executor.get_symbol_info(pair)
            if not symbol_info:
                return None
            
            current_price = (symbol_info['bid'] + symbol_info['ask']) / 2
            
            # Determine order type
            signal = signal_data.get('signal', 'HOLD')
            if signal == 'BUY':
                order_type = OrderType.BUY
            elif signal == 'SELL':
                order_type = OrderType.SELL
            else:
                return None
            
            # Get entry levels
            entry_levels = signal_data.get('entry_levels', {})
            entry_price = entry_levels.get('entry_price', current_price)
            stop_loss = entry_levels.get('stop_loss', current_price)
            take_profit = entry_levels.get('take_profit', current_price)
            
            # Calculate position size
            position_calc = self.risk_manager.calculate_position_size(
                pair, entry_price, stop_loss
            )
            
            if position_calc['position_size'] <= 0:
                logger.warning(f"Invalid position size for {pair}")
                return None
            
            # Create trade data
            trade_data = {
                'symbol': pair,
                'order_type': order_type,
                'entry_price': entry_price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'volume': position_calc['position_size'],
                'risk_amount': position_calc['risk_amount'],
                'ai_confidence': signal_data.get('confidence', 0),
                'ai_signal_strength': signal_data.get('score', 0),
                'orb_breakout_direction': orb_analysis.get('breakout_direction'),
                'comment': f"AI Signal: {signal} | Confidence: {signal_data.get('confidence', 0):.2f}"
            }
            
            return trade_data
            
        except Exception as e:
            logger.error(f"Error preparing trade for {pair}: {e}")
            return None
    
    def _execute_trade(self, trade_data: Dict):
        """Execute a trade"""
        try:
            logger.info(f"Executing trade: {trade_data['symbol']} {trade_data['order_type'].value}")
            
            # Execute the trade
            result = self.trade_executor.execute_trade(
                symbol=trade_data['symbol'],
                order_type=trade_data['order_type'],
                entry_price=trade_data['entry_price'],
                stop_loss=trade_data['stop_loss'],
                take_profit=trade_data['take_profit'],
                volume=trade_data['volume'],
                comment=trade_data['comment']
            )
            
            if result['success']:
                # Add to risk management
                self.risk_manager.add_position(
                    trade_id=result['trade_id'],
                    symbol=trade_data['symbol'],
                    position_size=trade_data['volume'],
                    entry_price=trade_data['entry_price'],
                    stop_loss=trade_data['stop_loss'],
                    take_profit=trade_data['take_profit']
                )
                
                # Log trade
                self.data_fetcher.log_trade({
                    'trade_id': result['trade_id'],
                    'symbol': trade_data['symbol'],
                    'direction': trade_data['order_type'].value,
                    'entry_price': trade_data['entry_price'],
                    'stop_loss': trade_data['stop_loss'],
                    'take_profit': trade_data['take_profit'],
                    'volume': trade_data['volume'],
                    'entry_time': datetime.now().isoformat(),
                    'ai_confidence': trade_data['ai_confidence'],
                    'ai_signal_strength': trade_data['ai_signal_strength']
                })
                
                self.last_trade_time = datetime.now()
                logger.info(f"Trade executed successfully: {result['trade_id']}")
                
            else:
                logger.error(f"Trade execution failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            logger.error(f"Error executing trade: {e}")
    
    def _manage_positions(self):
        """Manage existing positions"""
        try:
            active_trades = self.trade_executor.get_active_trades()
            
            for trade in active_trades:
                trade_id = trade.get('trade_id')
                symbol = trade.get('symbol')
                
                if not trade_id or not symbol:
                    continue
                
                # Get current price
                symbol_info = self.trade_executor.get_symbol_info(symbol)
                if not symbol_info:
                    continue
                
                current_price = (symbol_info['bid'] + symbol_info['ask']) / 2
                
                # Update position in risk manager
                self.risk_manager.update_position(trade_id, current_price)
                
                # Check for trailing stop
                self._check_trailing_stop(trade_id, trade, current_price)
                
                # Check for partial take profit
                self._check_partial_take_profit(trade_id, trade, current_price)
                
        except Exception as e:
            logger.error(f"Error managing positions: {e}")
    
    def _check_trailing_stop(self, trade_id: str, trade: Dict, current_price: float):
        """Check and apply trailing stop"""
        try:
            entry_price = trade.get('entry_price', 0)
            take_profit = trade.get('take_profit', 0)
            
            if entry_price <= 0 or take_profit <= 0:
                return
            
            # Calculate profit percentage
            if trade.get('direction') == 'BUY':
                profit_pct = (current_price - entry_price) / entry_price
            else:
                profit_pct = (entry_price - current_price) / entry_price
            
            # Apply trailing stop if profit threshold reached
            if profit_pct >= self.config['risk']['trailing_stop_activation']:
                trailing_distance = abs(take_profit - entry_price) * 0.5  # 50% of TP distance
                self.trade_executor.apply_trailing_stop(trade_id, trailing_distance)
                
        except Exception as e:
            logger.error(f"Error checking trailing stop for {trade_id}: {e}")
    
    def _check_partial_take_profit(self, trade_id: str, trade: Dict, current_price: float):
        """Check for partial take profit levels"""
        try:
            # This would implement partial take profit logic
            # For now, we'll just log that we're checking
            pass
            
        except Exception as e:
            logger.error(f"Error checking partial take profit for {trade_id}: {e}")
    
    def _update_risk_management(self):
        """Update risk management status"""
        try:
            # Get current risk summary
            risk_summary = self.risk_manager.get_risk_summary()
            
            # Check if we need to halt trading
            if risk_summary.get('trading_halted', False):
                logger.warning(f"Trading halted: {risk_summary.get('halt_reason', 'Unknown reason')}")
                self.paused = True
            
            # Log risk status
            if self.cycle_count % 10 == 0:  # Log every 10 cycles
                logger.info(f"Risk Status: {risk_summary}")
                
        except Exception as e:
            logger.error(f"Error updating risk management: {e}")
    
    def _emergency_close_all_positions(self):
        """Emergency close all positions"""
        try:
            logger.warning("Emergency closing all positions...")
            
            active_trades = self.trade_executor.get_active_trades()
            for trade in active_trades:
                trade_id = trade.get('trade_id')
                if trade_id:
                    result = self.trade_executor.close_trade(trade_id)
                    if result['success']:
                        logger.info(f"Emergency closed trade: {trade_id}")
                    else:
                        logger.error(f"Failed to emergency close trade: {trade_id}")
                        
        except Exception as e:
            logger.error(f"Error in emergency close: {e}")
    
    def get_system_status(self) -> Dict:
        """Get current system status"""
        try:
            risk_summary = self.risk_manager.get_risk_summary()
            daily_pnl = self.trade_executor.get_daily_pnl()
            
            return {
                'running': self.running,
                'paused': self.paused,
                'emergency_stop': self.emergency_stop,
                'cycle_count': self.cycle_count,
                'last_analysis_time': self.last_analysis_time.isoformat() if self.last_analysis_time else None,
                'last_trade_time': self.last_trade_time.isoformat() if self.last_trade_time else None,
                'risk_summary': risk_summary,
                'daily_pnl': daily_pnl,
                'active_trades': len(self.trade_executor.get_active_trades())
            }
            
        except Exception as e:
            logger.error(f"Error getting system status: {e}")
            return {}

def run_dashboard():
    """Run the dashboard in a separate process"""
    try:
        dashboard = TradingDashboard()
        dashboard.run_dashboard()
    except Exception as e:
        logger.error(f"Error running dashboard: {e}")

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='AI Trading System')
    parser.add_argument('--mode', choices=['trading', 'dashboard', 'both'], 
                       default='both', help='Run mode')
    parser.add_argument('--config', default='config.yaml', help='Config file path')
    
    args = parser.parse_args()
    
    if args.mode in ['trading', 'both']:
        # Start trading system
        trading_system = AITradingSystem(args.config)
        
        if args.mode == 'both':
            # Start dashboard in separate thread
            dashboard_thread = threading.Thread(target=run_dashboard, daemon=True)
            dashboard_thread.start()
        
        # Start trading system
        trading_system.start()
    
    elif args.mode == 'dashboard':
        # Run only dashboard
        run_dashboard()

if __name__ == "__main__":
    main()
