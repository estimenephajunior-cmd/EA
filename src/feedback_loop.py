"""
Feedback Loop - Continuous Learning and Model Improvement
Handles trade outcome analysis and AI model retraining
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import yaml
import sqlite3
import joblib
import os
from pathlib import Path
import threading
import time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score

# Import our modules
from ai_analysis import AIAnalysisEngine
from data_fetch import MarketDataFetcher

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeedbackLoop:
    """
    Continuous learning system that analyzes trade outcomes and improves AI models
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize feedback loop system"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.db_path = self.config['data']['database_path']
        self.models_path = self.config['data']['models_path']
        self.retrain_frequency = self.config['ai']['retrain_frequency']
        
        # Initialize components
        self.ai_engine = AIAnalysisEngine(config_path)
        self.data_fetcher = MarketDataFetcher(config_path)
        
        # Learning parameters
        self.min_trades_for_retrain = 50
        self.performance_threshold = 0.6  # Minimum accuracy to consider model good
        self.retrain_cooldown = 3600  # 1 hour between retrains
        
        # Performance tracking
        self.model_performance = {}
        self.last_retrain_time = None
        self.retrain_count = 0
        
        # Feature importance tracking
        self.feature_importance_history = []
        
        logger.info("Feedback Loop initialized")
    
    def analyze_trade_outcome(self, trade_data: Dict) -> Dict:
        """
        Analyze individual trade outcome for learning
        
        Args:
            trade_data: Dictionary with trade information and outcome
            
        Returns:
            Dictionary with analysis results
        """
        try:
            analysis = {
                'trade_id': trade_data.get('trade_id'),
                'symbol': trade_data.get('symbol'),
                'profitable': trade_data.get('pnl', 0) > 0,
                'pnl': trade_data.get('pnl', 0),
                'duration_minutes': trade_data.get('duration_minutes', 0),
                'ai_confidence': trade_data.get('ai_confidence', 0),
                'ai_signal_strength': trade_data.get('ai_signal_strength', 0),
                'entry_time': trade_data.get('entry_time'),
                'exit_time': trade_data.get('exit_time')
            }
            
            # Calculate additional metrics
            if analysis['duration_minutes'] > 0:
                analysis['pnl_per_minute'] = analysis['pnl'] / analysis['duration_minutes']
            else:
                analysis['pnl_per_minute'] = 0
            
            # Risk-reward ratio
            entry_price = trade_data.get('entry_price', 0)
            exit_price = trade_data.get('exit_price', 0)
            stop_loss = trade_data.get('stop_loss', 0)
            take_profit = trade_data.get('take_profit', 0)
            
            if entry_price > 0 and stop_loss > 0 and take_profit > 0:
                risk = abs(entry_price - stop_loss)
                reward = abs(take_profit - entry_price)
                analysis['risk_reward_ratio'] = reward / risk if risk > 0 else 0
            else:
                analysis['risk_reward_ratio'] = 0
            
            # Market conditions at entry
            analysis['market_conditions'] = self._analyze_market_conditions(
                trade_data.get('symbol', ''),
                trade_data.get('entry_time', '')
            )
            
            # Store analysis in database
            self._store_trade_analysis(analysis)
            
            logger.info(f"Analyzed trade outcome: {analysis['trade_id']} - "
                       f"Profitable: {analysis['profitable']}, P&L: {analysis['pnl']:.2f}")
            
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing trade outcome: {e}")
            return {}
    
    def _analyze_market_conditions(self, symbol: str, entry_time: str) -> Dict:
        """Analyze market conditions at trade entry"""
        try:
            if not symbol or not entry_time:
                return {}
            
            # Get market data around entry time
            entry_dt = pd.to_datetime(entry_time)
            start_time = entry_dt - timedelta(hours=1)
            end_time = entry_dt + timedelta(hours=1)
            
            # This would fetch historical data around the entry time
            # For now, return basic market conditions
            return {
                'volatility': 0.1,  # Placeholder
                'trend_strength': 0.5,  # Placeholder
                'volume': 1000,  # Placeholder
                'rsi': 50,  # Placeholder
                'atr': 0.001  # Placeholder
            }
            
        except Exception as e:
            logger.error(f"Error analyzing market conditions: {e}")
            return {}
    
    def batch_analyze_trades(self, days: int = 7) -> List[Dict]:
        """Analyze multiple trades for batch learning"""
        try:
            # Get recent trades
            trades_df = self.data_fetcher.get_trade_history(days)
            
            if trades_df.empty:
                logger.warning("No trades found for analysis")
                return []
            
            analyses = []
            for _, trade in trades_df.iterrows():
                analysis = self.analyze_trade_outcome(trade.to_dict())
                if analysis:
                    analyses.append(analysis)
            
            logger.info(f"Batch analyzed {len(analyses)} trades")
            return analyses
            
        except Exception as e:
            logger.error(f"Error in batch trade analysis: {e}")
            return []
    
    def prepare_training_data(self, analyses: List[Dict]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare training data from trade analyses
        
        Args:
            analyses: List of trade analysis dictionaries
            
        Returns:
            Tuple of (features, targets, feature_names)
        """
        try:
            if not analyses:
                return np.array([]), np.array([]), []
            
            # Convert analyses to DataFrame
            df = pd.DataFrame(analyses)
            
            # Prepare features
            feature_columns = [
                'ai_confidence', 'ai_signal_strength', 'duration_minutes',
                'risk_reward_ratio', 'pnl_per_minute'
            ]
            
            # Add market condition features
            market_features = []
            for idx, row in df.iterrows():
                market_cond = row.get('market_conditions', {})
                market_features.append([
                    market_cond.get('volatility', 0),
                    market_cond.get('trend_strength', 0),
                    market_cond.get('volume', 0),
                    market_cond.get('rsi', 50),
                    market_cond.get('atr', 0)
                ])
            
            if market_features:
                market_df = pd.DataFrame(market_features, columns=[
                    'volatility', 'trend_strength', 'volume', 'rsi', 'atr'
                ])
                df = pd.concat([df, market_df], axis=1)
                feature_columns.extend(['volatility', 'trend_strength', 'volume', 'rsi', 'atr'])
            
            # Prepare feature matrix
            X = df[feature_columns].fillna(0).values
            
            # Prepare targets
            y_profitable = df['profitable'].astype(int).values
            y_pnl = df['pnl'].values
            y_score = df['ai_signal_strength'].values
            
            return X, y_profitable, feature_columns
            
        except Exception as e:
            logger.error(f"Error preparing training data: {e}")
            return np.array([]), np.array([]), []
    
    def evaluate_model_performance(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate current model performance"""
        try:
            if len(X) == 0 or len(y) == 0:
                return {}
            
            # Split data for evaluation
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Train model on training data
            self.ai_engine.breakout_model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = self.ai_engine.breakout_model.predict(X_test)
            y_pred_proba = self.ai_engine.breakout_model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            # Cross-validation score
            cv_scores = cross_val_score(
                self.ai_engine.breakout_model, X, y, cv=5, scoring='accuracy'
            )
            
            performance = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'sample_size': len(X),
                'test_size': len(X_test)
            }
            
            logger.info(f"Model performance: Accuracy={accuracy:.3f}, F1={f1:.3f}")
            return performance
            
        except Exception as e:
            logger.error(f"Error evaluating model performance: {e}")
            return {}
    
    def should_retrain(self) -> bool:
        """Determine if models should be retrained"""
        try:
            # Check if enough time has passed since last retrain
            if self.last_retrain_time:
                time_since_retrain = time.time() - self.last_retrain_time
                if time_since_retrain < self.retrain_cooldown:
                    return False
            
            # Check if we have enough new data
            recent_analyses = self.batch_analyze_trades(days=7)
            if len(recent_analyses) < self.min_trades_for_retrain:
                return False
            
            # Check current model performance
            X, y, _ = self.prepare_training_data(recent_analyses)
            if len(X) == 0:
                return False
            
            performance = self.evaluate_model_performance(X, y)
            if not performance:
                return False
            
            # Retrain if performance is below threshold
            if performance['accuracy'] < self.performance_threshold:
                logger.info(f"Model performance below threshold: {performance['accuracy']:.3f} < {self.performance_threshold}")
                return True
            
            # Retrain if we have significantly more data
            if len(recent_analyses) >= self.retrain_frequency:
                logger.info(f"Retraining due to data volume: {len(recent_analyses)} trades")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error checking if should retrain: {e}")
            return False
    
    def retrain_models(self) -> Dict:
        """Retrain AI models with recent data"""
        try:
            logger.info("Starting model retraining...")
            
            # Get recent trade analyses
            analyses = self.batch_analyze_trades(days=30)  # Last 30 days
            
            if len(analyses) < self.min_trades_for_retrain:
                logger.warning(f"Insufficient data for retraining: {len(analyses)} trades")
                return {'success': False, 'reason': 'Insufficient data'}
            
            # Prepare training data
            X, y, feature_names = self.prepare_training_data(analyses)
            
            if len(X) == 0:
                logger.warning("No valid training data prepared")
                return {'success': False, 'reason': 'No valid training data'}
            
            # Evaluate current performance
            old_performance = self.evaluate_model_performance(X, y)
            
            # Prepare training data for AI engine
            training_data = []
            for analysis in analyses:
                # Create feature vector
                features = {}
                for feature in feature_names:
                    features[feature] = analysis.get(feature, 0)
                
                # Create outcome data
                outcome = {
                    'profitable': analysis['profitable'],
                    'volatility': analysis.get('market_conditions', {}).get('volatility', 0.1),
                    'score': analysis['ai_signal_strength']
                }
                
                training_data.append({
                    'features': features,
                    'outcome': outcome
                })
            
            # Retrain models
            self.ai_engine.train_models(training_data)
            
            # Evaluate new performance
            new_performance = self.evaluate_model_performance(X, y)
            
            # Update tracking
            self.last_retrain_time = time.time()
            self.retrain_count += 1
            self.model_performance[f'retrain_{self.retrain_count}'] = {
                'old_performance': old_performance,
                'new_performance': new_performance,
                'timestamp': datetime.now().isoformat(),
                'sample_size': len(analyses)
            }
            
            # Store performance history
            self._store_performance_history(new_performance)
            
            logger.info(f"Model retraining completed. "
                       f"Old accuracy: {old_performance.get('accuracy', 0):.3f}, "
                       f"New accuracy: {new_performance.get('accuracy', 0):.3f}")
            
            return {
                'success': True,
                'old_performance': old_performance,
                'new_performance': new_performance,
                'sample_size': len(analyses),
                'retrain_count': self.retrain_count
            }
            
        except Exception as e:
            logger.error(f"Error retraining models: {e}")
            return {'success': False, 'error': str(e)}
    
    def analyze_feature_importance(self) -> Dict:
        """Analyze feature importance for model improvement"""
        try:
            if not hasattr(self.ai_engine.breakout_model, 'feature_importances_'):
                return {}
            
            # Get feature importance
            importance = self.ai_engine.breakout_model.feature_importances_
            
            # Get feature names (this would need to be passed from training)
            feature_names = [
                'ai_confidence', 'ai_signal_strength', 'duration_minutes',
                'risk_reward_ratio', 'pnl_per_minute', 'volatility',
                'trend_strength', 'volume', 'rsi', 'atr'
            ]
            
            # Create importance dictionary
            importance_dict = dict(zip(feature_names[:len(importance)], importance))
            
            # Store in history
            self.feature_importance_history.append({
                'timestamp': datetime.now().isoformat(),
                'importance': importance_dict
            })
            
            # Keep only last 10 entries
            if len(self.feature_importance_history) > 10:
                self.feature_importance_history = self.feature_importance_history[-10:]
            
            logger.info(f"Feature importance analysis completed")
            return importance_dict
            
        except Exception as e:
            logger.error(f"Error analyzing feature importance: {e}")
            return {}
    
    def get_learning_summary(self) -> Dict:
        """Get summary of learning progress"""
        try:
            # Get recent performance
            recent_analyses = self.batch_analyze_trades(days=7)
            X, y, _ = self.prepare_training_data(recent_analyses)
            
            current_performance = {}
            if len(X) > 0:
                current_performance = self.evaluate_model_performance(X, y)
            
            # Get feature importance
            feature_importance = self.analyze_feature_importance()
            
            return {
                'retrain_count': self.retrain_count,
                'last_retrain_time': self.last_retrain_time,
                'current_performance': current_performance,
                'recent_trades_analyzed': len(recent_analyses),
                'feature_importance': feature_importance,
                'model_performance_history': self.model_performance
            }
            
        except Exception as e:
            logger.error(f"Error getting learning summary: {e}")
            return {}
    
    def _store_trade_analysis(self, analysis: Dict):
        """Store trade analysis in database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create table if it doesn't exist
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
            
            # Insert analysis
            cursor.execute("""
                INSERT OR REPLACE INTO trade_analyses 
                (trade_id, symbol, profitable, pnl, duration_minutes, ai_confidence,
                 ai_signal_strength, risk_reward_ratio, pnl_per_minute,
                 market_volatility, market_trend_strength, market_volume, market_rsi, market_atr)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                analysis['trade_id'],
                analysis['symbol'],
                analysis['profitable'],
                analysis['pnl'],
                analysis['duration_minutes'],
                analysis['ai_confidence'],
                analysis['ai_signal_strength'],
                analysis['risk_reward_ratio'],
                analysis['pnl_per_minute'],
                analysis['market_conditions'].get('volatility', 0),
                analysis['market_conditions'].get('trend_strength', 0),
                analysis['market_conditions'].get('volume', 0),
                analysis['market_conditions'].get('rsi', 50),
                analysis['market_conditions'].get('atr', 0)
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing trade analysis: {e}")
    
    def _store_performance_history(self, performance: Dict):
        """Store model performance history"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create table if it doesn't exist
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
            
            # Insert performance
            cursor.execute("""
                INSERT INTO model_performance_history 
                (timestamp, accuracy, precision, recall, f1_score, cv_mean, cv_std, sample_size, retrain_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                performance.get('accuracy', 0),
                performance.get('precision', 0),
                performance.get('recall', 0),
                performance.get('f1_score', 0),
                performance.get('cv_mean', 0),
                performance.get('cv_std', 0),
                performance.get('sample_size', 0),
                self.retrain_count
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing performance history: {e}")

# Example usage and testing
if __name__ == "__main__":
    # Initialize feedback loop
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
    
    # Analyze trade outcome
    analysis = feedback.analyze_trade_outcome(sample_trade)
    print("Trade Analysis:", analysis)
    
    # Check if should retrain
    should_retrain = feedback.should_retrain()
    print(f"Should retrain: {should_retrain}")
    
    # Get learning summary
    summary = feedback.get_learning_summary()
    print("Learning Summary:", summary)
