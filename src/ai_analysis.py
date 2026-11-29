"""
AI Analysis Engine - Market Intelligence and Signal Generation
Handles pattern recognition, pair scoring, and trade recommendations
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
import logging
from typing import Dict, List, Tuple, Optional
import yaml
from datetime import datetime, timedelta
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AIAnalysisEngine:
    """
    AI-powered market analysis and signal generation system
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the AI analysis engine"""
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.models_path = self.config['data']['models_path']
        self.confidence_threshold = self.config['ai']['confidence_threshold']
        self.lookback_periods = self.config['ai']['lookback_periods']
        self.retrain_frequency = self.config['ai']['retrain_frequency']
        
        # Ensure models directory exists
        os.makedirs(self.models_path, exist_ok=True)
        
        # Initialize models
        self.breakout_model = None
        self.volatility_predictor = None
        self.pair_scorer = None
        self.scaler = StandardScaler()
        
        # Load existing models or create new ones
        self._load_or_create_models()
        
        # Trade counter for retraining
        self.trade_count = 0
        
    def _load_or_create_models(self):
        """Load existing models or create new ones"""
        try:
            # Try to load existing models
            breakout_path = os.path.join(self.models_path, 'breakout_model.pkl')
            volatility_path = os.path.join(self.models_path, 'volatility_predictor.pkl')
            scorer_path = os.path.join(self.models_path, 'pair_scorer.pkl')
            scaler_path = os.path.join(self.models_path, 'scaler.pkl')
            
            if os.path.exists(breakout_path):
                self.breakout_model = joblib.load(breakout_path)
                logger.info("Loaded existing breakout model")
            else:
                self.breakout_model = GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=42
                )
                logger.info("Created new breakout model")
            
            if os.path.exists(volatility_path):
                self.volatility_predictor = joblib.load(volatility_path)
                logger.info("Loaded existing volatility predictor")
            else:
                self.volatility_predictor = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=42
                )
                logger.info("Created new volatility predictor")
            
            if os.path.exists(scorer_path):
                self.pair_scorer = joblib.load(scorer_path)
                logger.info("Loaded existing pair scorer")
            else:
                self.pair_scorer = GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=42
                )
                logger.info("Created new pair scorer")
            
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                logger.info("Loaded existing scaler")
            else:
                self.scaler = StandardScaler()
                logger.info("Created new scaler")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            # Create new models as fallback
            self._create_new_models()
    
    def _create_new_models(self):
        """Create new models from scratch"""
        self.breakout_model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        self.volatility_predictor = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        self.pair_scorer = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )
        
        self.scaler = StandardScaler()
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract comprehensive features for AI analysis
        
        Args:
            df: DataFrame with OHLCV data and basic indicators
            
        Returns:
            DataFrame with engineered features
        """
        if df.empty or len(df) < 20:
            return pd.DataFrame()
        
        try:
            features_df = df.copy()
            
            # Price-based features
            features_df['price_change'] = features_df['close'].pct_change()
            features_df['price_change_2'] = features_df['close'].pct_change(2)
            features_df['price_change_5'] = features_df['close'].pct_change(5)
            features_df['price_change_10'] = features_df['close'].pct_change(10)
            
            # Volatility features
            features_df['volatility_5'] = features_df['price_change'].rolling(5).std()
            features_df['volatility_10'] = features_df['price_change'].rolling(10).std()
            features_df['volatility_20'] = features_df['price_change'].rolling(20).std()
            
            # ATR-based features
            if 'atr' in features_df.columns:
                features_df['atr_ratio'] = features_df['atr'] / features_df['close']
                features_df['atr_change'] = features_df['atr'].pct_change()
                features_df['atr_ma_ratio'] = features_df['atr'] / features_df['atr'].rolling(10).mean()
            
            # RSI features
            if 'rsi' in features_df.columns:
                features_df['rsi_oversold'] = (features_df['rsi'] < 30).astype(int)
                features_df['rsi_overbought'] = (features_df['rsi'] > 70).astype(int)
                features_df['rsi_divergence'] = self._calculate_rsi_divergence(features_df)
            
            # MACD features
            if 'macd' in features_df.columns and 'macd_signal' in features_df.columns:
                features_df['macd_cross'] = (features_df['macd'] > features_df['macd_signal']).astype(int)
                features_df['macd_histogram_change'] = features_df['macd_histogram'].diff()
                features_df['macd_momentum'] = features_df['macd_histogram'].rolling(5).mean()
            
            # Bollinger Bands features
            if all(col in features_df.columns for col in ['bb_upper', 'bb_lower', 'bb_middle']):
                features_df['bb_position'] = (features_df['close'] - features_df['bb_lower']) / (features_df['bb_upper'] - features_df['bb_lower'])
                features_df['bb_squeeze'] = (features_df['bb_width'] < features_df['bb_width'].rolling(20).mean()).astype(int)
                features_df['bb_breakout'] = ((features_df['close'] > features_df['bb_upper']) | 
                                           (features_df['close'] < features_df['bb_lower'])).astype(int)
            
            # Moving average features
            if 'sma_20' in features_df.columns and 'sma_50' in features_df.columns:
                features_df['ma_cross'] = (features_df['sma_20'] > features_df['sma_50']).astype(int)
                features_df['ma_distance'] = (features_df['close'] - features_df['sma_20']) / features_df['sma_20']
                features_df['ma_slope'] = features_df['sma_20'].rolling(5).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0])
            
            # Candle pattern features
            features_df['doji'] = (abs(features_df['close'] - features_df['open']) < 
                                 (features_df['high'] - features_df['low']) * 0.1).astype(int)
            features_df['hammer'] = ((features_df['lower_shadow'] > features_df['body_size'] * 2) & 
                                   (features_df['upper_shadow'] < features_df['body_size'])).astype(int)
            features_df['shooting_star'] = ((features_df['upper_shadow'] > features_df['body_size'] * 2) & 
                                          (features_df['lower_shadow'] < features_df['body_size'])).astype(int)
            
            # Volume features (if available)
            if 'volume' in features_df.columns and features_df['volume'].sum() > 0:
                features_df['volume_ma'] = features_df['volume'].rolling(10).mean()
                features_df['volume_ratio'] = features_df['volume'] / features_df['volume_ma']
                features_df['volume_spike'] = (features_df['volume'] > features_df['volume_ma'] * 2).astype(int)
            
            # Time-based features
            features_df['hour'] = pd.to_datetime(features_df['datetime']).dt.hour
            features_df['day_of_week'] = pd.to_datetime(features_df['datetime']).dt.dayofweek
            features_df['is_london_session'] = ((features_df['hour'] >= 8) & (features_df['hour'] <= 16)).astype(int)
            features_df['is_ny_session'] = ((features_df['hour'] >= 13) & (features_df['hour'] <= 21)).astype(int)
            features_df['is_asian_session'] = ((features_df['hour'] >= 0) & (features_df['hour'] <= 8)).astype(int)
            
            # Momentum features
            features_df['momentum_5'] = features_df['close'] / features_df['close'].shift(5) - 1
            features_df['momentum_10'] = features_df['close'] / features_df['close'].shift(10) - 1
            features_df['momentum_20'] = features_df['close'] / features_df['close'].shift(20) - 1
            
            # Trend strength features
            if 'trend_strength' in features_df.columns:
                features_df['trend_consistency'] = features_df['trend_strength'].rolling(10).std()
                features_df['trend_acceleration'] = features_df['trend_strength'].diff()
            
            # Support/Resistance levels
            features_df['resistance_level'] = features_df['high'].rolling(20).max()
            features_df['support_level'] = features_df['low'].rolling(20).min()
            features_df['near_resistance'] = (features_df['close'] > features_df['resistance_level'] * 0.98).astype(int)
            features_df['near_support'] = (features_df['close'] < features_df['support_level'] * 1.02).astype(int)
            
            return features_df
            
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return pd.DataFrame()
    
    def _calculate_rsi_divergence(self, df: pd.DataFrame) -> pd.Series:
        """Calculate RSI divergence signal"""
        try:
            if 'rsi' not in df.columns or len(df) < 20:
                return pd.Series(0, index=df.index)
            
            # Simple divergence detection
            rsi = df['rsi']
            price = df['close']
            
            # Look for divergence in last 10 periods
            divergence = pd.Series(0, index=df.index)
            
            for i in range(10, len(df)):
                rsi_window = rsi.iloc[i-10:i]
                price_window = price.iloc[i-10:i]
                
                # Check for bullish divergence (price lower low, RSI higher low)
                if (price_window.iloc[-1] < price_window.iloc[-5] and 
                    rsi_window.iloc[-1] > rsi_window.iloc[-5]):
                    divergence.iloc[i] = 1
                # Check for bearish divergence (price higher high, RSI lower high)
                elif (price_window.iloc[-1] > price_window.iloc[-5] and 
                      rsi_window.iloc[-1] < rsi_window.iloc[-5]):
                    divergence.iloc[i] = -1
            
            return divergence
            
        except Exception as e:
            logger.error(f"Error calculating RSI divergence: {e}")
            return pd.Series(0, index=df.index)
    
    def score_pairs(self, market_data: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
        """
        Score all trading pairs based on AI analysis
        
        Args:
            market_data: Dictionary of DataFrames for each pair
            
        Returns:
            Dictionary with scores and recommendations for each pair
        """
        scores = {}
        
        for pair, df in market_data.items():
            try:
                if df.empty or len(df) < 20:
                    scores[pair] = {
                        'score': 0,
                        'confidence': 0,
                        'signal': 'HOLD',
                        'reason': 'Insufficient data'
                    }
                    continue
                
                # Extract features
                features_df = self.extract_features(df)
                if features_df.empty:
                    scores[pair] = {
                        'score': 0,
                        'confidence': 0,
                        'signal': 'HOLD',
                        'reason': 'Feature extraction failed'
                    }
                    continue
                
                # Get latest features for prediction
                latest_features = features_df.iloc[-1]
                
                # Prepare feature vector
                feature_columns = [
                    'rsi', 'atr_ratio', 'macd', 'macd_signal', 'bb_position',
                    'ma_distance', 'momentum_5', 'momentum_10', 'volatility_5',
                    'trend_strength', 'body_ratio', 'volume_ratio', 'hour',
                    'is_london_session', 'is_ny_session', 'is_asian_session'
                ]
                
                feature_vector = []
                for col in feature_columns:
                    if col in latest_features and not pd.isna(latest_features[col]):
                        feature_vector.append(latest_features[col])
                    else:
                        feature_vector.append(0)
                
                feature_vector = np.array(feature_vector).reshape(1, -1)
                
                # Scale features
                try:
                    feature_vector_scaled = self.scaler.transform(feature_vector)
                except:
                    # If scaler not fitted, use raw features
                    feature_vector_scaled = feature_vector
                
                # Get predictions
                breakout_prob = self.breakout_model.predict_proba(feature_vector_scaled)[0][1]
                volatility_pred = self.volatility_predictor.predict(feature_vector_scaled)[0]
                pair_score = self.pair_scorer.predict(feature_vector_scaled)[0]
                
                # Calculate confidence based on multiple factors
                confidence = self._calculate_confidence(
                    breakout_prob, volatility_pred, pair_score, latest_features
                )
                
                # Determine signal
                signal = self._determine_signal(
                    breakout_prob, volatility_pred, pair_score, confidence, latest_features
                )
                
                # Calculate entry/exit levels
                entry_levels = self._calculate_entry_levels(df, latest_features)
                
                scores[pair] = {
                    'score': float(pair_score),
                    'confidence': float(confidence),
                    'signal': signal,
                    'breakout_probability': float(breakout_prob),
                    'volatility_prediction': float(volatility_pred),
                    'entry_levels': entry_levels,
                    'reason': self._get_signal_reason(signal, latest_features)
                }
                
            except Exception as e:
                logger.error(f"Error scoring pair {pair}: {e}")
                scores[pair] = {
                    'score': 0,
                    'confidence': 0,
                    'signal': 'HOLD',
                    'reason': f'Analysis error: {str(e)}'
                }
        
        return scores
    
    def _calculate_confidence(self, breakout_prob: float, volatility_pred: float, 
                            pair_score: float, features: pd.Series) -> float:
        """Calculate confidence score for the signal"""
        try:
            confidence_factors = []
            
            # Breakout probability factor
            confidence_factors.append(min(breakout_prob * 2, 1.0))
            
            # Volatility factor (moderate volatility is good)
            vol_factor = 1 - abs(volatility_pred - 0.15) / 0.15  # Target 15% volatility
            confidence_factors.append(max(0, min(vol_factor, 1.0)))
            
            # Pair score factor
            confidence_factors.append(min(max(pair_score, 0), 1.0))
            
            # RSI factor (avoid extreme RSI)
            if 'rsi' in features and not pd.isna(features['rsi']):
                rsi_factor = 1 - abs(features['rsi'] - 50) / 50
                confidence_factors.append(max(0, rsi_factor))
            
            # Trend strength factor
            if 'trend_strength' in features and not pd.isna(features['trend_strength']):
                trend_factor = min(features['trend_strength'] / 2, 1.0)
                confidence_factors.append(max(0, trend_factor))
            
            # MACD factor
            if 'macd' in features and 'macd_signal' in features:
                if not pd.isna(features['macd']) and not pd.isna(features['macd_signal']):
                    macd_diff = abs(features['macd'] - features['macd_signal'])
                    macd_factor = min(macd_diff * 1000, 1.0)  # Scale MACD difference
                    confidence_factors.append(macd_factor)
            
            # Calculate weighted average
            if confidence_factors:
                return np.mean(confidence_factors)
            else:
                return 0.5
                
        except Exception as e:
            logger.error(f"Error calculating confidence: {e}")
            return 0.5
    
    def _determine_signal(self, breakout_prob: float, volatility_pred: float, 
                         pair_score: float, confidence: float, features: pd.Series) -> str:
        """Determine trading signal based on analysis"""
        try:
            # High confidence threshold
            if confidence < self.confidence_threshold:
                return 'HOLD'
            
            # Check for strong breakout signal
            if breakout_prob > 0.7 and pair_score > 0.6:
                # Determine direction based on momentum and RSI
                if 'momentum_5' in features and not pd.isna(features['momentum_5']):
                    if features['momentum_5'] > 0.001:  # Positive momentum
                        return 'BUY'
                    elif features['momentum_5'] < -0.001:  # Negative momentum
                        return 'SELL'
                
                # Fallback to RSI-based direction
                if 'rsi' in features and not pd.isna(features['rsi']):
                    if features['rsi'] < 40:  # Oversold
                        return 'BUY'
                    elif features['rsi'] > 60:  # Overbought
                        return 'SELL'
            
            # Medium confidence signals
            elif confidence > 0.6 and breakout_prob > 0.5:
                if pair_score > 0.5:
                    if 'momentum_5' in features and not pd.isna(features['momentum_5']):
                        if features['momentum_5'] > 0.0005:
                            return 'BUY'
                        elif features['momentum_5'] < -0.0005:
                            return 'SELL'
            
            return 'HOLD'
            
        except Exception as e:
            logger.error(f"Error determining signal: {e}")
            return 'HOLD'
    
    def _calculate_entry_levels(self, df: pd.DataFrame, features: pd.Series) -> Dict:
        """Calculate entry, stop loss, and take profit levels"""
        try:
            current_price = df['close'].iloc[-1]
            atr = features.get('atr', current_price * 0.001)  # Default 0.1% ATR
            
            # Dynamic stop loss based on ATR
            stop_loss_distance = atr * 2  # 2x ATR for stop loss
            
            # Take profit based on risk-reward ratio
            risk_reward_ratio = 2.0  # 1:2 risk-reward
            take_profit_distance = stop_loss_distance * risk_reward_ratio
            
            # Determine direction for levels
            signal = self._determine_signal(
                features.get('breakout_probability', 0.5),
                features.get('volatility_prediction', 0.1),
                features.get('pair_score', 0.5),
                features.get('confidence', 0.5),
                features
            )
            
            if signal == 'BUY':
                entry_price = current_price
                stop_loss = entry_price - stop_loss_distance
                take_profit = entry_price + take_profit_distance
            elif signal == 'SELL':
                entry_price = current_price
                stop_loss = entry_price + stop_loss_distance
                take_profit = entry_price - take_profit_distance
            else:
                return {
                    'entry_price': current_price,
                    'stop_loss': current_price,
                    'take_profit': current_price,
                    'risk_reward_ratio': 0
                }
            
            return {
                'entry_price': float(entry_price),
                'stop_loss': float(stop_loss),
                'take_profit': float(take_profit),
                'risk_reward_ratio': float(risk_reward_ratio),
                'stop_loss_distance': float(stop_loss_distance),
                'take_profit_distance': float(take_profit_distance)
            }
            
        except Exception as e:
            logger.error(f"Error calculating entry levels: {e}")
            current_price = df['close'].iloc[-1]
            return {
                'entry_price': float(current_price),
                'stop_loss': float(current_price),
                'take_profit': float(current_price),
                'risk_reward_ratio': 0
            }
    
    def _get_signal_reason(self, signal: str, features: pd.Series) -> str:
        """Generate human-readable reason for the signal"""
        try:
            reasons = []
            
            if signal == 'HOLD':
                reasons.append("Insufficient signal strength")
            else:
                if 'breakout_probability' in features and features['breakout_probability'] > 0.6:
                    reasons.append(f"Strong breakout probability ({features['breakout_probability']:.2f})")
                
                if 'momentum_5' in features and not pd.isna(features['momentum_5']):
                    if features['momentum_5'] > 0.001:
                        reasons.append("Positive momentum")
                    elif features['momentum_5'] < -0.001:
                        reasons.append("Negative momentum")
                
                if 'rsi' in features and not pd.isna(features['rsi']):
                    if features['rsi'] < 40:
                        reasons.append("Oversold conditions")
                    elif features['rsi'] > 60:
                        reasons.append("Overbought conditions")
                
                if 'trend_strength' in features and not pd.isna(features['trend_strength']):
                    if features['trend_strength'] > 1.0:
                        reasons.append("Strong trend")
            
            return "; ".join(reasons) if reasons else "No clear signal"
            
        except Exception as e:
            logger.error(f"Error generating signal reason: {e}")
            return "Analysis error"
    
    def train_models(self, training_data: List[Dict]):
        """
        Train AI models with historical trade data
        
        Args:
            training_data: List of trade dictionaries with features and outcomes
        """
        try:
            if not training_data or len(training_data) < 50:
                logger.warning("Insufficient training data for model training")
                return
            
            # Prepare training data
            X = []
            y_breakout = []
            y_volatility = []
            y_score = []
            
            for trade in training_data:
                if 'features' not in trade or 'outcome' not in trade:
                    continue
                
                features = trade['features']
                outcome = trade['outcome']
                
                # Prepare feature vector
                feature_columns = [
                    'rsi', 'atr_ratio', 'macd', 'macd_signal', 'bb_position',
                    'ma_distance', 'momentum_5', 'momentum_10', 'volatility_5',
                    'trend_strength', 'body_ratio', 'volume_ratio', 'hour',
                    'is_london_session', 'is_ny_session', 'is_asian_session'
                ]
                
                feature_vector = []
                for col in feature_columns:
                    if col in features and not pd.isna(features[col]):
                        feature_vector.append(features[col])
                    else:
                        feature_vector.append(0)
                
                X.append(feature_vector)
                
                # Prepare targets
                y_breakout.append(1 if outcome['profitable'] else 0)
                y_volatility.append(outcome.get('volatility', 0.1))
                y_score.append(outcome.get('score', 0.5))
            
            X = np.array(X)
            y_breakout = np.array(y_breakout)
            y_volatility = np.array(y_volatility)
            y_score = np.array(y_score)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data
            X_train, X_test, y_breakout_train, y_breakout_test = train_test_split(
                X_scaled, y_breakout, test_size=0.2, random_state=42
            )
            
            # Train breakout model
            self.breakout_model.fit(X_train, y_breakout_train)
            breakout_pred = self.breakout_model.predict(X_test)
            breakout_accuracy = accuracy_score(y_breakout_test, breakout_pred)
            
            # Train volatility predictor
            self.volatility_predictor.fit(X_train, y_volatility)
            volatility_pred = self.volatility_predictor.predict(X_test)
            volatility_mse = np.mean((y_volatility - volatility_pred) ** 2)
            
            # Train pair scorer
            self.pair_scorer.fit(X_train, y_score)
            score_pred = self.pair_scorer.predict(X_test)
            score_mse = np.mean((y_score - score_pred) ** 2)
            
            # Save models
            self._save_models()
            
            logger.info(f"Models trained successfully:")
            logger.info(f"Breakout accuracy: {breakout_accuracy:.3f}")
            logger.info(f"Volatility MSE: {volatility_mse:.6f}")
            logger.info(f"Score MSE: {score_mse:.6f}")
            
        except Exception as e:
            logger.error(f"Error training models: {e}")
    
    def _save_models(self):
        """Save trained models to disk"""
        try:
            joblib.dump(self.breakout_model, os.path.join(self.models_path, 'breakout_model.pkl'))
            joblib.dump(self.volatility_predictor, os.path.join(self.models_path, 'volatility_predictor.pkl'))
            joblib.dump(self.pair_scorer, os.path.join(self.models_path, 'pair_scorer.pkl'))
            joblib.dump(self.scaler, os.path.join(self.models_path, 'scaler.pkl'))
            logger.info("Models saved successfully")
        except Exception as e:
            logger.error(f"Error saving models: {e}")
    
    def update_trade_count(self):
        """Update trade count and retrain if necessary"""
        self.trade_count += 1
        
        if self.trade_count >= self.retrain_frequency:
            logger.info("Retraining models due to trade count threshold")
            # This would typically load recent trade data and retrain
            # For now, we'll just reset the counter
            self.trade_count = 0

# Example usage and testing
if __name__ == "__main__":
    # Initialize AI engine
    ai_engine = AIAnalysisEngine()
    
    # Create sample data for testing
    dates = pd.date_range(start='2024-01-01', periods=100, freq='15min')
    sample_data = pd.DataFrame({
        'datetime': dates,
        'open': np.random.randn(100).cumsum() + 1.1000,
        'high': np.random.randn(100).cumsum() + 1.1050,
        'low': np.random.randn(100).cumsum() + 1.0950,
        'close': np.random.randn(100).cumsum() + 1.1000,
        'volume': np.random.randint(1000, 5000, 100)
    })
    
    # Calculate basic indicators
    from data_fetch import MarketDataFetcher
    fetcher = MarketDataFetcher()
    sample_data = fetcher.calculate_technical_indicators(sample_data)
    
    # Extract features
    features = ai_engine.extract_features(sample_data)
    print(f"Extracted {len(features.columns)} features")
    
    # Score the pair
    market_data = {'EURUSD': sample_data}
    scores = ai_engine.score_pairs(market_data)
    print("Pair scores:", scores)
