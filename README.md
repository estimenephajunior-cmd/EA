# 🤖 AI-Enhanced Trading System

A fully autonomous, AI-powered forex trading system that combines machine learning with automated execution, real-time analytics, and strict risk management.

## 🎯 System Overview

This system is designed to operate like a professional quant trading desk with the following key objectives:

- **Starting Balance**: $10,000
- **Max Daily Drawdown**: $100
- **Target Daily Profit**: $150+
- **Multi-pair Forex Trading**: EUR/USD, GBP/USD, USD/JPY, USD/CHF, AUD/USD, etc.
- **Continuous Learning**: AI adapts and improves over time

## 🏗️ Architecture

### Core Components

1. **Data Layer** (`src/data_fetch.py`)
   - Real-time and historical market data collection
   - Technical indicator calculation
   - SQLite database storage
   - MetaTrader 5 integration

2. **AI Analysis Engine** (`src/ai_analysis.py`)
   - Machine learning models for signal generation
   - Pair scoring and ranking
   - Breakout probability prediction
   - Feature engineering and pattern recognition

3. **Trade Execution** (`src/trade_execution.py`)
   - Automated order execution via MT5
   - Opening Range Breakout (ORB) detection
   - Position management and tracking
   - Dynamic stop-loss and take-profit

4. **Risk Management** (`src/risk_manager.py`)
   - Daily P&L monitoring
   - Position sizing and risk limits
   - Trading halt conditions
   - Drawdown protection

5. **Real-time Dashboard** (`src/dashboard.py`)
   - Live performance monitoring
   - Trade analytics and visualization
   - Risk metrics display
   - System status monitoring

6. **Feedback Loop** (`src/feedback_loop.py`)
   - Trade outcome analysis
   - Model performance evaluation
   - Continuous learning and retraining
   - Feature importance tracking

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- MetaTrader 5 terminal
- Windows OS (for MT5 compatibility)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ai-trading-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure MetaTrader 5**
   - Install MetaTrader 5
   - Create a demo account
   - Update `config.yaml` with your MT5 credentials

4. **Configure the system**
   ```bash
   # Edit config.yaml with your settings
   nano config.yaml
   ```

5. **Run the system**
   ```bash
   # Run trading system only
   python src/main.py --mode trading
   
   # Run dashboard only
   python src/main.py --mode dashboard
   
   # Run both (recommended)
   python src/main.py --mode both
   ```

## ⚙️ Configuration

### Key Configuration Parameters

```yaml
# Risk Management
capital: 10000
max_daily_loss: 100
target_daily_profit: 150
max_concurrent_trades: 3
risk_per_trade: 0.01

# Trading Pairs
forex_pairs:
  - "EURUSD"
  - "GBPUSD"
  - "USDJPY"
  - "USDCHF"
  - "AUDUSD"

# AI Settings
ai:
  confidence_threshold: 0.7
  retrain_frequency: 100
  lookback_periods: 100

# ORB Settings
orb:
  range_minutes: 15
  breakout_confirmation_candles: 2
  min_breakout_strength: 0.5
```

## 📊 Features

### AI-Powered Signal Generation
- **Breakout Detection**: Identifies Opening Range Breakout patterns
- **Momentum Analysis**: RSI, MACD, and trend strength indicators
- **Volatility Prediction**: ATR-based volatility forecasting
- **Pair Scoring**: Ranks pairs by trading opportunity

### Risk Management
- **Daily Loss Limit**: Automatically stops trading at -$100
- **Profit Target**: Locks in profits at +$150
- **Position Sizing**: Dynamic sizing based on risk parameters
- **Trailing Stops**: Automatic profit protection

### Real-time Monitoring
- **Live Dashboard**: Streamlit-based monitoring interface
- **Performance Metrics**: Win rate, P&L, drawdown tracking
- **Trade Analytics**: Detailed trade analysis and visualization
- **Risk Alerts**: Real-time risk status monitoring

### Continuous Learning
- **Trade Analysis**: Post-trade outcome analysis
- **Model Retraining**: Automatic model improvement
- **Feature Importance**: Tracks which features matter most
- **Performance Tracking**: Monitors model accuracy over time

## 🔧 Usage

### Starting the System

```bash
# Full system with dashboard
python src/main.py --mode both

# Trading only (headless)
python src/main.py --mode trading

# Dashboard only
python src/main.py --mode dashboard
```

### Dashboard Access

Once running, access the dashboard at:
- **URL**: http://localhost:8501
- **Features**: Live monitoring, trade history, performance charts

### Monitoring

The system provides comprehensive logging:
- **Logs**: `data/logs/trading_system.log`
- **Database**: `data/trading.db`
- **Models**: `models/` directory

## 📈 Performance Monitoring

### Key Metrics

- **Win Rate**: Percentage of profitable trades
- **Profit Factor**: Gross profit / Gross loss
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Sharpe Ratio**: Risk-adjusted returns
- **Daily P&L**: Real-time profit/loss tracking

### Risk Alerts

The system will automatically halt trading when:
- Daily loss reaches -$100
- Daily profit reaches +$150
- Maximum concurrent trades exceeded
- Insufficient margin available

## 🛠️ Development

### Project Structure

```
ai-trading-system/
├── src/
│   ├── data_fetch.py          # Market data collection
│   ├── ai_analysis.py         # AI signal generation
│   ├── trade_execution.py     # Order execution
│   ├── risk_manager.py        # Risk management
│   ├── dashboard.py           # Real-time dashboard
│   ├── feedback_loop.py       # Continuous learning
│   └── main.py               # Main orchestrator
├── data/
│   ├── historical/            # Historical data
│   ├── logs/                 # System logs
│   └── trading.db            # SQLite database
├── models/                   # AI models
├── config.yaml              # Configuration
├── requirements.txt         # Dependencies
└── README.md               # This file
```

### Adding New Features

1. **New Indicators**: Add to `data_fetch.py`
2. **New AI Models**: Extend `ai_analysis.py`
3. **New Risk Rules**: Modify `risk_manager.py`
4. **Dashboard Widgets**: Update `dashboard.py`

### Testing

```bash
# Run individual components
python src/data_fetch.py
python src/ai_analysis.py
python src/trade_execution.py
python src/risk_manager.py
python src/feedback_loop.py
```

## ⚠️ Risk Disclaimer

**IMPORTANT**: This system is for educational and research purposes only. Trading forex involves substantial risk of loss and is not suitable for all investors. Past performance does not guarantee future results.

### Risk Warnings

- **High Risk**: Forex trading can result in significant losses
- **Demo Trading**: Always test with demo accounts first
- **Capital Risk**: Never risk more than you can afford to lose
- **Market Risk**: Markets can move against you rapidly
- **Technical Risk**: System failures can result in losses

### Recommended Practices

1. **Start Small**: Begin with minimum position sizes
2. **Monitor Closely**: Watch the system during initial runs
3. **Use Demo First**: Test thoroughly before live trading
4. **Set Limits**: Always use stop-loss orders
5. **Regular Backups**: Backup your configuration and data

## 🔄 System Updates

### Model Retraining

The system automatically retrains AI models when:
- Performance drops below threshold
- Sufficient new trade data is available
- Manual retraining is triggered

### Configuration Updates

- **Live Updates**: Some config changes require restart
- **Risk Parameters**: Changes take effect immediately
- **Trading Pairs**: Can be modified without restart

## 📞 Support

### Troubleshooting

1. **MT5 Connection Issues**
   - Verify MT5 is running
   - Check login credentials
   - Ensure demo account is active

2. **Data Fetching Problems**
   - Check internet connection
   - Verify symbol names
   - Check MT5 market hours

3. **AI Model Issues**
   - Ensure sufficient training data
   - Check model file permissions
   - Verify feature calculations

### Logs and Debugging

- **System Logs**: `data/logs/trading_system.log`
- **Database**: Use SQLite browser to inspect data
- **Console Output**: Real-time system status

## 📚 Additional Resources

- **MetaTrader 5 Documentation**: [MT5 Python API](https://www.mql5.com/en/docs/integration/python_metatrader5)
- **Streamlit Documentation**: [Streamlit Docs](https://docs.streamlit.io/)
- **Scikit-learn Guide**: [ML Guide](https://scikit-learn.org/stable/)
- **Forex Trading Basics**: [Forex Education](https://www.investopedia.com/forex/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Remember**: This is a sophisticated trading system that requires careful configuration and monitoring. Always test thoroughly and never risk more than you can afford to lose.
