"""Event-driven backtesting engine for Indian equities."""
from .costs import CostModel
from .data import LookAheadError, MarketView, PanelDataHandler, ParquetDataHandler
from .engine import Backtest, BacktestResult
from .events import CostBreakdown, FillEvent, MarketEvent, OrderEvent, Side, SignalEvent
from .execution import NextClose, NextOpen, SimulatedBroker
from .portfolio import Portfolio
from .risk import RiskManager
from .strategy import Strategy

__version__ = "0.1.0"
