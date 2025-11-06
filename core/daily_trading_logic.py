"""
Daily Trading Logic - Comprehensive Trading System
====================================================

Implements multiple trading styles for daily trading:
1. Scalping Logic
2. Momentum Trading Logic
3. Range Trading Logic
4. Swing Trading Logic
5. Arbitrage Logic
6. Session-Based Trading Logic

All strategies follow the baseline daily trading structure with time segmentation
and market context classification.
"""

from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
import pandas as pd
import numpy as np


# ============================================================================
# BASELINE DAILY TRADING STRUCTURE (Universal Rules)
# ============================================================================

class MarketSession:
    """Market session time definitions (UTC)"""
    TOKYO_START = 0   # 00:00 UTC
    TOKYO_END = 9     # 09:00 UTC
    LONDON_START = 7  # 07:00 UTC
    LONDON_END = 16   # 16:00 UTC
    NY_START = 12     # 12:00 UTC
    NY_END = 21       # 21:00 UTC
    OVERLAP_START = 12  # London/NY overlap
    OVERLAP_END = 16


def get_current_session(utc_time: Optional[datetime] = None) -> str:
    """
    Identify current trading session.
    Returns: 'tokyo', 'london', 'ny', 'overlap', 'post_ny'
    """
    if utc_time is None:
        utc_time = datetime.now(timezone.utc)
    
    hour = utc_time.hour
    
    # Overlap takes priority
    if MarketSession.OVERLAP_START <= hour < MarketSession.OVERLAP_END:
        return 'overlap'
    elif MarketSession.TOKYO_START <= hour < MarketSession.TOKYO_END:
        return 'tokyo'
    elif MarketSession.LONDON_START <= hour < MarketSession.LONDON_END:
        return 'london'
    elif MarketSession.NY_START <= hour < MarketSession.NY_END:
        return 'ny'
    else:
        return 'post_ny'


def classify_market_context(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Market Context Classification:
    - Identify market structure (trend or range)
    - Identify session volatility (quiet or expanding)
    - Identify key levels
    """
    if len(df) < 50:
        return {'structure': 'unknown', 'volatility': 'unknown', 'levels': {}}
    
    last = df.iloc[-1]
    lookback = min(50, len(df))
    recent = df.tail(lookback)
    
    # Structure: Trend or Range
    ma20 = recent['close'].rolling(20).mean()
    ma50 = recent['close'].rolling(50).mean() if len(recent) >= 50 else ma20
    
    price_range = recent['high'].max() - recent['low'].min()
    price_center = recent['close'].mean()
    range_pct = (price_range / price_center) * 100 if price_center > 0 else 0
    
    # Trend if price consistently above/below MA and range > threshold
    is_uptrend = (last['close'] > ma20.iloc[-1] and ma20.iloc[-1] > ma50.iloc[-1]) if len(ma50) > 0 else False
    is_downtrend = (last['close'] < ma20.iloc[-1] and ma20.iloc[-1] < ma50.iloc[-1]) if len(ma50) > 0 else False
    
    if is_uptrend or is_downtrend:
        structure = 'trend'
    elif range_pct < 2.0:  # Tight range
        structure = 'range'
    else:
        structure = 'transition'
    
    # Volatility: Quiet or Expanding
    atr = recent['high'].sub(recent['low']).abs().rolling(14).mean().iloc[-1]
    atr_pct = (atr / last['close']) * 100 if last['close'] > 0 else 0
    
    if atr_pct < 1.0:
        volatility = 'quiet'
    elif atr_pct > 3.0:
        volatility = 'expanding'
    else:
        volatility = 'normal'
    
    # Key Levels
    levels = {
        'session_high': float(recent['high'].max()),
        'session_low': float(recent['low'].min()),
        'prev_day_high': float(df['high'].iloc[-24:].max()) if len(df) >= 24 else float(recent['high'].max()),
        'prev_day_low': float(df['low'].iloc[-24:].min()) if len(df) >= 24 else float(recent['low'].min()),
        'support': float(recent['low'].min()),
        'resistance': float(recent['high'].max()),
    }
    
    return {
        'structure': structure,
        'trend_direction': 'up' if is_uptrend else ('down' if is_downtrend else 'neutral'),
        'volatility': volatility,
        'levels': levels,
        'range_pct': range_pct
    }


# ============================================================================
# 1. SCALPING LOGIC
# ============================================================================

def evaluate_scalping_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Scalping: Small, frequent profits during high liquidity (1m-5m timeframes).
    Focus: London open (07:00-09:00 UTC) and NY open (12:00-14:00 UTC).
    """
    df = context.get('df')
    timeframe = context.get('timeframe', '').lower()
    session = get_current_session()
    
    if df is None or len(df) < 20:
        return []
    
    # Only on short timeframes
    if timeframe not in ('1min', '5min'):
        return []
    
    # Best sessions for scalping
    if session not in ('london', 'ny', 'overlap'):
        return []
    
    setups = []
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    
    # Calculate EMAs
    if 'ema9' not in df.columns:
        df['ema9'] = df['close'].ewm(span=9, adjust=False).mean()
    if 'ema20' not in df.columns:
        df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    
    ema9 = float(df['ema9'].iloc[-1])
    ema20 = float(df['ema20'].iloc[-1])
    price = float(last['close'])
    
    # RSI (short period for scalping)
    if 'rsi' not in df.columns:
        from pattern_logic import rsi
        df['rsi'] = rsi(df['close'], period=5)
    rsi_val = float(df['rsi'].iloc[-1])
    
    # Volume check
    vol_ma = float(df['volume'].rolling(10).mean().iloc[-1]) if 'volume' in df.columns else 0
    current_vol = float(last.get('volume', 0))
    vol_surge = current_vol >= 1.2 * vol_ma if vol_ma > 0 else False
    
    # VWAP
    if 'vwap' in df.columns:
        vwap = float(df['vwap'].iloc[-1])
        vwap_break = (float(prev['close']) < vwap and price > vwap) or (float(prev['close']) > vwap and price < vwap)
    else:
        vwap_break = False
    
    # Entry Logic: Micro-trend or VWAP break with volume
    if price > ema9 > ema20 and rsi_val > 50 and rsi_val < 70:  # Bullish micro-trend
        if vol_surge or vwap_break:
            stop = float(min(df['low'].tail(5).min(), price * 0.997))  # Tight SL: 0.3%
            risk = price - stop
            tp = price + 0.5 * risk  # Target: 0.5% (scalp)
            setups.append({
                'name': 'Scalp Long',
                'side': 'BUY',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp, 8),
                'rr': 0.5,
                'risk_pct': 0.5,  # 0.5% risk
                'strategy': 'scalping'
            })
    
    if price < ema9 < ema20 and rsi_val < 50 and rsi_val > 30:  # Bearish micro-trend
        if vol_surge or vwap_break:
            stop = float(max(df['high'].tail(5).max(), price * 1.003))
            risk = stop - price
            tp = price - 0.5 * risk
            setups.append({
                'name': 'Scalp Short',
                'side': 'SELL',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp, 8),
                'rr': 0.5,
                'risk_pct': 0.5,
                'strategy': 'scalping'
            })
    
    return setups


# ============================================================================
# 2. MOMENTUM TRADING LOGIC
# ============================================================================

def evaluate_momentum_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Momentum: Capture strong directional moves (best during London→NY overlap).
    """
    df = context.get('df')
    timeframe = context.get('timeframe', '').lower()
    session = get_current_session()
    
    if df is None or len(df) < 50:
        return []
    
    # 5m-1h timeframes
    if timeframe not in ('5min', '15min', '30min', '1h'):
        return []
    
    # Best during overlap
    if session not in ('london', 'ny', 'overlap'):
        return []
    
    setups = []
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    
    # Volume check
    vol_ma = float(df['volume'].rolling(10).mean().iloc[-1]) if 'volume' in df.columns else 0
    current_vol = float(last.get('volume', 0))
    vol_surge = current_vol >= 1.5 * vol_ma if vol_ma > 0 else False
    
    # MACD
    if 'macd_hist' in df.columns:
        macd_hist = float(df['macd_hist'].iloc[-1])
        macd_expanding = abs(macd_hist) > abs(float(df['macd_hist'].iloc[-2])) if len(df) >= 2 else False
    else:
        macd_expanding = False
    
    # RSI
    if 'rsi' not in df.columns:
        from pattern_logic import rsi
        df['rsi'] = rsi(df['close'], period=14)
    rsi_val = float(df['rsi'].iloc[-1])
    
    # Momentum ignition: large candle breaking consolidation
    candle_size = abs(float(last['close']) - float(last['open']))
    body_pct = (candle_size / float(last['close'])) * 100 if last['close'] > 0 else 0
    
    price = float(last['close'])
    
    # Bullish momentum
    if (body_pct > 0.5 and  # Large body
        price > float(prev['high']) and  # Breakout
        vol_surge and
        rsi_val > 50 and rsi_val < 70 and
        macd_expanding):
        
        stop = float(df['low'].tail(10).min())
        risk = price - stop
        tp1 = price + 1.5 * risk  # First target: 1.5R
        setups.append({
            'name': 'Momentum Long',
            'side': 'BUY',
            'entry': round(price, 8),
            'stop': round(stop, 8),
            'tp': round(tp1, 8),
            'rr': 1.5,
            'risk_pct': 1.0,
            'strategy': 'momentum'
        })
    
    # Bearish momentum
    if (body_pct > 0.5 and
        price < float(prev['low']) and
        vol_surge and
        rsi_val < 50 and rsi_val > 30 and
        macd_expanding):
        
        stop = float(df['high'].tail(10).max())
        risk = stop - price
        tp1 = price - 1.5 * risk
        setups.append({
            'name': 'Momentum Short',
            'side': 'SELL',
            'entry': round(price, 8),
            'stop': round(stop, 8),
            'tp': round(tp1, 8),
            'rr': 1.5,
            'risk_pct': 1.0,
            'strategy': 'momentum'
        })
    
    return setups


# ============================================================================
# 3. RANGE TRADING LOGIC
# ============================================================================

def evaluate_range_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Range Trading: Trade between well-defined support & resistance (15m-1h).
    Best during Tokyo session (quiet consolidation).
    """
    df = context.get('df')
    timeframe = context.get('timeframe', '').lower()
    session = get_current_session()
    market_ctx = classify_market_context(df)
    
    if df is None or len(df) < 50:
        return []
    
    # 15m-1h timeframes
    if timeframe not in ('15min', '30min', '1h'):
        return []
    
    # Range structure required
    if market_ctx['structure'] != 'range':
        return []
    
    # Avoid major session openings
    if session in ('london', 'ny', 'overlap'):
        return []
    
    setups = []
    last = df.iloc[-1]
    price = float(last['close'])
    
    levels = market_ctx['levels']
    support = levels['support']
    resistance = levels['resistance']
    range_size = resistance - support
    
    # RSI
    if 'rsi' not in df.columns:
        from pattern_logic import rsi
        df['rsi'] = rsi(df['close'], period=14)
    rsi_val = float(df['rsi'].iloc[-1])
    
    # Entry: Long near support (RSI < 30)
    support_distance = abs(price - support) / support if support > 0 else 1.0
    if support_distance < 0.01 and rsi_val < 30:  # Within 1% of support
        # Check for rejection candle
        lower_wick = float(min(last['open'], last['close'])) - float(last['low'])
        if lower_wick > 0:
            stop = support * 0.998  # Slightly outside range
            risk = price - stop
            tp = resistance * 0.998  # Target opposite boundary
            setups.append({
                'name': 'Range Long',
                'side': 'BUY',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp, 8),
                'rr': (tp - price) / risk if risk > 0 else 1.5,
                'risk_pct': 1.0,
                'strategy': 'range'
            })
    
    # Entry: Short near resistance (RSI > 70)
    resistance_distance = abs(price - resistance) / resistance if resistance > 0 else 1.0
    if resistance_distance < 0.01 and rsi_val > 70:
        # Check for rejection candle
        upper_wick = float(last['high']) - float(max(last['open'], last['close']))
        if upper_wick > 0:
            stop = resistance * 1.002
            risk = stop - price
            tp = support * 1.002
            setups.append({
                'name': 'Range Short',
                'side': 'SELL',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp, 8),
                'rr': (price - tp) / risk if risk > 0 else 1.5,
                'risk_pct': 1.0,
                'strategy': 'range'
            })
    
    return setups


# ============================================================================
# 4. SWING TRADING LOGIC
# ============================================================================

def evaluate_swing_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Swing Trading: Capture multi-day moves (4H-1D timeframes).
    Higher RR (2-3:1), fewer trades.
    """
    df = context.get('df')
    timeframe = context.get('timeframe', '').lower()
    market_ctx = classify_market_context(df)
    
    if df is None or len(df) < 100:
        return []
    
    # 4H-1D timeframes
    if timeframe not in ('4h', '1d'):
        return []
    
    # Trend structure required
    if market_ctx['structure'] != 'trend':
        return []
    
    setups = []
    last = df.iloc[-1]
    price = float(last['close'])
    
    # EMAs
    if 'ema20' not in df.columns:
        df['ema20'] = df['close'].ewm(span=20, adjust=False).mean()
    if 'ema50' not in df.columns:
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    ema20 = float(df['ema20'].iloc[-1])
    ema50 = float(df['ema50'].iloc[-1])
    
    # Volume/OBV
    if 'volume' in df.columns:
        recent_vol = float(df['volume'].tail(20).mean())
        current_vol = float(last.get('volume', 0))
        vol_rising = current_vol > recent_vol
    else:
        vol_rising = False
    
    # Uptrend: EMA20 > EMA50, price breaking structure
    if ema20 > ema50 and market_ctx['trend_direction'] == 'up':
        # Entry on retest of broken resistance (now support)
        support = market_ctx['levels']['support']
        if abs(price - support) / price < 0.02:  # Near support
            stop = support * 0.98
            risk = price - stop
            tp1 = price + 1.5 * risk  # TP1: 1.5R
            tp2 = price + 3.0 * risk  # TP2: 3R
            setups.append({
                'name': 'Swing Long',
                'side': 'BUY',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp1, 8),
                'tp2': round(tp2, 8),
                'rr': 2.0,
                'risk_pct': 1.5,
                'strategy': 'swing'
            })
    
    # Downtrend
    if ema20 < ema50 and market_ctx['trend_direction'] == 'down':
        resistance = market_ctx['levels']['resistance']
        if abs(price - resistance) / price < 0.02:
            stop = resistance * 1.02
            risk = stop - price
            tp1 = price - 1.5 * risk
            tp2 = price - 3.0 * risk
            setups.append({
                'name': 'Swing Short',
                'side': 'SELL',
                'entry': round(price, 8),
                'stop': round(stop, 8),
                'tp': round(tp1, 8),
                'tp2': round(tp2, 8),
                'rr': 2.0,
                'risk_pct': 1.5,
                'strategy': 'swing'
            })
    
    return setups


# ============================================================================
# 5. ARBITRAGE LOGIC (Placeholder - requires exchange API)
# ============================================================================

def evaluate_arbitrage_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Arbitrage: Exploit price inefficiencies (requires exchange API integration).
    Note: This is a placeholder - full implementation requires real-time order book data.
    """
    # Placeholder - would need exchange API integration
    return []


# ============================================================================
# 6. SESSION-BASED TRADING LOGIC
# ============================================================================

def evaluate_session_based_signals(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Session-Based: Use daily volatility cycles for timed entries.
    Pattern: Asia consolidates → London breaks out → NY reverses/continues.
    """
    df = context.get('df')
    timeframe = context.get('timeframe', '').lower()
    session = get_current_session()
    
    if df is None or len(df) < 100:
        return []
    
    # 15m-1h timeframes
    if timeframe not in ('15min', '30min', '1h'):
        return []
    
    setups = []
    last = df.iloc[-1]
    price = float(last['close'])
    
    # Get Asia session range (00:00-09:00 UTC)
    # In practice, would track this from previous session
    lookback = min(100, len(df))
    recent = df.tail(lookback)
    asia_high = float(recent['high'].max())
    asia_low = float(recent['low'].min())
    asia_range = asia_high - asia_low
    
    # London breakout from Asia range
    if session == 'london':
        # Breakout above Asia high
        if price > asia_high * 1.001:  # 0.1% breakout
            vol_ok = float(last.get('volume', 0)) > float(df['volume'].rolling(20).mean().iloc[-1]) if 'volume' in df.columns else False
            if vol_ok:
                stop = asia_high * 0.999
                risk = price - stop
                tp = price + asia_range * 1.0  # Target: 1x Asia range
                setups.append({
                    'name': 'Session Breakout Long',
                    'side': 'BUY',
                    'entry': round(price, 8),
                    'stop': round(stop, 8),
                    'tp': round(tp, 8),
                    'rr': (tp - price) / risk if risk > 0 else 1.5,
                    'risk_pct': 1.0,
                    'strategy': 'session_based'
                })
        
        # Breakout below Asia low
        if price < asia_low * 0.999:
            vol_ok = float(last.get('volume', 0)) > float(df['volume'].rolling(20).mean().iloc[-1]) if 'volume' in df.columns else False
            if vol_ok:
                stop = asia_low * 1.001
                risk = stop - price
                tp = price - asia_range * 1.0
                setups.append({
                    'name': 'Session Breakout Short',
                    'side': 'SELL',
                    'entry': round(price, 8),
                    'stop': round(stop, 8),
                    'tp': round(tp, 8),
                    'rr': (price - tp) / risk if risk > 0 else 1.5,
                    'risk_pct': 1.0,
                    'strategy': 'session_based'
                })
    
    return setups


# ============================================================================
# 7. COMBINED DAILY TRADING SYSTEM
# ============================================================================

def evaluate_daily_trading_signals(context: Dict[str, Any], 
                                   enabled_strategies: List[str] = None) -> List[Dict[str, Any]]:
    """
    Combined system that evaluates all enabled strategies based on session and timeframe.
    
    Strategy selection by session:
    - 00:00-07:00 UTC (Tokyo): Range trading
    - 07:00-12:00 UTC (London): Momentum + Scalping
    - 12:00-16:00 UTC (Overlap): Momentum + Session breakout (most profitable)
    - 16:00-21:00 UTC (NY): Range/swing re-entries
    - 21:00-00:00 UTC (Post-NY): No trade / review
    
    Args:
        context: Dictionary with keys:
            - df: DataFrame with OHLCV data and indicators
            - timeframe: str (e.g., '1min', '5min', '15min', '30min', '1h', '4h', '1d')
            - session_info: Optional dict from SessionManager.get_session_info()
        enabled_strategies: List of strategy names to enable. Defaults to all except arbitrage.
    
    Returns:
        List of setup dictionaries compatible with pattern_logic format.
    """
    if enabled_strategies is None:
        enabled_strategies = ['scalping', 'momentum', 'range', 'swing', 'session_based']
    
    # Validate context
    df = context.get('df')
    if df is None or len(df) < 20:
        return []
    
    session = get_current_session()
    timeframe = context.get('timeframe', '').lower()
    
    all_setups = []
    
    # Strategy selection by session
    if session == 'tokyo':
        if 'range' in enabled_strategies:
            all_setups.extend(evaluate_range_signals(context))
    
    elif session == 'london':
        if 'scalping' in enabled_strategies and timeframe in ('1min', '5min'):
            all_setups.extend(evaluate_scalping_signals(context))
        if 'momentum' in enabled_strategies:
            all_setups.extend(evaluate_momentum_signals(context))
        if 'session_based' in enabled_strategies:
            all_setups.extend(evaluate_session_based_signals(context))
    
    elif session == 'overlap':
        if 'scalping' in enabled_strategies and timeframe in ('1min', '5min'):
            all_setups.extend(evaluate_scalping_signals(context))
        if 'momentum' in enabled_strategies:
            all_setups.extend(evaluate_momentum_signals(context))
        if 'session_based' in enabled_strategies:
            all_setups.extend(evaluate_session_based_signals(context))
    
    elif session == 'ny':
        if 'momentum' in enabled_strategies:
            all_setups.extend(evaluate_momentum_signals(context))
        if 'range' in enabled_strategies:
            all_setups.extend(evaluate_range_signals(context))
        if 'swing' in enabled_strategies and timeframe in ('4h', '1d'):
            all_setups.extend(evaluate_swing_signals(context))
    
    elif session == 'post_ny':
        # No trading during post-NY (review/reset)
        pass
    
    # Always check swing on higher timeframes (regardless of session)
    if 'swing' in enabled_strategies and timeframe in ('4h', '1d'):
        swing_setups = evaluate_swing_signals(context)
        # Avoid duplicates
        existing_setups = {(s['name'], s['side']) for s in all_setups}
        for setup in swing_setups:
            key = (setup['name'], setup['side'])
            if key not in existing_setups:
                all_setups.append(setup)
    
    return all_setups

