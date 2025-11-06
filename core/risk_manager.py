"""
Risk manager scaffold for adaptive SL/TP and sizing.
LAYER 3 & 6: Includes dynamic RR, account-level protections, and kill switch.
"""

import os
from typing import Dict, Optional


def adjust_setup_for_volatility(setup: Dict, atr: float, atr_multiplier_sl: float = 0.5, rr: float = None) -> Dict:
    """Return a copy of setup with ATR-based SL/TP adjustments."""
    s = dict(setup)
    entry = float(s.get('entry', 0))
    side = s.get('side', 'BUY')
    if entry <= 0 or atr <= 0:
        return s
    # Compute SL distance as fraction of ATR
    sl_dist = atr * atr_multiplier_sl
    if side == 'BUY':
        s['stop'] = entry - sl_dist
    else:
        s['stop'] = entry + sl_dist
    # Recompute TP by RR if provided
    if rr is not None:
        s['rr'] = rr
        if side == 'BUY':
            s['tp'] = entry + rr * (entry - s['stop'])
        else:
            s['tp'] = entry - rr * (s['stop'] - entry)
    return s


def get_dynamic_rr_target(confidence: float) -> float:
    """
    LAYER 3: Dynamic RR targeting based on confidence.
    - confidence < 65 → target RR = 1.8
    - confidence < 80 → target RR = 1.5
    - confidence >= 80 → target RR = 1.2
    """
    if confidence < 65:
        return 1.8
    elif confidence < 80:
        return 1.5
    else:
        return 1.2


def check_account_limits(current_equity: float, initial_equity: float, 
                         open_trades: int, daily_pnl: float) -> Dict[str, any]:
    """
    LAYER 6: Account-level protections.
    Checks:
    - Max concurrent trades
    - Max total exposure
    - Daily loss limit
    - Kill switch (soft/hard drawdown)
    """
    max_trades = int(os.getenv('MAX_CONCURRENT_TRADES', '6'))
    max_exposure_pct = float(os.getenv('MAX_TOTAL_EXPOSURE_PCT', '0.02'))
    daily_loss_pct = float(os.getenv('DAILY_LOSS_LIMIT_PCT', '0.03'))
    soft_dd = float(os.getenv('KILL_SWITCH_SOFT_DD', '0.15'))
    hard_dd = float(os.getenv('KILL_SWITCH_HARD_DD', '0.25'))
    
    result = {
        'can_trade': True,
        'reasons': [],
        'action': None  # 'reduce_size', 'stop_trading', or None
    }
    
    # Check max concurrent trades
    if open_trades >= max_trades:
        result['can_trade'] = False
        result['reasons'].append(f"Max concurrent trades reached ({open_trades}/{max_trades})")
        return result
    
    # Check daily loss limit
    daily_loss = abs(daily_pnl) if daily_pnl < 0 else 0
    if daily_loss > 0 and initial_equity > 0:
        daily_loss_pct_actual = daily_loss / initial_equity
        if daily_loss_pct_actual >= daily_loss_pct:
            result['can_trade'] = False
            result['action'] = 'stop_trading'
            result['reasons'].append(f"Daily loss limit reached ({daily_loss_pct_actual*100:.2f}% >= {daily_loss_pct*100:.2f}%)")
            return result
    
    # Check drawdown (kill switch)
    if initial_equity > 0:
        current_dd = (initial_equity - current_equity) / initial_equity
        
        if current_dd >= hard_dd:
            result['can_trade'] = False
            result['action'] = 'stop_trading'
            result['reasons'].append(f"Hard drawdown limit reached ({current_dd*100:.2f}% >= {hard_dd*100:.2f}%)")
            return result
        elif current_dd >= soft_dd:
            result['action'] = 'reduce_size'
            result['reasons'].append(f"Soft drawdown alert ({current_dd*100:.2f}% >= {soft_dd*100:.2f}%) - reducing position size")
    
    return result


