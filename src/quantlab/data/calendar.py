"""NYSE trading calendar helpers."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_market_calendars as mcal

ET = ZoneInfo("America/New_York")


def nyse_sessions(start: str, end: str) -> pd.DatetimeIndex:
    cal = mcal.get_calendar("NYSE")
    sched = cal.schedule(start_date=start, end_date=end)
    return pd.DatetimeIndex(sched.index).tz_localize(None).normalize()


def is_trading_day(day: pd.Timestamp | None = None) -> bool:
    day = pd.Timestamp(day or datetime.now(ET).date())
    return len(nyse_sessions(day.strftime("%Y-%m-%d"), day.strftime("%Y-%m-%d"))) == 1


def last_completed_session(now: datetime | None = None) -> pd.Timestamp:
    """Most recent session whose close (plus 15 minutes for data to settle) has passed."""
    now = now or datetime.now(ET)
    today = pd.Timestamp(now.date())
    sessions = nyse_sessions((today - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))
    closed = now.hour > 16 or (now.hour == 16 and now.minute >= 15)
    if len(sessions) and sessions[-1] == today and not closed:
        sessions = sessions[:-1]
    return sessions[-1]
