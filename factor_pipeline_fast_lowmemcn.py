# -*- coding: utf-8 -*-
"""
Fast & Low-Memory Factor Pipeline (US & CN) — Arrow/Feather optional
- 24 price/volume + 8 fundamental factors
- Fundamentals mapped to daily by (announce_date + lag) with ffill
- Labels: next-day forward returns (no look-ahead)
- Standardization: time z-score -> CS MAD winsorize -> CS z-score
- Evaluation: IC / RankIC / ICIR / Quintile returns
- Memory control: stream one factor at a time; optionally write each factor to Arrow Feather (.feather) with zstd

Usage:
    python factor_pipeline_fast_lowmem.py

Config (see GLOBAL CONFIG below):
    STORE_MODE: 'none' | 'feather'           # 'none' keeps nothing, 'feather' writes each factor column to disk
    OUT_DIR:    path to store feather files   # used when STORE_MODE == 'feather'
    FACTOR_FLOAT: 'float32' to reduce memory
    RUN_PRICE, RUN_FUND: choose subsets
    SELECTED_FACTORS: run subset by names (None = run all)
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd

# Try to import pyarrow for compact storage
try:
    import pyarrow  # noqa: F401
    FEATHER_AVAILABLE = True
except Exception:
    FEATHER_AVAILABLE = False

# =========================
# GLOBAL CONFIG
# =========================
LAG_FUND_ANNOUNCE_DAYS = 2
TRADING_DAYS_PER_YEAR  = 252

STORE_MODE      = 'feather'   # 'none' or 'feather'
OUT_DIR         = './factors_arrow'  # directory to store .feather columns
FACTOR_FLOAT    = 'float32'   # 'float32' saves RAM; change to 'float64' if needed
RUN_PRICE       = True
RUN_FUND        = True
SELECTED_FACTORS = None       # e.g., {'mom_6m','vol_20','roe'}; None -> all

# =========================
# Helpers
# =========================
def ensure_multiindex(df: pd.DataFrame, date_col='date', ticker_col='ticker') -> pd.DataFrame:
    df = df.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index([date_col, ticker_col]).sort_index()
    # reduce index memory
    if isinstance(df.index, pd.MultiIndex):
        lev1 = df.index.get_level_values(1)
        if lev1.dtype == object:
            df.index = df.index.set_levels([
                df.index.levels[0],
                pd.Index(lev1.astype('category').categories, name='ticker')
            ])
    return df

def to_date_ticker_index(s):
    """
    将任何 Series/DataFrame 索引强制规整为 ('date','ticker')。
    - 兼容 1 层 / 2 层 / 3+ 层（如 groupby.apply 嵌套）；
    - 优先选“日期型”作为 date，另选一个非日期层作为 ticker；
    - 最后排序，消灭对齐时的层级/命名冲突。
    """
    if not isinstance(s, (pd.Series, pd.DataFrame)):
        return s
    idx = s.index
    if not isinstance(idx, pd.MultiIndex):
        # 单层索引就不动了（一般已是按 date,ticker 对齐后的切片）
        return s

    nlev = idx.nlevels
    # 如果恰好两层，尝试识别谁是日期
    if nlev == 2:
        lvl0 = idx.get_level_values(0)
        lvl1 = idx.get_level_values(1)
        is_dt0 = np.issubdtype(lvl0.dtype, np.datetime64)
        is_dt1 = np.issubdtype(lvl1.dtype, np.datetime64)
        if is_dt0 and not is_dt1:
            s.index = idx.set_names(['date','ticker'])
            return s
        if is_dt1 and not is_dt0:
            s = s.swaplevel(0, 1).sort_index()
            s.index = s.index.set_names(['date','ticker'])
            return s
        # 不明显，就当作 (date,ticker) 命名
        s.index = idx.set_names(['date','ticker'])
        return s

    # 3 层及以上：选一个 datetime 层作 date，再选一个非 datetime 层作 ticker
    dt_pos = [i for i in range(nlev) if np.issubdtype(idx.get_level_values(i).dtype, np.datetime64)]
    non_dt_pos = [i for i in range(nlev) if i not in dt_pos]

    if dt_pos and non_dt_pos:
        i_date = dt_pos[0]
        i_tic  = non_dt_pos[-1]  # 取最后一个非日期层，通常是 ticker
        new_mid = pd.MultiIndex.from_arrays(
            [idx.get_level_values(i_date), idx.get_level_values(i_tic)],
            names=['date','ticker']
        )
        s.index = new_mid
        return s.sort_index()
    else:
        # 兜底：取最后两层
        new_mid = pd.MultiIndex.from_arrays(
            [idx.get_level_values(-2), idx.get_level_values(-1)],
            names=['date','ticker']
        )
        s.index = new_mid
        return s.sort_index()


def safe_align(a: pd.Series, b: pd.Series):
    a2, b2 = a.align(b, join="inner")
    return a2, b2

# =========================
# Standardization
# =========================
def time_zscore(s: pd.Series, win=252, minp=60):
    g = s.groupby(level=1, group_keys=False)
    mean = g.apply(lambda x: x.rolling(win, min_periods=minp).mean())
    std  = g.apply(lambda x: x.rolling(win, min_periods=minp).std())
    return (s - mean) / std

def cross_section_winsorize(s: pd.Series, c=5.0):
    def _wins(group):
        med = group.median()
        mad = (group - med).abs().median()
        if mad == 0 or np.isnan(mad):
            return group.clip(med - c, med + c)
        z = (group - med) / (1.4826 * mad)
        return group.where(z.between(-c, c), med + z.clip(-c, c) * 1.4826 * mad)
    return s.groupby(level=0, group_keys=False).apply(_wins)

def cross_section_zscore(s: pd.Series):
    def _csz(g):
        m = g.mean()
        sd = g.std(ddof=0)
        if sd == 0 or np.isnan(sd):
            return g * 0.0
        return (g - m) / sd
    return s.groupby(level=0, group_keys=False).apply(_csz)

def finalize_factor(s: pd.Series, do_time=True, dtype=FACTOR_FLOAT) -> pd.Series:
    if do_time:
        s = time_zscore(s)
    s = cross_section_winsorize(s)
    s = cross_section_zscore(s)
    if dtype:
        try:
            s = s.astype(dtype)
        except Exception:
            pass
    return s

# =========================
# Evaluation
# =========================
def calculate_ic(factor_data: pd.Series, forward_returns: pd.Series):
    factor_data, forward_returns = safe_align(factor_data, forward_returns)
    if factor_data.empty:
        return pd.Series(dtype=float)
    df = pd.DataFrame({'factor': factor_data, 'return': forward_returns})
    ic = df.groupby(level='date').apply(lambda x: x['factor'].corr(x['return'], method='pearson'))
    ic.name = 'IC'
    return ic

def calculate_rank_ic(factor_data: pd.Series, forward_returns: pd.Series):
    factor_data, forward_returns = safe_align(factor_data, forward_returns)
    if factor_data.empty:
        return pd.Series(dtype=float)
    df = pd.DataFrame({'factor': factor_data, 'return': forward_returns})
    ric = df.groupby(level='date').apply(lambda x: x['factor'].corr(x['return'], method='spearman'))
    ric.name = 'Rank_IC'
    return ric

def calculate_ic_ir(ic_series: pd.Series):
    s = ic_series.dropna()
    if s.empty or s.std() == 0:
        return np.nan
    return s.mean() / s.std()

def calculate_quintile_returns(factor_data: pd.Series, forward_returns: pd.Series, quintiles=5):
    # 对齐并清洗
    factor_data, forward_returns = factor_data.align(forward_returns, join="inner")
    df = pd.DataFrame({'factor': factor_data, 'return': forward_returns})
    df = df.dropna(subset=['factor', 'return'])
    if df.empty:
        return pd.DataFrame()

    # 每个交易日内做百分位排名（不依赖 qcut）
    # method='first' 避免大量并列时全堆在一个桶里
    pct = df['factor'].groupby(level='date').rank(pct=True, method='first')

    # 映射为 1..quintiles 的分位桶
    q = np.ceil(pct * quintiles).astype('Int64')   # 用可空整数，避免 NaN 报错
    q = q.clip(1, quintiles)

    # 计算每个日内各分位的平均收益
    df = df.copy()
    df['q'] = q
    # 用 index 的第0层就是 date；也可以显式写 df.index.get_level_values('date')
    qret = df.groupby([df.index.get_level_values(0), 'q'])['return'].mean().unstack()

    # 规范列名
    if qret is not None and not qret.empty:
        try:
            qret.columns = [f"Q{int(c)}" for c in qret.columns]
        except Exception:
            pass
    return qret


# =========================
# Factor Generator (Fast & Low-Mem)
# =========================
class FactorGenerator:
    def __init__(self, store_mode=STORE_MODE, out_dir=OUT_DIR):
        self.daily = None
        self.fundq = None
        self.data  = None
        self.forward_ret = None
        self.store_mode = store_mode
        self.out_dir = out_dir
        if self.store_mode == 'feather':
            if not FEATHER_AVAILABLE:
                raise ImportError("pyarrow is required for STORE_MODE='feather'")
            os.makedirs(self.out_dir, exist_ok=True)

    # ---------- Loading ----------
    def load_daily(self, path, date_col='date', ticker_col='ticker'):
        df = pd.read_csv(path)
        alias = {'Close':'close','close_price':'close','Volume':'volume','vol':'volume','ret':'ret','return':'ret'}
        for k,v in alias.items():
            if k in df.columns and v not in df.columns:
                df[v] = df[k]
        self.daily = ensure_multiindex(df, date_col=date_col, ticker_col=ticker_col)
        if 'ret' not in self.daily.columns:
            self.daily['ret'] = self.daily.groupby(level=1)['close'].pct_change()
        # label: next-day
        self.forward_ret = self.daily.groupby(level=1)['ret'].shift(-1)
        self.forward_ret.name = 'fwd_ret'

    def load_fundq(self, path, ticker_col='ticker'):
        fq = pd.read_csv(path)
        cand = [c for c in ['announce_date','filing_date','report_date','date'] if c in fq.columns]
        if not cand:
            raise ValueError("fundamental csv must have one of: announce_date/filing_date/report_date/date")
        fq['announce_date'] = pd.to_datetime(fq[cand[0]])
        fq = fq.sort_values([ticker_col, 'announce_date']).reset_index(drop=True)

        alias = {
            'total_assets':['total_assets','assets','TotalAssets'],
            'total_liab'  :['total_liabilities','liabilities','TotalLiab'],
            'equity'      :['shareholders_equity','book_equity','Equity'],
            'revenue'     :['revenue','sales','turnover'],
            'cogs'        :['cogs','cost_of_goods_sold'],
            'ocf'         :['operating_cf','cash_from_operations','ocf'],
            'rd'          :['research_dev','rnd','R&D','RD'],
            'net_income'  :['net_income','ni','profit'],
            'eps'         :['eps','EPS'],
        }
        for std, al in alias.items():
            if std not in fq.columns:
                for a in al:
                    if a in fq.columns:
                        fq[std] = fq[a]; break

        fq = fq.sort_values([ticker_col, 'announce_date'])
        fq['eps_yoy_quarterly'] = fq.groupby(ticker_col)['eps'].pct_change(4)

        self.fundq = fq.set_index([ticker_col, 'announce_date']).sort_index()

    # ---------- Map fundamentals ----------
    def _map_fundamentals_daily(self):
        if self.daily is None or self.fundq is None:
            raise RuntimeError("Call load_daily & load_fundq first")

        daily_dates = self.daily.index.get_level_values(0).unique().sort_values()
        pieces = []
        for tk, gq in self.fundq.groupby(level=0):
            gq = gq.reset_index()
            gq['effective_date'] = pd.to_datetime(gq['announce_date']) + pd.Timedelta(days=LAG_FUND_ANNOUNCE_DAYS)
            keep_cols = ['total_assets','total_liab','equity','revenue','cogs','ocf','rd','net_income','eps','eps_yoy_quarterly']
            for col in keep_cols:
                if col not in gq.columns:
                    gq[col] = np.nan
            gq = gq.set_index('effective_date').sort_index()
            gq_daily = gq.reindex(daily_dates).ffill()
            gq_daily['ticker'] = tk
            pieces.append(gq_daily.set_index('ticker', append=True).swaplevel(0,1))
        fund_daily = pd.concat(pieces, axis=0).sort_index() if pieces else None
        self.data = self.daily.join(fund_daily, how='left') if fund_daily is not None else self.daily.copy()

        # convenience cols
        self.data['dollar_vol'] = self.data['close'] * self.data['volume']
        self.data['log_price']  = np.log(self.data['close'].replace({0:np.nan}))

    # ---------- Rolling helpers ----------
    @staticmethod
    def _fix_minp(win, minp):
        if minp is None:
            minp = int(round(win * 0.6))
        return max(1, min(minp, win))

    @staticmethod
    def _rolling_stat(s: pd.Series, win: int, stat: str, minp: int | None = None):
        minp = FactorGenerator._fix_minp(win, minp)
        return s.groupby(level=1, group_keys=False).apply(
            lambda x: getattr(x.rolling(win, min_periods=minp), stat)()
        )

    @staticmethod
    def _rolling_apply(s: pd.Series, win: int, func, minp: int | None = None, raw: bool = False):
        minp = FactorGenerator._fix_minp(win, minp)
        return s.groupby(level=1, group_keys=False).apply(
            lambda x: x.rolling(win, min_periods=minp).apply(func, raw=raw)
        )

    # ---------- Emit factors one by one (generator) ----------
    def iter_price_factors(self):
        px = self.data
        # Momentum
        def mom_n(n): return px['close'] / px['close'].groupby(level=1).shift(n) - 1
        yield 'mom_12_1', (mom_n(252) - mom_n(21))
        yield 'mom_6m',   mom_n(126)
        yield 'mom_3m',   mom_n(63)
        yield 'mom_1m',   mom_n(21)

        vol_20 = self._rolling_stat(px['ret'], 20, 'std')
        yield 'vol_20', vol_20
        yield 'mom_vol_adj', (mom_n(126) / (vol_20 + 1e-8))

        # Reversal & autocorr
        yield 'rev_5d', -self._rolling_stat(px['ret'], 5, 'sum', minp=5)
        yield 'rev_3d', -self._rolling_stat(px['ret'], 3, 'sum', minp=3)
        ac1 = self._rolling_apply(px['ret'], 20, lambda a: pd.Series(a).autocorr(lag=1), minp=15, raw=True)
        yield 'autocorr_1', to_date_ticker_index(ac1)

        # MACD (EWM)
        ema12 = px.groupby(level=1, group_keys=False)['close'].apply(lambda s: s.ewm(span=12, min_periods=10).mean())
        ema26 = px.groupby(level=1, group_keys=False)['close'].apply(lambda s: s.ewm(span=26, min_periods=10).mean())
        ema12 = to_date_ticker_index(ema12)
        ema26 = to_date_ticker_index(ema26)
        macd = ema12 - ema26
        macd_signal = macd.groupby(level=1, group_keys=False).apply(lambda s: s.ewm(span=9, min_periods=6).mean())
        macd_signal = to_date_ticker_index(macd_signal)
        yield 'macd', macd
        yield 'macd_hist', macd - macd_signal

        # RSI
        def _rsi(arr):
            if len(arr) < 2: return np.nan
            diff = np.diff(arr)
            if diff.size == 0: return np.nan
            up = np.where(diff > 0, diff, 0).mean()
            dn = np.where(diff < 0, -diff, 0).mean()
            if dn == 0 or np.isnan(dn): return np.nan
            rs = up / max(dn, 1e-12)
            return 100 - 100/(1+rs)
        rsi = self._rolling_apply(px['close'], 14, _rsi, minp=10, raw=True)
        yield 'rsi_14', to_date_ticker_index(rsi)

        # Donchian / ATR / Keltner
        high = px['high'] if 'high' in px.columns else px['close']
        low  = px['low']  if 'low'  in px.columns else px['close']
        high20 = self._rolling_stat(high, 20, 'max')
        low20  = self._rolling_stat(low, 20, 'min')
        yield 'donchian20_pos', (px['close'] - low20) / (high20 - low20 + 1e-12)

        tr1 = (high - low).abs()
        tr2 = (high - px['close'].groupby(level=1).shift(1)).abs()
        tr3 = (low  - px['close'].groupby(level=1).shift(1)).abs()
        tr  = pd.concat([tr1,tr2,tr3], axis=1).max(axis=1)
        atr14 = self._rolling_stat(tr, 14, 'mean')
        ema20 = self._rolling_stat(px['close'], 20, 'mean')
        yield 'atr_14', atr14
        yield 'keltner_pos', (px['close'] - ema20) / (atr14 + 1e-12)

        # Vol/risk
        vol_60 = self._rolling_stat(px['ret'], 60, 'std')
        yield 'vol_60', vol_60

        # Beta & idio vol
        mkt = px['ret'].groupby(level=0).mean()
        px['mkt_ret'] = px.index.get_level_values(0).map(mkt)
        beta_list, idio_list = [], []
        for tk, g in px[['ret','mkt_ret']].groupby(level=1):
            gd = g.droplevel(1).copy()
            win, minp = 60, 40
            beta = gd['ret'].rolling(win, min_periods=minp).cov(gd['mkt_ret']) / \
                   gd['mkt_ret'].rolling(win, min_periods=minp).var()
            alpha = gd['ret'].rolling(win, min_periods=minp).mean() - \
                    beta * gd['mkt_ret'].rolling(win, min_periods=minp).mean()
            resid = gd['ret'] - (alpha + beta * gd['mkt_ret'])
            idio  = resid.rolling(win, min_periods=minp).std()

            beta.index = pd.MultiIndex.from_product([beta.index, [tk]], names=['date','ticker'])
            idio.index = pd.MultiIndex.from_product([idio.index, [tk]], names=['date','ticker'])
            beta_list.append(beta); idio_list.append(idio)
        yield 'beta_60', pd.concat(beta_list).sort_index()
        yield 'idio_vol_60', pd.concat(idio_list).sort_index()

        # Liquidity
        dvol = px['dollar_vol']
        yield 'amihud_20', self._rolling_stat((px['ret'].abs() / dvol.replace(0,np.nan)), 20, 'mean')
        yield 'turnover_60', px['volume'] / (self._rolling_stat(px['volume'],60,'mean') + 1e-12)
        yield 'dollar_vol_log', np.log(dvol.replace(0,np.nan))
        yield 'spread_proxy', (high - low).abs() / (px['close'].replace(0,np.nan))

        # Shape / size / price
        yield 'skew_60',  to_date_ticker_index(self._rolling_apply(px['ret'],60, lambda a: pd.Series(a).skew(),  minp=40, raw=True))
        yield 'kurt_60',  to_date_ticker_index(self._rolling_apply(px['ret'],60, lambda a: pd.Series(a).kurt(),  minp=40, raw=True))
        yield 'size_proxy', np.log(self._rolling_stat(dvol,20,'mean').replace(0,np.nan))
        yield 'price_level', px['log_price']

        # OBV
        sign_ret = np.sign(px['ret'].fillna(0))
        obv = self._rolling_stat(sign_ret * px['volume'].fillna(0), 14, 'sum')
        yield 'obv_norm_14', obv / (self._rolling_stat(px['volume'].fillna(0),60,'sum') + 1e-12)

    def iter_fund_factors(self):
        px = self.data
        def get(col): return px[col] if col in px.columns else pd.Series(np.nan, index=px.index)

        ta = get('total_assets'); tl = get('total_liab'); eq = get('equity')
        rev = get('revenue'); cogs = get('cogs'); ocf = get('ocf')
        rd = get('rd'); ni = get('net_income'); eps_yoy_q = get('eps_yoy_quarterly')

        yield 'roe', ni / eq.replace(0,np.nan)
        yield 'gross_margin', (rev - cogs) / rev.replace(0,np.nan)
        yield 'asset_turnover', rev / ta.replace(0,np.nan)
        yield 'debt_to_asset', tl / ta.replace(0,np.nan)
        yield 'ocf_to_assets', ocf / ta.replace(0,np.nan)
        yield 'rd_intensity', rd / rev.replace(0,np.nan)
        yield 'accruals', (ni - ocf) / ta.replace(0,np.nan)
        yield 'eps_yoy', eps_yoy_q

    # ---------- main run (stream one factor) ----------
    def run(self, selected: set | None = SELECTED_FACTORS, return_merged: bool = False):
        if self.data is None:
            self._map_fundamentals_daily()

        results_rows = []
        merged = [] if return_merged else None

        def handle_factor(name, series):
            if (selected is not None) and (name not in selected):
                return
            s = to_date_ticker_index(series)
            s = finalize_factor(s)
            # evaluate immediately
            ic  = calculate_ic(s, self.forward_ret)
            ric = calculate_rank_ic(s, self.forward_ret)
            icir = calculate_ic_ir(ic)
            qret = calculate_quintile_returns(s, self.forward_ret)
            ls_cagr = np.nan
            if qret is not None and not qret.empty:
                try:
                    ls_cagr = float((qret['Q5'] - qret['Q1']).mean() * TRADING_DAYS_PER_YEAR)
                except Exception:
                    try:
                        ls_cagr = float((qret[5] - qret[1]).mean() * TRADING_DAYS_PER_YEAR)
                    except Exception:
                        ls_cagr = np.nan
            results_rows.append({
                'factor': name,
                'IC_mean': float(ic.mean()) if not ic.empty else np.nan,
                'ICIR': float(icir) if not pd.isna(icir) else np.nan,
                'RankIC_mean': float(ric.mean()) if not ric.empty else np.nan,
                'LS_CAGR_px': ls_cagr,
            })

            # store or merge
            if self.store_mode == 'feather':
                # write one column feather (zstd compressed)
                df = pd.DataFrame({name: s.astype(FACTOR_FLOAT)})
                df.reset_index().to_feather(os.path.join(self.out_dir, f"{name}.feather"), compression='zstd')
                del df
            elif return_merged:
                merged.append(s.rename(name))

            # free memory
            del s

        if RUN_PRICE:
            for name, series in self.iter_price_factors():
                handle_factor(name, series)

        if RUN_FUND:
            for name, series in self.iter_fund_factors():
                handle_factor(name, series)

        eva = pd.DataFrame(results_rows).set_index('factor').sort_values('RankIC_mean', ascending=False)

        if return_merged:
            fac_df = pd.concat(merged, axis=1).sort_index()
            return fac_df, eva
        else:
            return None, eva

# =========================
# Main
# =========================
if __name__ == "__main__":
    # Replace these with your actual paths
    DAILY_CSV = "daily_panel_cn_filtered_2015_2024.csv"
    FUNDQ_CSV = "fundamental_panel_quarterly_clean_cn.csv"

    fg = FactorGenerator(store_mode=STORE_MODE, out_dir=OUT_DIR)
    fg.load_daily(DAILY_CSV, date_col="date", ticker_col="ticker")
    fg.load_fundq(FUNDQ_CSV,  ticker_col="ticker")

    # Build (stream) & evaluate. Set return_merged=False to keep RAM low.
    _, eva = fg.run(selected=SELECTED_FACTORS, return_merged=False)

    print("Done. Evaluation (top 12):")
    print(eva.head(12))
    if STORE_MODE == 'feather':
        print(f"\nPer-factor Feather files saved to: {OUT_DIR}")
