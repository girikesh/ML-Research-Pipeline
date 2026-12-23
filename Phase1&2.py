import os
import glob
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from datetime import datetime, time, timedelta
import logging

# ============================================================================
# LOGGING SETUP
# ============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("Institutional_180_Engine")

# ============================================================================
# CONFIGURATION ENVIRONMENT PATHS
# ============================================================================
EXCEL_FILE_PATH = r"D:\Backtest\ML\Ideal_Trades.xlsx"
HISTORICAL_DATA_DIR = r"D:\Historical Data"
OUTPUT_FEATURE_MATRIX_PATH = r"D:\Backtest\ML\Engine_Feature_Matrix.csv"

# ============================================================================
# NATIVE EXCEL TO PANDAS PARSER
# ============================================================================
def load_excel_natively(file_path: str) -> pd.DataFrame:
    """Unpacks standard .xlsx container fields cleanly via zip/xml parse engine."""
    try:
        with zipfile.ZipFile(file_path) as z:
            strings = []
            if "xl/sharedStrings.xml" in z.namelist():
                root = ET.fromstring(z.read("xl/sharedStrings.xml"))
                for t in root.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"):
                    strings.append(t.text)
            
            sheet_xml = z.read("xl/worksheets/sheet1.xml")
            root = ET.fromstring(sheet_xml)
            
            rows = []
            for r in root.findall(".//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row"):
                row_data = {}
                for c in r.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                    cell_ref = c.get('r')
                    col_str = ''.join([i for i in cell_ref if i.isalpha()])
                    val_node = c.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                    
                    if val_node is not None:
                        val = val_node.text
                        cell_type = c.get('t')
                        if cell_type == 's':
                            val = strings[int(val)]
                        row_data[col_str] = val
                if row_data:
                    rows.append(row_data)
            
            df = pd.DataFrame(rows)
            header_row = df.iloc[0]
            df = df[1:].copy()
            df.columns = header_row.values
            df.columns = [str(c).strip().lower() for c in df.columns]
            return df
    except Exception as e:
        log.error(f"Native XML Excel extraction failed: {e}")
        return None

def parse_excel_date(date_val) -> datetime.date:
    val_str = str(date_val).strip()
    if val_str.replace('.', '', 1).isdigit():
        try:
            serial_days = int(float(val_str))
            baseline = datetime(1899, 12, 30)
            return (baseline + timedelta(days=serial_days)).date()
        except:
            pass
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(val_str.split(" ")[0], fmt).date()
        except:
            continue
    return None

# ============================================================================
# PHASE 2: ADVANCED TRANSFORMS ENGINE (180 TOTAL FEATURES)
# ============================================================================

def calculate_linear_profile(series: np.ndarray) -> tuple:
    if len(series) < 3:
        return 0.0, 0.0
    x = np.arange(len(series))
    slope, intercept = np.polyfit(x, series, 1)
    preds = slope * x + intercept
    ss_res = np.sum((series - preds) ** 2)
    ss_tot = np.sum((series - np.mean(series)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return slope, r_squared

def extract_combined_180_features(df_morning: pd.DataFrame) -> dict:
    features = {}
    
    opens = df_morning['open'].values
    highs = df_morning['high'].values
    lows = df_morning['low'].values
    closes = df_morning['close'].values
    vols = df_morning['volume'].values
    
    total_bars = len(closes)
    if total_bars < 45:  # Require complete morning session tracking
        return None
        
    day_open = opens[0]
    curr_1015_close = closes[-1]
    
    bodies = np.abs(closes - opens)
    ranges = np.maximum(highs - lows, 0.01)
    
    # ------------------------------------------------------------------------
    # SECTION 1: ORIGINAL BASE DIMENSIONS (137 Features Matrix)
    # ------------------------------------------------------------------------
    body_pct_arr = bodies / ranges
    upper_wick_pct_arr = (highs - np.maximum(opens, closes)) / ranges
    lower_wick_pct_arr = (np.minimum(opens, closes) - lows) / ranges
    
    features['candle_body_pct_avg'] = np.mean(body_pct_arr)
    features['candle_body_pct_std'] = np.std(body_pct_arr)
    features['upper_wick_pct_avg'] = np.mean(upper_wick_pct_arr)
    features['lower_wick_pct_avg'] = np.mean(lower_wick_pct_arr)
    
    is_bullish = closes >= opens
    features['bullish_candles_ratio'] = np.sum(is_bullish) / total_bars
    
    bull_streaks = "".join(['1' if x else '0' for x in is_bullish]).split('0')
    features['max_consecutive_bull_candles'] = max([len(s) for s in bull_streaks]) if bull_streaks else 0
    
    deltas = np.where(closes >= opens, vols * 0.52, -vols * 0.48)
    cvd = np.cumsum(deltas)
    
    features['total_volume_accumulated'] = float(np.sum(vols))
    features['cvd_final_value'] = float(cvd[-1])
    features['cvd_max_value'] = float(np.max(cvd))
    features['cvd_min_value'] = float(np.min(cvd))
    
    cvd_slope, cvd_r2 = calculate_linear_profile(cvd)
    features['cvd_trend_slope'] = cvd_slope
    features['cvd_trend_r2'] = cvd_r2
    
    price_slope_60m, price_r2_60m = calculate_linear_profile(closes)
    features['price_slope_total_60m'] = (price_slope_60m / day_open) * 10000.0
    features['price_r2_total_60m'] = price_r2_60m
    
    price_slope_last15, _ = calculate_linear_profile(closes[-15:])
    features['price_slope_last15m'] = (price_slope_last15 / day_open) * 10000.0
    
    cum_pv = np.cumsum(closes * vols)
    cum_v = np.cumsum(vols)
    vwap = cum_pv / np.where(cum_v == 0, 1, cum_v)
    
    features['final_distance_from_vwap_pct'] = ((curr_1015_close - vwap[-1]) / vwap[-1]) * 100.0
    features['max_distance_above_vwap_pct'] = np.max(((closes - vwap) / vwap) * 100.0)
    
    morning_high = np.max(highs)
    morning_low = np.min(lows)
    morning_range_pct = ((morning_high - morning_low) / day_open) * 100.0
    features['morning_total_range_pct'] = morning_range_pct
    
    features['close_position_in_morning_range'] = ((curr_1015_close - morning_low) / (morning_high - morning_low)) * 100.0 if morning_high != morning_low else 50.0
    features['open_distance_from_morning_low_pct'] = ((day_open - morning_low) / day_open) * 100.0
    
    for chunk_idx, window_size in enumerate([5, 15, 30]):
        for step in range(0, total_bars - window_size + 1, max(1, window_size // 2)):
            slice_closes = closes[step:step + window_size]
            slice_vols = vols[step:step + window_size]
            s_slope, s_r2 = calculate_linear_profile(slice_closes)
            features[f'sub_seq_w{window_size}_s{step}_slope'] = float(s_slope)
            features[f'sub_seq_w{window_size}_s{step}_r2'] = float(s_r2)
            features[f'sub_seq_w{window_size}_s{step}_vol_mean'] = float(np.mean(slice_vols))

    # ------------------------------------------------------------------------
    # SECTION 2: INSTITUTIONAL FEATURES (35 Features Matrix)
    # ------------------------------------------------------------------------
    dojis, hammers, stars, marubozus, engulfings, inside_bars, outside_bars = 0, 0, 0, 0, 0, 0, 0
    for i in range(total_bars):
        b, r = bodies[i], ranges[i]
        op, hi, lo, cl = opens[i], highs[i], lows[i], closes[i]
        
        if b <= r * 0.1: dojis += 1
        if (min(op, cl) - lo) >= b * 2 and (hi - max(op, cl)) <= r * 0.1: hammers += 1
        if (hi - max(op, cl)) >= b * 2 and (min(op, cl) - lo) <= r * 0.1: stars += 1
        if b >= r * 0.85: marubozus += 1
        if i > 0:
            if b > bodies[i-1] and cl > op and closes[i-1] < opens[i-1] and op <= closes[i-1] and cl >= opens[i-1]: engulfings += 1
            elif b > bodies[i-1] and cl < op and closes[i-1] > opens[i-1] and op >= closes[i-1] and cl <= opens[i-1]: engulfings += 1
            if hi < highs[i-1] and lo > lows[i-1]: inside_bars += 1
            if hi > highs[i-1] and lo < lows[i-1]: outside_bars += 1
            
    features['count_doji'] = dojis
    features['count_hammer'] = hammers
    features['count_shooting_star'] = stars
    features['count_marubozu'] = marubozus
    features['count_engulfing'] = engulfings
    features['count_inside_bars'] = inside_bars
    features['count_outside_bars'] = outside_bars

    hh, hl, lh, ll, swings = 0, 0, 0, 0, 0
    last_swing_val, last_type = closes[0], None
    pullbacks = []
    breakouts = 0
    running_high = highs[0]
    
    for i in range(1, total_bars - 1):
        if highs[i] > running_high:
            breakouts += 1
            running_high = highs[i]
        if closes[i] > closes[i-1] and closes[i] > closes[i+1]:
            swings += 1
            if closes[i] > last_swing_val: hh += 1
            else: lh += 1
            if last_type == 'trough': pullbacks.append(((last_swing_val - closes[i]) / last_swing_val) * 100.0)
            last_swing_val, last_type = closes[i], 'peak'
        elif closes[i] < closes[i-1] and closes[i] < closes[i+1]:
            swings += 1
            if closes[i] > last_swing_val: hl += 1
            else: ll += 1
            last_swing_val, last_type = closes[i], 'trough'
            
    features['structure_hh'] = hh
    features['structure_hl'] = hl
    features['structure_lh'] = lh
    features['structure_ll'] = ll
    features['structure_swing_count'] = swings
    features['structure_breakout_count'] = breakouts
    features['avg_pullback_depth_pct'] = float(np.mean(pullbacks)) if pullbacks else 0.0

    tr = np.zeros(total_bars)
    tr[0] = ranges[0]
    for i in range(1, total_bars):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    atr_series = pd.Series(tr).rolling(window=min(14, total_bars), min_periods=1).mean().values
    atr_slope, _ = calculate_linear_profile(atr_series)
    
    features['volatility_atr_final'] = float(atr_series[-1])
    features['volatility_atr_slope'] = float(atr_slope)
    features['volatility_largest_candle'] = float(np.max(ranges))
    features['volatility_smallest_candle'] = float(np.min(ranges))
    features['range_compression_ratio'] = float(np.min(ranges) / np.max(ranges)) if np.max(ranges) > 0 else 1.0

    features['min_idx_highest_volume'] = int(np.argmax(vols))
    features['min_idx_highest_momentum'] = int(np.argmax(bodies))
    features['bars_spent_above_vwap'] = int(np.sum(closes > vwap))
    features['bars_spent_below_vwap'] = int(np.sum(closes < vwap))

    price_min, price_max = np.min(lows), np.max(highs)
    bins = np.linspace(price_min, price_max, 20)
    bin_vols = np.zeros(len(bins)-1)
    first_half_vols = np.zeros(len(bins)-1)
    
    for i in range(total_bars):
        mid = (highs[i] + lows[i]) / 2.0
        b_idx = np.searchsorted(bins, mid) - 1
        b_idx = max(0, min(b_idx, len(bin_vols)-1))
        bin_vols[b_idx] += vols[i]
        if i <= 30: first_half_vols[b_idx] += vols[i]
            
    poc_idx = np.argmax(bin_vols)
    features['volume_profile_poc'] = float((bins[poc_idx] + bins[poc_idx+1]) / 2.0)
    
    total_v = np.sum(bin_vols)
    target_va = total_v * 0.70
    current_va_vol = bin_vols[poc_idx]
    l_idx, r_idx = poc_idx, poc_idx
    
    while current_va_vol < target_va and (l_idx > 0 or r_idx < len(bin_vols)-1):
        l_vol = bin_vols[l_idx-1] if l_idx > 0 else 0
        r_vol = bin_vols[r_idx+1] if r_idx < len(bin_vols)-1 else 0
        if l_vol >= r_vol and l_idx > 0:
            l_idx -= 1
            current_va_vol += l_vol
        elif r_idx < len(bin_vols)-1:
            r_idx += 1
            current_va_vol += r_vol
        else:
            break
            
    features['volume_profile_vah'] = float(bins[r_idx+1])
    features['volume_profile_val'] = float(bins[l_idx])
    features['volume_concentration_pct'] = float((current_va_vol / total_v) * 100.0) if total_v > 0 else 0.0
    
    poc_first_half = float((bins[np.argmax(first_half_vols)] + bins[np.argmax(first_half_vols)+1]) / 2.0)
    features['volume_profile_poc_shifted_upward'] = 1 if features['volume_profile_poc'] > poc_first_half else 0

    rolling_closes = pd.Series(closes)
    bb_std = rolling_closes.rolling(window=min(20, total_bars), min_periods=1).std().values[-1]
    features['compression_bb_width'] = float((bb_std * 4.0) / vwap[-1]) if vwap[-1] > 0 else 0.0
    features['compression_nr4'] = 1 if (total_bars >= 4 and ranges[-1] == min(ranges[-4:])) else 0
    features['compression_nr7'] = 1 if (total_bars >= 7 and ranges[-1] == min(ranges[-7:])) else 0

    vwap_crossings, vwap_rejections = 0, 0
    for i in range(1, total_bars):
        if (closes[i-1] < vwap[i-1] and closes[i] > vwap[i]) or (closes[i-1] > vwap[i-1] and closes[i] < vwap[i]): vwap_crossings += 1
        if (highs[i] >= vwap[i] >= closes[i] and closes[i] <= opens[i]) or (lows[i] <= vwap[i] <= closes[i] and closes[i] >= opens[i]): vwap_rejections += 1
            
    features['micro_vwap_crossings'] = vwap_crossings
    features['micro_vwap_rejections'] = vwap_rejections
    
    ema_9 = rolling_closes.ewm(span=min(9, total_bars), adjust=False).mean().values
    features['bars_spent_above_ema'] = int(np.sum(closes > ema_9))
    features['bars_spent_below_ema'] = int(np.sum(closes < ema_9))

    # ------------------------------------------------------------------------
    # SECTION 3: STRATEGIC ANCHOR & TIME RELATION FEATURES (8 Features Matrix)
    # ------------------------------------------------------------------------
    # First 3-minute candle tracking (Indices 0, 1, 2)
    m3_high = np.max(highs[0:3])
    m3_low = np.min(lows[0:3])
    m3_close = closes[2]
    
    features['dist_from_first_3m_high_pct'] = ((curr_1015_close - m3_high) / m3_high) * 100.0
    features['dist_from_first_3m_low_pct'] = ((curr_1015_close - m3_low) / m3_low) * 100.0
    features['dist_from_first_3m_close_pct'] = ((curr_1015_close - m3_close) / m3_close) * 100.0
    
    # First 15-minute range vs Morning 60-minute session total range
    m15_high, m15_low = np.max(highs[0:15]), np.min(lows[0:15])
    m15_range = m15_high - m15_low
    total_m60_range = morning_high - morning_low
    features['pct_morning_range_formed_in_first_15m'] = (m15_range / total_m60_range * 100.0) if total_m60_range > 0 else 100.0
    
    # First 15-minute transaction volume as % of total session volume
    m15_volume = np.sum(vols[0:15])
    features['first_15m_vol_pct_of_hour_vol'] = (m15_volume / features['total_volume_accumulated']) * 100.0 if features['total_volume_accumulated'] > 0 else 0.0
    
    # Structural Time Series Velocity measurements
    features['time_idx_highest_high'] = int(np.argmax(highs))
    features['time_idx_lowest_low'] = int(np.argmin(lows))
    
    time_to_pullback = 0
    for i in range(1, total_bars):
        if closes[i] < closes[i-1]:
            time_to_pullback = i
            break
    features['time_idx_to_first_pullback'] = time_to_pullback

    return features

# ============================================================================
# PIPELINE EXECUTION HARNESS
# ============================================================================

def run_pipeline():
    log.info("Starting Upgraded Phase 1 & 2 Execution Engine [180 Features Active]...")
    
    if not os.path.exists(EXCEL_FILE_PATH):
        log.error(f"File missing at path: {EXCEL_FILE_PATH}")
        return
        
    df_ideal = load_excel_natively(EXCEL_FILE_PATH)
    if df_ideal is None or df_ideal.empty:
        log.error("Unable to extract tables from Excel container.")
        return
        
    log.info(f"Successfully unpacked Excel sheet. Processing rows for {len(df_ideal)} records...")
    processed_records = []
    
    symbol_col = 'symbol' if 'symbol' in df_ideal.columns else df_ideal.columns[0]
    date_col = 'date' if 'date' in df_ideal.columns else df_ideal.columns[1]
    score_col = 'score' if 'score' in df_ideal.columns else None
    
    for symbol_raw, group in df_ideal.groupby(symbol_col):
        symbol_lookup = str(symbol_raw).strip().upper()
        parquet_file = os.path.join(HISTORICAL_DATA_DIR, f"{symbol_lookup}.parquet")
        
        if not os.path.exists(parquet_file):
            continue
                
        try:
            df_parquet = pd.read_parquet(parquet_file)
            df_parquet['timestamp'] = pd.to_datetime(df_parquet['timestamp'])
            df_parquet['clean_date'] = df_parquet['timestamp'].dt.date
        except Exception as e:
            continue
            
        for _, row in group.iterrows():
            target_date = parse_excel_date(row[date_col])
            if target_date is None:
                continue
                
            target_score = float(row[score_col]) if score_col and row[score_col] is not None else 100.0
            
            df_day = df_parquet[df_parquet['clean_date'] == target_date].copy()
            if df_day.empty:
                continue
                
            df_day = df_day.sort_values('timestamp').reset_index(drop=True)
            df_morning = df_day[(df_day['timestamp'].dt.time >= time(9, 15)) & 
                                (df_day['timestamp'].dt.time <= time(10, 15))].copy()
            
            feature_vector = extract_combined_180_features(df_morning)
            if feature_vector:
                feature_vector['symbol'] = symbol_lookup
                feature_vector['date'] = str(target_date)
                feature_vector['target_eod_score'] = target_score
                processed_records.append(feature_vector)
                log.info(f" -> Synchronized & Calculated 180 Features for: {symbol_lookup} on {target_date}")
                
    if not processed_records:
        log.error("Pipeline finished: Found 0 matching datasets inside historical folders.")
        return
        
    df_matrix = pd.DataFrame(processed_records)
    meta_cols = ['symbol', 'date', 'target_eod_score']
    feature_cols = [c for c in df_matrix.columns if c not in meta_cols]
    df_matrix = df_matrix[meta_cols + feature_cols]
    
    os.makedirs(os.path.dirname(OUTPUT_FEATURE_MATRIX_PATH), exist_ok=True)
    
    try:
        df_matrix.to_csv(OUTPUT_FEATURE_MATRIX_PATH, index=False)
        save_path = OUTPUT_FEATURE_MATRIX_PATH
    except PermissionError:
        timestamp_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback_path = OUTPUT_FEATURE_MATRIX_PATH.replace(".csv", f"_{timestamp_suffix}.csv")
        log.warning(f"File locked by Excel! Redirecting output stream safely to fallback path.")
        df_matrix.to_csv(fallback_path, index=False)
        save_path = fallback_path
    
    log.info("=" * 95)
    log.info(f"SUCCESS: Complete Feature Matrix generated at: {save_path}")
    log.info(f"Total Rows (Trade Days): {df_matrix.shape[0]} | Total Features Activated: {df_matrix.shape[1] - 3} / 180")
    log.info("=" * 95)

if __name__ == "__main__":
    run_pipeline()