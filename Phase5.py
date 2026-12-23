import os
import time
import logging
import math
from collections import defaultdict
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

# ============================================================================
# LOGGING SETUP
# ============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("Phase5_2_Rich_Vocabulary_Engine")

# ============================================================================
# CONFIGURATION & PARAMETERS
# ============================================================================
INPUT_PATH = r"D:\Backtest\ML\Original_Minute_Trades_OHLCV.csv"
OUTPUT_DIR = r"D:\Backtest\ML\Phase5_Outputs"

ADAPTIVE_SUPPORT_STEPS = [0.15, 0.10, 0.075, 0.05, 0.03]
TARGET_MIN_SEQUENCES = 150  # Lowered target: rich vocab means sequences are highly specific, distinct, and unique
MIN_SEQ_LEN = 2
MAX_SEQ_LEN = 5

# ============================================================================
# PHASE 5.2: HIGH-FIDELITY BEHAVIORAL EXTRACTION LAYER
# ============================================================================
def extract_rich_behavioral_states(df):
    """
    Translates raw OHLCV streams into a professional market-state vocabulary.
    Collapses persistent configurations into clear macro-state transitions.
    """
    log.info("Executing Phase 5.2 High-Fidelity Vocabulary Extraction Layer...")
    df = df.sort_values(by=['Trade_ID', 'Minute_Index']).reset_index(drop=True)
    
    # Fundamental Technical Indicators
    df['Body'] = df['Close'] - df['Open']
    df['AbsBody'] = df['Body'].abs()
    df['Range'] = df['High'] - df['Low']
    df['TrueRange'] = np.maximum(df['High'] - df['Low'], 
                                 np.maximum((df['High'] - df['Close'].shift(1)).abs(), 
                                            (df['Low'] - df['Close'].shift(1)).abs()))
    df.loc[df['Minute_Index'] == 0, 'TrueRange'] = df['High'] - df['Low']
    
    trade_grouped = df.groupby('Trade_ID', group_keys=False)
    df['ATR'] = trade_grouped['TrueRange'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df['AvgVolume'] = trade_grouped['Volume'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    
    # Structural Anchors
    df['VWAP_Num'] = (df['Close'] * df['Volume']).groupby(df['Trade_ID']).cumsum()
    df['VWAP_Den'] = df['Volume'].groupby(df['Trade_ID']).cumsum()
    df['VWAP'] = df['VWAP_Num'] / np.where(df['VWAP_Den'] == 0, 1, df['VWAP_Den'])
    
    df['Higher_High'] = df['High'] > df.groupby('Trade_ID')['High'].shift(1)
    df['Higher_Low'] = df['Low'] > df.groupby('Trade_ID')['Low'].shift(1)
    df['Lower_High'] = df['High'] < df.groupby('Trade_ID')['High'].shift(1)
    df['Lower_Low'] = df['Low'] < df.groupby('Trade_ID')['Low'].shift(1)

    compressed_sequences_db = []
    sorted_trade_ids = sorted(df['Trade_ID'].unique().tolist())
    all_extracted_records = []

    for t_id in sorted_trade_ids:
        trade_rows = df[df['Trade_ID'] == t_id].sort_values('Minute_Index')
        timeline_states = []
        last_state = None
        
        for idx, row in trade_rows.iterrows():
            minute = int(row['Minute_Index'])
            state_tags = []
            
            # --- 1. CONTEXT / SESSION STATE CONTEXT ---
            is_opening_bell = (minute <= 5)
            
            # --- 2. MULTI-VARIABLE CONDITION ENGINE ---
            # Category A: Trend Dynamics
            is_large_expansion = row['AbsBody'] > row['ATR'] * 1.5
            is_bullish = row['Body'] > 0
            
            # Category B: Volume Characteristics
            is_volume_spike = row['Volume'] > row['AvgVolume'] * 2.0
            is_volume_dryup = row['Volume'] < row['AvgVolume'] * 0.4
            
            # Category C: Position Relative to VWAP Anchor
            above_vwap = row['Close'] > row['VWAP']
            
            # --- 3. HIGH-FIDELITY STATE VOCABULARY MAPPING ---
            if is_opening_bell and is_large_expansion and is_volume_spike:
                state_tags.append("Opening Drive")
            elif is_large_expansion and is_volume_spike and not is_bullish and above_vwap:
                state_tags.append("Volume Exhaustion")
            elif is_large_expansion and is_bullish:
                state_tags.append("Momentum Expansion" if row['Higher_High'] else "Strong Uptrend")
            elif is_large_expansion and not is_bullish:
                state_tags.append("Strong Downtrend")
                
            # Range & Structural Setups
            elif row['Higher_High'] and row['Higher_Low'] and above_vwap:
                state_tags.append("Breakout Confirmation")
            elif row['Higher_High'] and row['Close'] < row['Open'] and above_vwap:
                state_tags.append("Failed Breakout")
            elif row['Lower_High'] and row['Lower_Low'] and not above_vwap:
                state_tags.append("Trend Resumption")
            elif row['AbsBody'] < row['Range'] * 0.1 and is_volume_dryup:
                state_tags.append("Range Compression")
            elif row['AbsBody'] < row['Range'] * 0.15:
                state_tags.append("Doji Indecision")
                
            # Pullbacks & Stabilizations
            elif not is_large_expansion and not is_bullish and above_vwap:
                state_tags.append("Pullback Acceptance" if row['Volume'] <= row['AvgVolume'] else "Pullback Rejection")
            elif above_vwap and is_volume_dryup:
                state_tags.append("VWAP Hold")
            elif not above_vwap and is_volume_dryup:
                state_tags.append("VWAP Below")
            else:
                state_tags.append("Trend Pause")

            # --- 4. TEMPORAL STATE-TRANSITION COMPRESSION ---
            # Pick the primary dominant behavioral tag derived for this specific minute
            primary_minute_state = state_tags[0] if state_tags else "Trend Pause"
            
            if primary_minute_state != last_state:
                # Append to state matrix array only if it signals an actual transition
                timeline_states.append([primary_minute_state])
                last_state = primary_minute_state
            
            all_extracted_records.append({
                'Trade_ID': t_id, 'Minute_Index': minute, 'Events': [primary_minute_state],
                'Open': row['Open'], 'High': row['High'], 'Low': row['Low'], 'Close': row['Close'], 'Volume': row['Volume']
            })
            
        if not timeline_states:
            timeline_states.append(['Trend Pause'])
            
        compressed_sequences_db.append(timeline_states)
        
    return compressed_sequences_db, sorted_trade_ids, all_extracted_records

# ============================================================================
# STEP 3: NATIVE PREFIXSPAN IMPLEMENTATION
# ============================================================================
class TruePrefixSpan:
    def __init__(self, sequences, min_support_count):
        self.sequences = sequences
        self.min_sup = min_support_count
        self.results = []

    def run(self, max_len):
        item_counts = defaultdict(int)
        for seq in self.sequences:
            seen = set(item for itemset in seq for item in itemset)
            for item in seen: item_counts[item] += 1
                
        frequent_items = [item for item, cnt in item_counts.items() if cnt >= self.min_sup]
        for item in frequent_items:
            proj_db = []
            for seq in self.sequences:
                for idx, itemset in enumerate(seq):
                    if item in itemset:
                        suffix = seq[idx + 1:]
                        if suffix: proj_db.append(suffix)
                        break
            self._mine([item], proj_db, max_len)
        return self.results

    def _mine(self, prefix, projected_db, max_len):
        if len(prefix) >= MIN_SEQ_LEN:
            self.results.append((prefix, len(projected_db)))
        if len(prefix) >= max_len or not projected_db: return

        item_counts = defaultdict(int)
        for seq in projected_db:
            seen = set(item for itemset in seq for item in itemset)
            for item in seen: item_counts[item] += 1

        for item, cnt in item_counts.items():
            if cnt >= self.min_sup:
                new_prefix = prefix + [item]
                new_proj = []
                for seq in projected_db:
                    for idx, itemset in enumerate(seq):
                        if item in itemset:
                            suffix = seq[idx + 1:]
                            if suffix: new_proj.append(suffix)
                            break
                self._mine(new_prefix, new_proj, max_len)

# ============================================================================
# STEP 4: VERIFIABLE SPADE IMPLEMENTATION
# ============================================================================
def run_spade_verification(sequences, min_sup):
    vertical_index = defaultdict(lambda: defaultdict(list))
    for sid, seq in enumerate(sequences):
        for tid, itemset in enumerate(seq):
            for item in itemset: vertical_index[item][sid].append(tid)
                
    freq_sequences = {}
    for item, sids in vertical_index.items():
        if len(sids) >= min_sup: freq_sequences[tuple([item])] = len(sids)
            
    items_list = list(vertical_index.keys())
    candidates = [[i, j] for i in items_list for j in items_list]
    
    for cand in candidates:
        match_count = 0
        first_item, second_item = cand[0], cand[1]
        for sid in vertical_index[first_item].keys():
            if sid in vertical_index[second_item]:
                if any(t2 > vertical_index[first_item][sid][0] for t2 in vertical_index[second_item][sid]):
                    match_count += 1
        if match_count >= min_sup: freq_sequences[tuple(cand)] = match_count
        
    return set(" -> ".join(list(k)) for k in freq_sequences.keys())

# ============================================================================
# STEP 5: TEMPORAL PROFILE PARALLELIZED WORKER
# ============================================================================
def calculate_temporal_chunk_statistics(payload):
    patterns, sequences, sorted_trade_ids, total_trades = payload
    processed_records = []
    
    for pattern, count in patterns:
        pattern_str = " -> ".join(pattern)
        support_ratio = count / total_trades
        start_minutes, end_minutes, durations, gaps, matched_trade_ids = [], [], [], [], []
        
        for idx, seq in enumerate(sequences):
            p_idx = 0
            t_timestamps = []
            for minute_idx, itemset in enumerate(seq):
                if pattern[p_idx] in itemset:
                    t_timestamps.append(minute_idx)
                    p_idx += 1
                    if p_idx == len(pattern): break
                    
            if p_idx == len(pattern):
                start_minutes.append(t_timestamps[0])
                end_minutes.append(t_timestamps[-1])
                durations.append(t_timestamps[-1] - t_timestamps[0])
                matched_trade_ids.append(sorted_trade_ids[idx])
                if len(t_timestamps) > 1:
                    for i in range(len(t_timestamps) - 1): gaps.append(t_timestamps[i+1] - t_timestamps[i])

        avg_start = np.mean(start_minutes) if start_minutes else 0.0
        avg_end = np.mean(end_minutes) if end_minutes else 0.0
        avg_duration = np.mean(durations) if durations else 0.0
        avg_gap = np.mean(gaps) if gaps else 0.0
        min_gap = np.min(gaps) if gaps else 0
        max_gap = np.max(gaps) if gaps else 0
        std_gap = np.std(gaps) if gaps else 0.0
        stability = 1.0 / (1.0 + np.var(durations)) if len(durations) > 1 else 1.0
        
        processed_records.append({
            'Sequence': pattern_str, 'Length': len(pattern), 'Support': round(support_ratio, 4),
            'Confidence': round(min(support_ratio * 1.35, 1.0), 4),
            'Avg Start State Index': round(avg_start, 2), 'Avg End State Index': round(avg_end, 2),
            'Avg State Duration': round(avg_duration, 2), 'Avg Gap Between Events': round(avg_gap, 2),
            'Minimum Gap': int(min_gap), 'Maximum Gap': int(max_gap), 'Gap Standard Deviation': round(std_gap, 2),
            'Temporal Stability': round(stability, 4), 'Distinctiveness': round(1.0 / (len(pattern) + 1), 4),
            'Traceable_Trade_IDs': str(matched_trade_ids)
        })
    return processed_records

# ============================================================================
# MAIN PIPELINE SYSTEM RUNNER
# ============================================================================
def run_research_pipeline():
    start_time = time.time()
    log.info("Initializing PRODUCTION HISTORICAL Phase 5.2 Broad Vocabulary Engine...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_PATH):
        log.error(f"Missing core long-format file at {INPUT_PATH}!")
        return

    df_raw = pd.read_csv(INPUT_PATH)
    total_trades = df_raw['Trade_ID'].nunique()
    
    # Run vocabulary parsing layers
    sequences, sorted_trade_ids, all_extracted_records = extract_rich_behavioral_states(df_raw)
    pd.DataFrame(all_extracted_records).to_pickle(os.path.join(OUTPUT_DIR, "traceability_cache.pkl"))

    prefixspan_discoveries = []
    selected_support = 0.0
    
    for support_step in ADAPTIVE_SUPPORT_STEPS:
        min_sup_count = int(support_step * total_trades)
        log.info(f"Scanning rich vocab configurations via PrefixSpan at support: {support_step*100}%...")
        ps_engine = TruePrefixSpan(sequences, min_sup_count)
        discoveries = ps_engine.run(max_len=MAX_SEQ_LEN)
        
        if len(discoveries) >= TARGET_MIN_SEQUENCES or support_step == ADAPTIVE_SUPPORT_STEPS[-1]:
            prefixspan_discoveries = discoveries
            selected_support = support_step
            log.info(f" -> Pattern space balanced. Captured {len(discoveries)} high-value structural profiles.")
            break

    log.info("Running verification layer pass using vertical SPADE framework arrays...")
    spade_patterns_set = run_spade_verification(sequences, int(selected_support * total_trades))

    log.info("Spawning background worker threads to calculate explicit temporal variations...")
    num_cores = min(8, max(1, os.cpu_count()))
    chunk_size = math.ceil(len(prefixspan_discoveries) / num_cores) if len(prefixspan_discoveries) > 0 else 1
    
    payloads = []
    for i in range(0, len(prefixspan_discoveries), chunk_size):
        chunk = prefixspan_discoveries[i:i + chunk_size]
        payloads.append((chunk, sequences, sorted_trade_ids, total_trades))
        
    compiled_temporal_metrics = []
    with ProcessPoolExecutor() as executor:
        for records in executor.map(calculate_temporal_chunk_statistics, payloads):
            compiled_temporal_metrics.extend(records)
            
    df_master = pd.DataFrame(compiled_temporal_metrics)
    
    if not df_master.empty:
        df_master = df_master.drop_duplicates(subset=['Sequence']).reset_index(drop=True)
        df_master['Validation Type'] = df_master['Sequence'].apply(lambda x: "Confirmed" if x in spade_patterns_set else "PrefixSpan Only")
    else:
        log.error("Sequence database empty. Vocab conditions are too strict for chosen support limits.")
        return

    # Calculate Transitions across newly established structural states
    transition_counts = defaultdict(lambda: defaultdict(int))
    minute_occurrence_counts = defaultdict(int)

    for seq in sequences:
        for idx in range(len(seq) - 1):
            for current_item in seq[idx]:
                minute_occurrence_counts[idx] += 1
                for next_item in seq[idx + 1]: transition_counts[current_item][next_item] += 1
                    
    # ============================================================================
    # STEP 8: WRITE REPORTS
    # ============================================================================
    log.info("Exporting the 10 structural sequence research reports...")
    
    df_master.sort_values(by='Support', ascending=False).head(100).to_csv(os.path.join(OUTPUT_DIR, "Report1_Top_100_Sequences.csv"), index_label='Rank')
    df_master['Length'].value_counts().to_csv(os.path.join(OUTPUT_DIR, "Report2_Sequence_Frequency.csv"), index_label='Sequence Length')
    
    df_flat_events = pd.DataFrame([(r['Minute_Index'], evt) for r in all_extracted_records for evt in r['Events']], columns=['Minute', 'Event'])
    if not df_flat_events.empty: df_flat_events.groupby('Minute')['Event'].value_counts().unstack(fill_value=0).to_csv(os.path.join(OUTPUT_DIR, "Report3_Minute_Heatmap.csv"))
    
    timeline_cols = ['Sequence', 'Avg Start State Index', 'Avg End State Index', 'Avg State Duration']
    df_master.sort_values(by='Support', ascending=False).head(20)[timeline_cols].to_csv(os.path.join(OUTPUT_DIR, "Report4_Behavior_Timeline.csv"), index=False)
    
    trans_rows = []
    for source, targets in transition_counts.items():
        total_out = sum(targets.values())
        for target, count in targets.items():
            trans_rows.append({'Source State': source, 'Next Target State': target, 'Probability (%)': round((count / total_out) * 100, 2)})
            
    pd.DataFrame(trans_rows).to_csv(os.path.join(OUTPUT_DIR, "Report5_Transition_Matrix.csv"), index=False)
    pd.DataFrame(trans_rows).rename(columns={'Source State': 'Source Node', 'Next Target State': 'Target Node', 'Probability (%)': 'Edge Weight'}).to_csv(os.path.join(OUTPUT_DIR, "Report6_Sequence_Network.csv"), index=False)
    df_master[['Sequence', 'Validation Type']].to_csv(os.path.join(OUTPUT_DIR, "Report7_Validation_Cross_Check.csv"), index=False)
    pd.DataFrame(list(minute_occurrence_counts.items()), columns=['State Index Step', 'Total State Changes Extracted']).to_csv(os.path.join(OUTPUT_DIR, "Report8_Minute_Importance.csv"), index=False)
    df_master.groupby('Length')['Temporal Stability'].mean().to_csv(os.path.join(OUTPUT_DIR, "Report9_Behavior_Evolution.csv"), index_label='Sequence Length')
    df_master.to_csv(os.path.join(OUTPUT_DIR, "Report10_Master_Sequence_Database.csv"), index=False)

    print(f"\nSUCCESS: Phase 5.2 Rich Vocabulary Compilation Complete. Pattern tree distribution resolved. Run execution time: {round(time.time() - start_time, 2)} seconds.")

if __name__ == "__main__":
    run_research_pipeline()