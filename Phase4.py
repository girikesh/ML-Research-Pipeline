import os
import time
import logging
from collections import defaultdict
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth

# ============================================================================
# LOGGING SETUP
# ============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("Phase4_Signature_Engine")

# ============================================================================
# ENVIRONMENTAL CONFIGURATION & HYPERPARAMETERS
# ============================================================================
INPUT_PATH = r"D:\Backtest\ML\Phase3_Outputs\Optimized_Feature_Matrix_Unscaled.csv"
OUTPUT_DIR = r"D:\Backtest\ML\Phase4_Outputs"

ADAPTIVE_SUPPORT_STEPS = [0.20, 0.15, 0.10, 0.075, 0.05, 0.03]
TARGET_MIN_ITEMSETS = 250
MIN_PATTERN_LENGTH = 4    
MAX_PATTERN_LENGTH = 6    

# ============================================================================
# STRICT INSTITUTIONAL CATEGORY MAPPING DICTIONARY
# ============================================================================
FEATURE_GROUPS = {
    'trend': ['trend', 'slope', 'angle', 'regression', 'directional', 'bullish', 'bearish', 'uptrend', 'downtrend'],
    'volatility': ['atr', 'range', 'volatility', 'std', 'variance', 'outside bar', 'expansion', 'blast'],
    'volume': ['vol', 'accumulated', 'cvd', 'obv', 'liquidity', 'delta', 'density', 'dry up', 'spike'],
    'structure': ['hh', 'hl', 'lh', 'll', 'swing', 'breakout', 'pullback', 'pivot', 'structure', 'higher high', 'lower high', 'lowest low', 'highest high'],
    'candlestick': ['doji', 'hammer', 'star', 'marubozu', 'engulfing', 'body', 'wick', 'candle', 'shooting star'],
    'volume_profile': ['poc', 'vah', 'val', 'concentration', 'profile', 'value area'],
    'compression': ['bb_width', 'nr4', 'nr7', 'squeeze', 'compression', 'narrow'],
    'microstructure': ['cross', 'rejection', 'vwap', 'ema', 'sma', 'distance', 'dist', 'anchor', 'orbit'],
    'time': ['time', 'idx', 'minute', 'hour', 'early', 'midday', 'late']
}

def identify_token_category(token_str: str) -> str:
    """Traces clean translated tokens directly back to financial domains."""
    tok_lower = token_str.lower()
    for category, keywords in FEATURE_GROUPS.items():
        if any(kw in tok_lower for kw in keywords):
            return category
    return 'sliding_window' if 'sub_seq' in tok_lower else 'microstructure'

# ============================================================================
# HIGH-FIDELITY TRANSLATION LAYER
# ============================================================================
def build_precomputed_threshold_encoder(df: pd.DataFrame, feature_cols: list) -> dict:
    """Precomputes exact distribution quantiles once across the dataset."""
    encoder_meta = {}
    for col in feature_cols:
        series = df[col].dropna()
        if series.empty: continue
        unique_vals = series.unique()
        
        if len(unique_vals) <= 2 or set(unique_vals).issubset({0, 1, 0.0, 1.0}):
            encoder_meta[col] = {'type': 'binary'}
            continue
            
        raw_lower = col.lower()
        if any(k in raw_lower for k in ['slope', 'angle', 'regression']):
            encoder_meta[col] = {
                'type': 'trend',
                'q10': series.quantile(0.10), 'q30': series.quantile(0.30),
                'q50': series.quantile(0.50), 'q70': series.quantile(0.70), 'q90': series.quantile(0.90)
            }
        elif any(k in raw_lower for k in ['vwap', 'ema', 'distance', 'dist']):
            encoder_meta[col] = {
                'type': 'distance',
                'q15': series.quantile(0.15), 'q40': series.quantile(0.40),
                'q60': series.quantile(0.60), 'q85': series.quantile(0.85)
            }
        elif any(k in raw_lower for k in ['vol', 'accumulated', 'density']):
            encoder_meta[col] = {
                'type': 'volume',
                'q25': series.quantile(0.25), 'q65': series.quantile(0.65), 'q93': series.quantile(0.93)
            }
        elif any(k in raw_lower for k in ['count_lh', 'count_hh', 'lh', 'hh', 'outside_bars']):
            encoder_meta[col] = {
                'type': 'count_structure',
                'q33': series.quantile(0.33), 'q66': series.quantile(0.66)
            }
        else:
            encoder_meta[col] = {
                'type': 'standard',
                'q33': series.quantile(0.33), 'q66': series.quantile(0.66)
            }
    return encoder_meta

def translate_row_to_market_language(row: pd.Series, feature_cols: list, meta_rules: dict) -> list:
    """Converts raw rows into human-readable trading behavioral states."""
    basket = []
    for col in feature_cols:
        if col not in meta_rules: continue
        val = row[col]
        if pd.isna(val): continue
        
        rule = meta_rules[col]
        clean_name = col.replace('_', ' ').title()
        
        # Format names cleanly to prevent naming bloat
        clean_name = clean_name.replace('Count ', '').replace('Time Idx ', 'Time of ')
        
        if rule['type'] == 'binary':
            if val >= 0.5: basket.append(f"{clean_name} Confirmed")
            
        elif rule['type'] == 'trend':
            if val <= rule['q10']: basket.append(f"{clean_name}: Strong Downtrend")
            elif val <= rule['q30']: basket.append(f"{clean_name}: Slight Downtrend")
            elif val <= rule['q50']: basket.append(f"{clean_name}: Flat Consolidation")
            elif val <= rule['q70']: basket.append(f"{clean_name}: Slight Uptrend")
            elif val <= rule['q90']: basket.append(f"{clean_name}: Strong Uptrend")
            else: basket.append(f"{clean_name}: Extreme Trend Acceleration")
            
        elif rule['type'] == 'distance':
            if val <= rule['q15']: basket.append(f"{clean_name}: Deep Extended Below Anchor")
            elif val <= rule['q40']: basket.append(f"{clean_name}: Slightly Below Anchor")
            elif val <= rule['q60']: basket.append(f"{clean_name}: Neutral Orbit Around Anchor")
            elif val <= rule['q85']: basket.append(f"{clean_name}: Slightly Above Anchor")
            else: basket.append(f"{clean_name}: Extended High Above Anchor")
            
        elif rule['type'] == 'volume':
            if val <= rule['q25']: basket.append(f"{clean_name}: Volume Dry Up")
            elif val <= rule['q65']: basket.append(f"{clean_name}: Normal Volume Density")
            elif val <= rule['q93']: basket.append(f"{clean_name}: Heavy Institutional Volume")
            else: basket.append(f"{clean_name}: Volumetric Volume Spike")
            
        elif rule['type'] == 'count_structure':
            # Specialized translation logic for counting behavioral patterns
            if val == 0: basket.append(f"Zero {clean_name} (Clean Market Structure)")
            elif val <= rule['q33']: basket.append(f"Infrequent {clean_name} Footprint")
            elif val <= rule['q66']: basket.append(f"Moderate {clean_name} Activity")
            else: basket.append(f"Persistent {clean_name} Expansion")
            
        elif rule['type'] == 'standard':
            if val <= rule['q33']: basket.append(f"{clean_name}: Compressed State")
            elif val <= rule['q66']: basket.append(f"{clean_name}: Balanced Baseline")
            else: basket.append(f"{clean_name}: Kinetic Expansion")
    return basket

# ============================================================================
# INTERNAL COMBINATORIAL VALIDATION LOGIC
# ============================================================================
def calculate_sub_rule_metrics(pattern_frozenset, df_bool, total_trades) -> tuple:
    """Calculates internal confidence and lift scores within the basket population."""
    items = list(pattern_frozenset)
    if len(items) < 2:
        return 1.0, 1.0
        
    # Split the combination into a directional check (Item 1 -> Items 2,3,4,5)
    antecedent = frozenset([items[0]])
    consequent = frozenset(items[1:])
    
    support_both = (df_bool[items].all(axis=1).sum()) / total_trades
    support_ant = (df_bool[list(antecedent)].all(axis=1).sum()) / total_trades
    support_con = (df_bool[list(consequent)].all(axis=1).sum()) / total_trades
    
    if support_ant == 0 or support_con == 0:
        return 0.5, 1.0
        
    confidence = support_both / support_ant
    lift = support_both / (support_ant * support_con)
    return round(confidence, 4), round(lift, 4)

# ============================================================================
# PIPELINE RUN ENGINE
# ============================================================================
def run_phase4_pipeline():
    start_time = time.time()
    log.info("Starting Redesigned Phase 4 Behavioral Fingerprint Engine...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_PATH):
        log.error(f"Missing input: {INPUT_PATH}"); return
        
    df_raw = pd.read_csv(INPUT_PATH)
    if 'is_outlier' in df_raw.columns:
        df_raw = df_raw[df_raw['is_outlier'] == 0].reset_index(drop=True)
        
    meta_cols = ['symbol', 'date', 'target_eod_score', 'is_outlier']
    feature_cols = [c for c in df_raw.columns if c not in meta_cols]
    
    total_trades = len(df_raw)
    total_features = len(feature_cols)
    log.info(f"Loaded {total_trades} trades across {total_features} features.")
    
    meta_rules = build_precomputed_threshold_encoder(df_raw, feature_cols)
    baskets = [translate_row_to_market_language(row, feature_cols, meta_rules) for _, row in df_raw.iterrows()]
    
    all_unique_tokens = sorted(list(set([t for b in baskets for t in b])))
    log.info(f"Generated {len(all_unique_tokens)} human-readable behavioral tokens.")
    
    # Calculate global token occurrence baselines for distinctiveness metrics
    token_base_counts = defaultdict(int)
    for b in baskets:
        for t in b: token_base_counts[t] += 1
        
    token_base_freq = {t: (count / total_trades) for t, count in token_base_counts.items()}
    
    # Create the matrix frame for FP-Growth
    encoded_matrix = [[1 if tok in b else 0 for tok in all_unique_tokens] for b in baskets]
    df_bool = pd.DataFrame(encoded_matrix, columns=all_unique_tokens, dtype=bool)
    
    all_frequent_itemsets = pd.DataFrame()
    selected_support = 0.0
    
    for sup in ADAPTIVE_SUPPORT_STEPS:
        log.info(f"Evaluating FP-Tree layer space at Support: {round(sup * 100, 2)}%...")
        itemsets = fpgrowth(df_bool, min_support=sup, use_colnames=True)
        itemsets['length'] = itemsets['itemsets'].apply(len)
        
        high_order_sets = itemsets[(itemsets['length'] >= MIN_PATTERN_LENGTH) & (itemsets['length'] <= MAX_PATTERN_LENGTH)]
        if len(high_order_sets) >= TARGET_MIN_ITEMSETS:
            all_frequent_itemsets = itemsets
            selected_support = sup
            log.info(f" -> Target satisfied! Retained {len(high_order_sets)} signatures at {sup*100}% support.")
            break
            
    if all_frequent_itemsets.empty:
        log.warning("Defaulting to lower baseline support bounds to capture patterns...")
        all_frequent_itemsets = fpgrowth(df_bool, min_support=0.03, use_colnames=True)
        all_frequent_itemsets['length'] = all_frequent_itemsets['itemsets'].apply(len)
        selected_support = 0.03

    all_frequent_itemsets['pattern_str'] = all_frequent_itemsets['itemsets'].apply(lambda x: " + ".join(list(x)))
    
    # Process final scoring metrics on targeted high-order signatures
    scored_records = []
    high_order_itemsets = all_frequent_itemsets[(all_frequent_itemsets['length'] >= MIN_PATTERN_LENGTH) & (all_frequent_itemsets['length'] <= MAX_PATTERN_LENGTH)]
    
    log.info("Calculating structural sub-rules and pattern metrics...")
    for _, row in high_order_itemsets.iterrows():
        items_frozenset = row['itemsets']
        items_list = list(items_frozenset)
        
        # Compute exact internal population metrics to replace 1.0 baselines
        confidence, lift = calculate_sub_rule_metrics(items_frozenset, df_bool, total_trades)
        
        # CRITICAL FIX: Direct token category lookups
        categories = set([identify_token_category(item) for item in items_list])
        categories_used = ", ".join(list(categories)).upper()
        unique_cat_count = max(len(categories), 1)
        
        # Calculate Distinctiveness Score via Information Entropy
        distinctiveness_val = np.mean([-np.log2(token_base_freq[item]) for item in items_list])
        
        # Score Equation Formulas
        w_support = row['support'] * 4.0
        w_length = ((len(items_list) - MIN_PATTERN_LENGTH) / 3.0) * 1.5
        w_lift = min(lift / 3.0, 2.0)
        w_confidence = confidence * 2.0
        w_diversity = (unique_cat_count / 6.0) * 2.5
        
        pattern_score = w_support + w_length + w_lift + w_confidence + w_diversity
        
        record = {
            'Pattern': row['pattern_str'],
            'Length': len(items_list),
            'Support': round(row['support'], 4),
            'Confidence': confidence,
            'Lift': lift,
            'Distinctiveness Score': round(distinctiveness_val, 4),
            'Pattern Score': round(pattern_score, 4),
            'Categories Used': categories_used
        }
        scored_records.append(record)

    df_patterns = pd.DataFrame(scored_records) if scored_records else pd.DataFrame(columns=['Pattern','Length','Support','Confidence','Lift','Distinctiveness Score','Pattern Score','Categories Used'])
    df_patterns_sorted = df_patterns.sort_values(by='Pattern Score', ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------------
    # REPORT DISPATCH EXPORT ENGINE
    # ------------------------------------------------------------------------
    log.info("Step 4: Compiling and exporting the 8 updated asset reports...")
    
    # Report 1: Top 100 Highest Ranked Structural Alpha Patterns
    df_report1 = df_patterns_sorted.head(100).copy()
    if not df_report1.empty:
        df_report1['Rank'] = df_report1.index + 1
        df_report1 = df_report1[['Rank', 'Pattern', 'Support', 'Confidence', 'Lift', 'Distinctiveness Score', 'Pattern Score', 'Categories Used']]
    df_report1.to_csv(os.path.join(OUTPUT_DIR, "Report1_Top_100_Patterns.csv"), index=False)
    
    # Reports 2, 3, 4: Structural Combinations Length Splitting Passes
    all_frequent_itemsets[all_frequent_itemsets['length'] == 1][['pattern_str', 'support']].rename(columns={'pattern_str': 'Feature Token'}).to_csv(os.path.join(OUTPUT_DIR, "Report2_Single_Features.csv"), index=False)
    all_frequent_itemsets[all_frequent_itemsets['length'] == 2][['pattern_str', 'support']].rename(columns={'pattern_str': 'Two-Feature Pattern'}).to_csv(os.path.join(OUTPUT_DIR, "Report3_Two_Feature_Combinations.csv"), index=False)
    all_frequent_itemsets[all_frequent_itemsets['length'] == 3][['pattern_str', 'support']].rename(columns={'pattern_str': 'Three-Feature Pattern'}).to_csv(os.path.join(OUTPUT_DIR, "Report4_Three_Feature_Combinations.csv"), index=False)
    
    # Report 5: CRITICAL FIX - Balanced Category Contribution Framework 
    cat_counts = defaultdict(int)
    top_targets = df_patterns_sorted.head(100)
    for _, row in top_targets.iterrows():
        cats = [c.strip().upper() for c in str(row['Categories Used']).split(',') if c.strip()]
        for c in cats: cat_counts[c] += 1
            
    df_report5 = pd.DataFrame([
        {'Category': cat, 'Appearance Pct in Top 100 Signatures': f"{round((count / max(len(top_targets),1)) * 100, 2)}%"}
        for cat, count in cat_counts.items()
    ]).sort_values(by='Appearance Pct in Top 100 Signatures', ascending=False)
    df_report5.to_csv(os.path.join(OUTPUT_DIR, "Report5_Category_Contribution.csv"), index=False)
    
    # Report 6 & 7: Network Topology Map and Core Population Frequencies
    network_links = []
    for _, row in high_order_itemsets.iterrows():
        it = list(row['itemsets'])
        if len(it) > 1:
            for i in range(len(it)-1): network_links.append({'Source': it[i], 'Target': it[i+1], 'Support': row['support']})
    if network_links:
        pd.DataFrame(network_links).groupby(['Source', 'Target']).mean().reset_index().to_csv(os.path.join(OUTPUT_DIR, "Report6_Pattern_Network.csv"), index=False)
    else:
        pd.DataFrame(columns=['Source', 'Target', 'Support']).to_csv(os.path.join(OUTPUT_DIR, "Report6_Pattern_Network.csv"), index=False)
        
    token_counts = [{'Encoded Feature Token': col, 'Active Trade Presence Count': df_bool[col].sum(), 'Base Ratio': round(df_bool[col].sum() / total_trades, 4)} for col in df_bool.columns]
    pd.DataFrame(token_counts).sort_values(by='Active Trade Presence Count', ascending=False).to_csv(os.path.join(OUTPUT_DIR, "Report7_Feature_Frequency.csv"), index=False)
    
    # NEW REPORT 8: Isolated Distinctive and Unique Character Signatures
    if not df_patterns.empty:
        df_report8 = df_patterns.sort_values(by='Distinctiveness Score', ascending=False).head(50).copy()
        df_report8['Rank'] = np.arange(1, len(df_report8) + 1)
        df_report8 = df_report8[['Rank', 'Pattern', 'Support', 'Distinctiveness Score', 'Pattern Score', 'Categories Used']]
    else:
        df_report8 = pd.DataFrame(columns=['Rank', 'Pattern', 'Support', 'Distinctiveness Score', 'Pattern Score', 'Categories Used'])
    df_report8.to_csv(os.path.join(OUTPUT_DIR, "Report8_Top_Distinctive_Patterns.csv"), index=False)

    # Print execution statistics summary metrics
    elapsed = round(time.time() - start_time, 2)
    avg_len = round(df_patterns_sorted['Length'].mean(), 2) if not df_patterns_sorted.empty else 0
    max_len = df_patterns_sorted['Length'].max() if not df_patterns_sorted.empty else 0
    
    print("\n" + "="*50 + "\n QUALITY CONTROL MONITOR SUMMARY\n" + "="*50)
    print(f" Total Analyzed Trades     : {total_trades}")
    print(f" Total Core Features       : {total_features}")
    print(f" Total Encoded Tokens      : {len(all_unique_tokens)}")
    print(f" Support Threshold Used    : {selected_support * 100}%")
    print(f" High-Order Signatures Found: {len(high_order_itemsets)}")
    print(f" Average Pattern Length    : {avg_len}")
    print(f" Max Pattern Length        : {max_len}")
    print(f" Pipeline Execution Time   : {elapsed} seconds")
    print("="*50 + "\nAll updated reports successfully exported. Ready for sequence tracking.\n")

if __name__ == "__main__":
    run_phase4_pipeline()

