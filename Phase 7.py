import os
import time
import logging
import warnings
from math import ceil
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

# Numba high-performance machine code compiler
from numba import jit, prange

# Machine Learning Modules
from sklearn.cluster import AgglomerativeClustering

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("Phase7_Production_Engine")

# ============================================================================
# DIRECTORY & RESOURCE CONFIGURATIONS
# ============================================================================
INPUT_PATH = r"D:\Backtest\ML\Original_Minute_Trades_OHLCV.csv"
PHASE4_DIR = r"D:\Backtest\ML\Phase4_Outputs"
PHASE5_DIR = r"D:\Backtest\ML\Phase5_Outputs"
PHASE6_DIR = r"D:\Backtest\ML\Phase6_Outputs"
OUTPUT_DIR = r"D:\Backtest\ML\Phase7_Outputs"

WINDOW_SIZES = [5, 7, 10, 12, 15, 20, 25, 30]
TARGET_SIGMA = 0.50 # Operational baseline midpoint configuration

# Strategic Channel Weights (Price Dominates, Volume Influences, Rest Refine)
CHANNEL_WEIGHTS = np.array([0.45, 0.25, 0.10, 0.08, 0.07, 0.05], dtype=np.float64)

# ============================================================================
# CORE NUMBA-ACCELERATED WEIGHTED MULTIVARIATE MATRIX PROFILE CALCULATOR
# ============================================================================
@jit(nopython=True, fastmath=True)
def _calculate_weighted_distance_profile(matrix, query, m, weights):
    n, num_channels = matrix.shape
    k = n - m + 1
    dist_prof = np.zeros(k, dtype=np.float64)
    
    for i in range(k):
        accum_sq = 0.0
        for c in range(num_channels):
            w = weights[c]
            for j in range(m):
                diff = matrix[i + j, c] - query[j, c]
                accum_sq += w * (diff * diff)
        dist_prof[i] = np.sqrt(accum_sq)
    return dist_prof

@jit(nopython=True, fastmath=True, parallel=True)
def compute_weighted_matrix_profile(matrix, m, exclusion_zone, weights):
    n, num_channels = matrix.shape
    k = n - m + 1
    mp = np.full(k, np.inf, dtype=np.float64)
    mp_idx = np.full(k, -1, dtype=np.int64)
    
    for i in prange(k):
        accum_dist_sq = np.zeros(k, dtype=np.float64)
        for c in range(num_channels):
            w = weights[c]
            query = matrix[i:i+m, c]
            ts = matrix[:, c]
            for rolling_idx in range(k):
                sq_sum = 0.0
                for step in range(m):
                    diff = ts[rolling_idx + step] - query[step]
                    sq_sum += diff * diff
                accum_dist_sq[rolling_idx] += w * sq_sum
        
        min_val = np.inf
        min_pos = -1
        for rolling_idx in range(k):
            if abs(rolling_idx - i) <= exclusion_zone:
                continue
            dist = np.sqrt(accum_dist_sq[rolling_idx])
            if dist < min_val:
                min_val = dist
                min_pos = rolling_idx
        mp[i] = min_val
        mp_idx[i] = min_pos
    return mp, mp_idx

def execute_stratified_normalization(df):
    df = df.sort_values(['Trade_ID', 'Minute_Index']).reset_index(drop=True)
    df['VWAP_Num'] = (df['Close'] * df['Volume']).groupby(df['Trade_ID']).cumsum()
    df['VWAP_Den'] = df['Volume'].groupby(df['Trade_ID']).cumsum()
    df['VWAP'] = df['VWAP_Num'] / np.where(df['VWAP_Den'] == 0, 1, df['VWAP_Den'])
    df['TrueRange'] = np.maximum(df['High'] - df['Low'], 
                                 np.maximum((df['High'] - df['Close'].shift(1)).abs(), 
                                            (df['Low'] - df['Close'].shift(1)).abs()))
    df.loc[df['Minute_Index'] == 0, 'TrueRange'] = df['High'] - df['Low']
    
    trade_grouped = df.groupby('Trade_ID', group_keys=False)
    df['ATR'] = trade_grouped['TrueRange'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df['Momentum'] = df['Close'] - trade_grouped['Close'].shift(3).fillna(0.0)
    
    channels = ['Close', 'Volume', 'VWAP', 'ATR', 'TrueRange', 'Momentum']
    trade_ids = sorted(df['Trade_ID'].unique().tolist())
    
    normalized_profiles = {}
    for t_id in trade_ids:
        sub_df = df[df['Trade_ID'] == t_id].sort_values('Minute_Index').head(60)
        if len(sub_df) < 60: continue
        raw_matrix = sub_df[channels].values.copy()
        norm_matrix = np.zeros_like(raw_matrix)
        for c in range(raw_matrix.shape[1]):
            vec = raw_matrix[:, c]
            std = np.std(vec)
            norm_matrix[:, c] = (vec - np.mean(vec)) / (std if std > 0 else 1e-8)
        normalized_profiles[t_id] = norm_matrix
    return normalized_profiles

def process_window_matrix_profile(payload):
    m, flattened_ts, trade_boundaries, weights = payload
    exclusion_zone = int(m // 2)
    mp, mp_idx = compute_weighted_matrix_profile(flattened_ts, m, exclusion_zone, weights)
    
    k = len(mp)
    valid_mp = mp.copy()
    valid_mp_idx = mp_idx.copy()
    
    for i in range(k):
        if trade_boundaries[i] != trade_boundaries[i + m - 1]:
            valid_mp[i] = np.inf
            valid_mp_idx[i] = -1
            continue
        matched_pos = valid_mp_idx[i]
        if matched_pos != -1:
            if trade_boundaries[matched_pos] != trade_boundaries[matched_pos + m - 1] or trade_boundaries[matched_pos] != trade_boundaries[i]:
                valid_mp[i] = np.inf
                valid_mp_idx[i] = -1
    return m, valid_mp, valid_mp_idx

def discover_and_map_phase_labels(directory_path, keywords):
    mapping_dict = {}
    if not os.path.exists(directory_path):
        return mapping_dict
        
    for file in os.listdir(directory_path):
        if not file.endswith('.csv'): continue
        try:
            df = pd.read_csv(os.path.join(directory_path, file))
            trade_cols = [c for c in df.columns if 'trade' in c.lower() and 'id' in c.lower()]
            if not trade_cols:
                trade_cols = [c for c in df.columns if 'trade' in c.lower()]
                
            if trade_cols:
                t_col = trade_cols[0]
                target_cols = [c for c in df.columns if any(k in c.lower() for k in keywords) and c != t_col]
                if target_cols:
                    lbl_col = target_cols[0]
                    for _, row in df.iterrows():
                        raw_key = str(row[t_col]).strip()
                        if raw_key.endswith('.0'): raw_key = raw_key[:-2]
                        mapping_dict[raw_key] = str(row[lbl_col]).strip()
                    log.info(f"-> Linked labels from file: {file} using [{t_col} -> {lbl_col}]")
                    break 
        except Exception: pass
    return mapping_dict

# ============================================================================
# MAIN PIPELINE EXECUTION ENGINE
# ============================================================================
def execute_local_motif_discovery_pipeline():
    log.info("Starting Phase 7 Production Local Motif & Discord Pipeline...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_PATH):
        log.error(f"Missing core raw data configuration file: {INPUT_PATH}")
        return

    df_raw = pd.read_csv(INPUT_PATH)
    df_raw = df_raw[df_raw['Minute_Index'] < 60].reset_index(drop=True)
    
    log.info("Compiling isolated Z-Score normalization workspace layer...")
    active_trajectories = execute_stratified_normalization(df_raw)
    trade_keys = sorted(list(active_trajectories.keys()))
    num_trades = len(trade_keys)
    
    if num_trades == 0:
        log.error("Zero structured 60-minute trajectories found.")
        return
        
    list_arrays, trade_boundaries, occurrence_meta = [], [], []
    for idx, t_id in enumerate(trade_keys):
        arr = active_trajectories[t_id]
        list_arrays.append(arr)
        for minute in range(len(arr)):
            trade_boundaries.append(idx)
            occurrence_meta.append({'Trade_ID': t_id, 'Minute': minute})
            
    flattened_ts = np.vstack(list_arrays)
    trade_boundaries = np.array(trade_boundaries, dtype=np.int64)
    
    log.info(f"Spawning parallel workers over target window lengths: {WINDOW_SIZES}...")
    mp_store, mp_idx_store = {}, {}
    payloads = [(m, flattened_ts, trade_boundaries, CHANNEL_WEIGHTS) for m in WINDOW_SIZES]
    
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count())) as executor:
        for m, v_mp, v_mp_idx in executor.map(process_window_matrix_profile, payloads):
            mp_store[m] = v_mp
            mp_idx_store[m] = v_mp_idx

    # Dynamic cross-validation label loading
    p4_map = discover_and_map_phase_labels(PHASE4_DIR, ['profile', 'fingerprint', 'label', 'cluster'])
    p5_map = discover_and_map_phase_labels(PHASE5_DIR, ['string', 'sequence', 'pattern', 'text'])
    p6_map = discover_and_map_phase_labels(PHASE6_DIR, ['family', 'group', 'medoid', 'cluster'])

    # ============================================================================
    # PRODUCTION EXTRACTION ENGINE (OPTIMIZED TO SINGLE-PASS LOOKUP)
    # ============================================================================
    log.info("Extracting operational motifs and discords...")
    all_occurrences_records, motif_library_records, discord_library_records = [], [], []
    window_stability_metrics, minute_density_map = [], np.zeros(60)
    motif_counter, discord_counter = 0, 0
    
    for m in WINDOW_SIZES:
        mp, mp_idx = mp_store[m], mp_idx_store[m]
        valid_indices = np.where((mp != np.inf) & (~np.isnan(mp)))[0]
        if len(valid_indices) == 0: continue
            
        # Discords
        sorted_by_dist_desc = valid_indices[np.argsort(mp[valid_indices])][::-1]
        selected_discords = []
        for idx in sorted_by_dist_desc:
            if any(abs(idx - d_idx) < m for d_idx in selected_discords): continue
            selected_discords.append(idx)
            if len(selected_discords) >= 5: break
                
        for d_idx in selected_discords:
            discord_counter += 1
            meta = occurrence_meta[d_idx]
            discord_library_records.append({
                'Discord ID': f"DSC_{discord_counter}", 'Trade_ID': meta['Trade_ID'],
                'Start Minute': meta['Minute'], 'End Minute': meta['Minute'] + m, 'Window Size': m,
                'Distance Score': round(float(mp[d_idx]), 4), 'Reason': "Local Matrix Anomaly Peak"
            })
            
        # Motifs Extraction
        sorted_by_dist_asc = valid_indices[np.argsort(mp[valid_indices])]
        selected_motifs, committed_motif_shapes = [], []
        window_dist_std = np.std(mp[valid_indices])
        
        for idx in sorted_by_dist_asc:
            if any(abs(idx - m_idx) < m for m_idx in selected_motifs): continue
            current_shape = flattened_ts[idx : idx + m, :]
            is_redundant = False
            for saved_shape in committed_motif_shapes:
                cc = np.corrcoef(current_shape[:, 0], saved_shape[:, 0])[0, 1]
                if not np.isnan(cc) and cc > 0.85: 
                    is_redundant = True
                    break
            if is_redundant: continue
            selected_motifs.append(idx)
            committed_motif_shapes.append(current_shape)
            if len(selected_motifs) >= 10: break
                
        window_stability_metrics.append({
            'Window Size': m, 'Stability Score': round(float(1.0 / (1.0 + np.mean(mp[valid_indices]))), 4),
            'Confidence Value': round(float(1.0 / (1.0 + window_dist_std)), 4), 'Distance Variance': round(float(np.var(mp[valid_indices])), 4)
        })
        
        for m_idx in selected_motifs:
            motif_counter += 1
            m_id = f"MOTIF_{m}_N_{motif_counter}"
            dist_val = mp[m_idx]
            query_fragment = flattened_ts[m_idx : m_idx + m, :]
            scan_dists = _calculate_weighted_distance_profile(flattened_ts, query_fragment, m, CHANNEL_WEIGHTS)
            
            # Apply fixed 0.50 Sigma threshold rule directly
            adaptive_threshold = dist_val + (TARGET_SIGMA * window_dist_std)
            matching_positions = np.where(scan_dists <= adaptive_threshold)[0]
            
            clean_occurrences = []
            for pos in matching_positions:
                if trade_boundaries[pos] != trade_boundaries[pos + m - 1]: continue
                if any(abs(pos - c_pos) < m for c_pos in clean_occurrences): continue
                clean_occurrences.append(pos)
                
            if len(clean_occurrences) < 2:
                clean_occurrences = [m_idx, mp_idx[m_idx]]
                
            occ_trades, occ_distances = [], []
            for o_pos in clean_occurrences:
                o_meta = occurrence_meta[o_pos]
                o_dist = float(scan_dists[o_pos]) if o_pos < len(scan_dists) else dist_val
                occ_trades.append(o_meta['Trade_ID'])
                occ_distances.append(o_dist)
                for step in range(m):
                    minute_density_map[(o_meta['Minute'] + step) % 60] += 1
                    
                all_occurrences_records.append({
                    'Occ_ID': f"OCC_{len(all_occurrences_records)+1}", 'Motif ID': m_id, 'Window Length': m,
                    'Trade_ID': o_meta['Trade_ID'], 'Start Minute': o_meta['Minute'], 'End Minute': o_meta['Minute'] + m,
                    'Local Distance': round(o_dist, 4)
                })
                
            motif_library_records.append({
                'Motif ID': m_id, 'Window Length': m, 'Support': len(clean_occurrences),
                'Frequency': round(len(clean_occurrences) / num_trades, 4), 'Average Distance': round(float(np.mean(occ_distances)), 4),
                'Confidence': round(float(1.0 / (1.0 + np.mean(occ_distances))), 4), 'Start Minute': occurrence_meta[m_idx]['Minute'],
                'End Minute': occurrence_meta[m_idx]['Minute'] + m, 'Trades Containing Motif': ";".join(map(str, set(occ_trades)))  
            })

    df_motifs_lib = pd.DataFrame(motif_library_records)
    df_discords_lib = pd.DataFrame(discord_library_records)
    df_master_occurrences = pd.DataFrame(all_occurrences_records)

    # Families
    motif_family_records = []
    if len(df_motifs_lib) >= 2:
        cluster_features = df_motifs_lib[['Window Length', 'Support', 'Average Distance', 'Confidence', 'Start Minute']].values
        scaled = (cluster_features - np.mean(cluster_features, axis=0)) / (np.std(cluster_features, axis=0) + 1e-8)
        agg_cluster = AgglomerativeClustering(n_clusters=min(5, len(df_motifs_lib)), metric='euclidean', linkage='ward')
        df_motifs_lib['Family Label'] = [f"Family_{lbl+1}" for lbl in agg_cluster.fit_predict(scaled)]
        for lbl in sorted(list(set(df_motifs_lib['Family Label']))):
            sub_m = df_motifs_lib[df_motifs_lib['Family Label'] == lbl]
            motif_family_records.append({
                'Family': lbl, 'Members Count': len(sub_m), 'Members': ";".join(sub_m['Motif ID'].tolist()),
                'Representative Motif': sub_m.sort_values(by=['Support', 'Confidence'], ascending=[False, False]).iloc[0]['Motif ID'],
                'Average Similarity Score': round(float(np.mean(sub_m['Confidence'])), 4)
            })

    # Cross Validation Generation
    cross_val_records = []
    for _, row in df_master_occurrences.iterrows():
        t_key = str(row['Trade_ID'])
        cross_val_records.append({
            'Occurrence ID': row['Occ_ID'], 'Motif ID': row['Motif ID'], 'Trade_ID': row['Trade_ID'],
            'Phase 4 Fingerprint Profile': p4_map.get(t_key, "UNLINKED: Dynamic Scan Empty"),
            'Phase 5 Sequence String': p5_map.get(t_key, "UNLINKED: Dynamic Scan Empty"),
            'Phase 6 Shape Family Label': p6_map.get(t_key, "UNLINKED: Dynamic Scan Empty")
        })
    df_cross_val = pd.DataFrame(cross_val_records)

    # Save all operational output reports
    df_motifs_lib.to_csv(os.path.join(OUTPUT_DIR, "Report1_Top_100_Motifs.csv"), index=False)
    df_motifs_lib[['Motif ID', 'Start Minute', 'End Minute', 'Trades Containing Motif']].to_csv(os.path.join(OUTPUT_DIR, "Report2_Motif_Library.csv"), index=False)
    df_discords_lib.to_csv(os.path.join(OUTPUT_DIR, "Report3_Discord_Library.csv"), index=False)
    if motif_family_records: pd.DataFrame(motif_family_records).to_csv(os.path.join(OUTPUT_DIR, "Report4_Motif_Families.csv"), index=False)
    df_cross_val.to_csv(os.path.join(OUTPUT_DIR, "Report6_Cross_Validation.csv"), index=False)
    pd.DataFrame({'Minute_Index': np.arange(60), 'Motif_Density_Count': minute_density_map}).to_csv(os.path.join(OUTPUT_DIR, "Report7_Minute_Importance.csv"), index=False)
    pd.DataFrame(window_stability_metrics).to_csv(os.path.join(OUTPUT_DIR, "Report8_Motif_Stability.csv"), index=False)
    
    heatmap_matrix = np.zeros((len(WINDOW_SIZES), 60))
    for idx, m in enumerate(WINDOW_SIZES):
        for _, occ_row in df_master_occurrences[df_master_occurrences['Window Length'] == m].iterrows():
            for step in range(m): heatmap_matrix[idx, (occ_row['Start Minute'] + step) % 60] += 1
    pd.DataFrame(heatmap_matrix, index=[f"Win_{m}" for m in WINDOW_SIZES], columns=[f"Min_{i}" for i in range(60)]).to_csv(os.path.join(OUTPUT_DIR, "Report9_Motif_Heatmap_Matrix.csv"))
    df_master_occurrences.to_csv(os.path.join(OUTPUT_DIR, "Report10_Master_Motif_Database.csv"), index=False)

    spectrum_bins = {'2-3 trades': 0, '4-10 trades': 0, '11-25 trades': 0, '26-50 trades': 0, '>50 trades': 0}
    if not df_motifs_lib.empty:
        for s_val in df_motifs_lib['Support'].values:
            if 2 <= s_val <= 3: spectrum_bins['2-3 trades'] += 1
            elif 4 <= s_val <= 10: spectrum_bins['4-10 trades'] += 1
            elif 11 <= s_val <= 25: spectrum_bins['11-25 trades'] += 1
            elif 26 <= s_val <= 50: spectrum_bins['26-50 trades'] += 1
            elif s_val > 50: spectrum_bins['>50 trades'] += 1
    pd.DataFrame([{'Support Range': k, 'Number of Motifs': v} for k, v in spectrum_bins.items()]).to_csv(os.path.join(OUTPUT_DIR, "Report11_Motif_Frequency_Spectrum.csv"), index=False)

    # Plots
    plt.style.use('dark_background')
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    for i, row in df_motifs_lib.head(5).iterrows():
        ax1.plot(flattened_ts[row['Start Minute']:row['Start Minute']+row['Window Length'], 0], label=f"{row['Motif ID']}")
    ax1.set_title("Top Discovered Morphological Local Motifs"); plt.tight_layout()
    fig1.savefig(os.path.join(OUTPUT_DIR, "Plot1_Representative_Motifs.png"), dpi=120); plt.close(fig1)
    
    log.info(f"SUCCESS: Processing complete. Output sent to: {OUTPUT_DIR}")

if __name__ == "__main__":
    execute_local_motif_discovery_pipeline()