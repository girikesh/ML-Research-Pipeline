import os
import numpy as np
import pandas as pd
import logging
from datetime import datetime
from sklearn.feature_selection import mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.cluster import FeatureAgglomeration
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Headless matplotlib configuration to ensure execution across environments
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
# LOGGING SETUP
# ============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
log = logging.getLogger("Phase3_Optimization_Engine")

# ============================================================================
# ENVIRONMENTAL CONFIGURATION
# ============================================================================
INPUT_FEATURE_MATRIX_PATH = r"D:\Backtest\ML\Engine_Feature_Matrix.csv"
OUTPUT_DIR = r"D:\Backtest\ML\Phase3_Outputs"

# Hyperparameters
VARIANCE_THRESHOLD = 1e-4
CORRELATION_THRESHOLD = 0.95
MI_NEIGHBORS = 3

def run_phase3_pipeline():
    log.info("Initializing Phase 3 Feature Optimization Pipeline Execution...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if not os.path.exists(INPUT_FEATURE_MATRIX_PATH):
        log.error(f"Source feature matrix missing at: {INPUT_FEATURE_MATRIX_PATH}. Run Phase 1 & 2 first.")
        return

    # Load complete dataset
    df_raw = pd.read_csv(INPUT_FEATURE_MATRIX_PATH)
    log.info(f"Loaded feature matrix: {df_raw.shape[0]} records, {df_raw.shape[1]} columns.")
    
    meta_cols = ['symbol', 'date', 'target_eod_score']
    active_features = [c for c in df_raw.columns if c not in meta_cols]
    
    X = df_raw[active_features].copy()
    y = df_raw['target_eod_score'].fillna(100.0).values
    
    # Fill any systemic infinity edge-cases safely before mathematical evaluation
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X = X.fillna(X.median())

    # ------------------------------------------------------------------------
    # STEP 1: DATA QUALITY REPORT
    # ------------------------------------------------------------------------
    log.info("Executing Step 1: Generating Data Quality Report...")
    dq_records = []
    for col in active_features:
        missing_pct = (df_raw[col].isna().sum() / len(df_raw)) * 100.0
        unique_count = df_raw[col].nunique()
        is_constant = "Yes" if unique_count <= 1 else "No"
        dq_records.append({
            "Feature": col,
            "Missing %": round(missing_pct, 4),
            "Unique Values": unique_count,
            "Constant?": is_constant
        })
    df_dq = pd.DataFrame(dq_records)
    df_dq.to_csv(os.path.join(OUTPUT_DIR, "Report1_Data_Quality.csv"), index=False)

    # ------------------------------------------------------------------------
    # STEP 2: VARIANCE FILTER
    # ------------------------------------------------------------------------
    log.info("Executing Step 2: Evaluating Numerical Feature Variance...")
    variances = X.var(ddof=0)
    low_var_features = variances[variances <= VARIANCE_THRESHOLD].index.tolist()
    
    df_var_report = pd.DataFrame({
        "Feature": variances.index,
        "Variance": variances.values,
        "Status": ["Dropped (Low Variance)" if f in low_var_features else "Passed" for f in variances.index]
    })
    df_var_report.to_csv(os.path.join(OUTPUT_DIR, "Report2_Variance_Report.csv"), index=False)
    
    X.drop(columns=low_var_features, inplace=True)
    log.info(f" -> Dropped {len(low_var_features)} low-variance feature parameters.")

    # ------------------------------------------------------------------------
    # STEP 3 & 4: CORRELATION MATRIX & HIGHLY CORRELATED REMOVAL
    # ------------------------------------------------------------------------
    log.info("Executing Step 3 & 4: Collinearity Decoupling Filter...")
    corr_matrix = X.corr(method='pearson').abs()
    corr_matrix.to_csv(os.path.join(OUTPUT_DIR, "Report3_Correlation_Matrix.csv"))
    
    # Generate Heatmap Asset
    plt.figure(figsize=(12, 10))
    plt.imshow(corr_matrix.values, cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Absolute Pearson Correlation Coefficient')
    plt.title('Feature Set Multi-Collinearity Map', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Report4_Correlation_Heatmap.png"), dpi=150)
    plt.close()
    
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    high_corr_features = [col for col in upper_tri.columns if any(upper_tri[col] > CORRELATION_THRESHOLD)]
    
    X.drop(columns=high_corr_features, inplace=True)
    log.info(f" -> Pruned {len(high_corr_features)} highly-correlated redundant parameters.")

    # ------------------------------------------------------------------------
    # STEP 5: MUTUAL INFORMATION ANALYSIS
    # ------------------------------------------------------------------------
    log.info("Executing Step 5: Calculating Target Mutual Information Profiles...")
    mi_scores = mutual_info_regression(X, y, random_state=42, n_neighbors=MI_NEIGHBORS)
    df_mi = pd.DataFrame({"Feature": X.columns, "Mutual_Information_Score": mi_scores})
    df_mi = df_mi.sort_values(by="Mutual_Information_Score", ascending=False).reset_index(drop=True)
    
    # Filter non-informative signals (MI score exactly 0)
    zero_mi_features = df_mi[df_mi['Mutual_Information_Score'] <= 0.0]['Feature'].tolist()
    X.drop(columns=zero_mi_features, inplace=True)
    log.info(f" -> Pruned {len(zero_mi_features)} features with zero mutual information signal density.")

    # ------------------------------------------------------------------------
    # STEP 6: PCA ANALYSIS DICTIONARY
    # ------------------------------------------------------------------------
    log.info("Executing Step 6: Engineering PCA Linear Structural Variance Profiles...")
    X_scaled_temp = StandardScaler().fit_transform(X)
    pca = PCA(random_state=42)
    pca.fit(X_scaled_temp)
    
    cum_variance_ratio = np.cumsum(pca.explained_variance_ratio_)
    components_95 = np.argmax(cum_variance_ratio >= 0.95) + 1
    
    df_pca = pd.DataFrame({
        "Principal_Component": [f"PC_{i+1}" for i in range(len(pca.explained_variance_ratio_))],
        "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        "Cumulative_Explained_Variance": cum_variance_ratio
    })
    df_pca.to_csv(os.path.join(OUTPUT_DIR, "Report7_PCA_Report.csv"), index=False)
    log.info(f" -> PCA Insights: {components_95} components explain 95% of total system variance framework.")

    # ------------------------------------------------------------------------
    # STEP 7: FEATURE CLUSTERING
    # ------------------------------------------------------------------------
    log.info("Executing Step 7: Structuring Dimensional Feature Clusters...")
    n_clusters_target = min(components_95, X.shape[1] - 1)
    if n_clusters_target > 1:
        agglo = FeatureAgglomeration(n_clusters=n_clusters_target)
        agglo.fit(X_scaled_temp)
        
        df_clusters = pd.DataFrame({"Feature": X.columns, "Assigned_Cluster_ID": agglo.labels_})
        df_clusters = df_clusters.sort_values(by="Assigned_Cluster_ID").reset_index(drop=True)
        df_clusters.to_csv(os.path.join(OUTPUT_DIR, "Report5_Feature_Clusters.csv"), index=False)
    else:
        log.warning("System dimensions too tightly packed to parse deep aggregation tree clusters safely.")

    # ------------------------------------------------------------------------
    # STEP 8: OUTLIER DETECTION (ISOLATION FOREST FLAG ROUTINE)
    # ------------------------------------------------------------------------
    log.info("Executing Step 8: Isolating Structural Anomalies via Forest Engine...")
    iso = IsolationForest(contamination=0.03, random_state=42, n_jobs=-1)
    outlier_flags = iso.fit_predict(X_scaled_temp)
    
    df_outliers = pd.DataFrame({
        "symbol": df_raw['symbol'],
        "date": df_raw['date'],
        "isolation_forest_anomaly_score": iso.score_samples(X_scaled_temp),
        "is_outlier_flag": [1 if flag == -1 else 0 for flag in outlier_flags]
    })
    df_outliers.to_csv(os.path.join(OUTPUT_DIR, "Report8_Outlier_Trades.csv"), index=False)
    log.info(f" -> Tagged and isolated {df_outliers['is_outlier_flag'].sum()} atypical historical records.")

    # ------------------------------------------------------------------------
    # STEP 9, 10, 11 & 12: DISTRIBUTION RANKING, DUAL MATRICES FORMATION
    # ------------------------------------------------------------------------
    log.info("Executing Steps 9 through 12: final assembly of matrices...")
    
    # Step 11: Build Final Combined Feature Signal Importance Rank Matrix
    df_mi_passed = df_mi[df_mi['Feature'].isin(X.columns)].copy().reset_index(drop=True)
    df_mi_passed['Rank'] = df_mi_passed.index + 1
    df_mi_passed.to_csv(os.path.join(OUTPUT_DIR, "Report6_Feature_Importance.csv"), index=False)

    # Reconstruct Final Outputs
    meta_df = df_raw[meta_cols].copy()
    meta_df['is_outlier'] = df_outliers['is_outlier_flag'].values
    
    # Save Version A: Unscaled Optimized Matrix (Natives for Association Mining / FP-Growth)
    df_unscaled_final = pd.concat([meta_df, X], axis=1)
    df_unscaled_final.to_csv(os.path.join(OUTPUT_DIR, "Optimized_Feature_Matrix_Unscaled.csv"), index=False)
    
    # Save Version B: Standardized Scaled Optimized Matrix (For KMeans, HDBSCAN, Distance Trees)
    X_scaled_final = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    df_scaled_final = pd.concat([meta_df, X_scaled_final], axis=1)
    df_scaled_final.to_csv(os.path.join(OUTPUT_DIR, "Optimized_Feature_Matrix_Scaled.csv"), index=False)

    log.info("=" * 95)
    log.info(f"SUCCESS: Completed Optimization Phase 3 Engine Pipeline Pipeline System.")
    log.info(f"Original Feature Framework Count: {len(active_features)} Dimension Units.")
    log.info(f"Optimized Down-Selected Framework Count: {X.shape[1]} Highly Informative Mathematical Vectors.")
    log.info(f"All 8 Analytical Reports safely deployed to: {OUTPUT_DIR}")
    log.info("=" * 95)

if __name__ == "__main__":
    run_phase3_pipeline()