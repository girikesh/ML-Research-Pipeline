import os
import pandas as pd
import numpy as np

# Configurations pointing to Phase 10 outputs
OUTPUT_DIR = r"D:\Backtest\ML\Phase10_Outputs"
SIM_DB_PATH = os.path.join(OUTPUT_DIR, "Report1_Master_Similarity_Database.csv")
NEIGHBOR_DB_PATH = os.path.join(OUTPUT_DIR, "Report3_Historical_Nearest_Neighbors.csv")

def run_production_validation_audit():
    print("========================================================================")
    print("RUNNING FINAL PHASE 10 SYSTEM VALIDATION AUDIT")
    print("========================================================================\n")
    
    if not os.path.exists(SIM_DB_PATH) or not os.path.exists(NEIGHBOR_DB_PATH):
        raise FileNotFoundError("Required Phase 10 output reports are missing. Run Phase 10 script first.")
        
    df_sim = pd.read_csv(SIM_DB_PATH)
    df_neigh = pd.read_csv(NEIGHBOR_DB_PATH)
    
    # Map out target performance metrics from neighbor profiles back to the source trades
    neigh_perf = df_neigh.groupby('Source_Trade_ID').agg(
        Win_Rate_Pct=('Outcome', lambda x: (np.sum(x == 'WINNER') / len(x)) * 100.0),
        Avg_RR=('Max_RR', 'mean'),
        Avg_Drawdown=('Drawdown', 'mean')
    ).reset_index().rename(columns={'Source_Trade_ID': 'Trade_ID'})
    
    df_audit = pd.merge(df_sim, neigh_perf, on='Trade_ID')
    
    # ------------------------------------------------------------------------
    # AUDIT 1: SIMILARITY CALIBRATION VALIDATION
    # ------------------------------------------------------------------------
    print("--- AUDIT 1: CROSS-SECTIONAL SIMILARITY CALIBRATION ---")
    sim_bins = [0, 40, 60, 75, 100]
    sim_labels = ['Weak (<40%)', 'Medium (40-60%)', 'Strong (60-75%)', 'Exceptional (>75%)']
    df_audit['Sim_Bucket'] = pd.cut(df_audit['Global_Similarity_Score'], bins=sim_bins, labels=sim_labels)
    
    audit_sim = df_audit.groupby('Sim_Bucket', observed=False).agg(
        Trade_Count=('Trade_ID', 'count'),
        Observed_Win_Rate=('Win_Rate_Pct', 'mean'),
        Expected_Avg_RR=('Avg_RR', 'mean'),
        Expected_Drawdown=('Avg_Drawdown', 'mean')
    ).round(2)
    print(audit_sim.to_string())
    print("\nVerification Condition: Strong/Exceptional must outperform Weak buckets.\n")
    
    # ------------------------------------------------------------------------
    # AUDIT 2: CONFIDENCE CALIBRATION VALIDATION
    # ------------------------------------------------------------------------
    print("--- AUDIT 2: 5-PILLAR CONFIDENCE VALIDATION ---")
    conf_bins = [0, 50, 70, 85, 100]
    conf_labels = ['Low Conf (<50%)', 'Moderate (50-70%)', 'High Conf (70-85%)', 'Institutional (>85%)']
    df_audit['Conf_Bucket'] = pd.cut(df_audit['Institutional_Confidence'], bins=conf_bins, labels=conf_labels)
    
    audit_conf = df_audit.groupby('Conf_Bucket', observed=False).agg(
        Trade_Count=('Trade_ID', 'count'),
        Observed_Win_Rate=('Win_Rate_Pct', 'mean'),
        Expected_Avg_RR=('Avg_RR', 'mean'),
        Expected_Drawdown=('Avg_Drawdown', 'mean')
    ).round(2)
    print(audit_conf.to_string())
    print("\nVerification Condition: Higher Confidence must yield structurally stable Risk/Reward profiles.\n")
    
    # ------------------------------------------------------------------------
    # AUDIT 3: BEHAVIORAL REGIME OUTCOME MATRIX
    # ------------------------------------------------------------------------
    print("--- AUDIT 3: BEHAVIORAL REGIME REGISTRATION MATRIX ---")
    audit_behavior = df_audit.groupby('Assigned_Behavior', observed=False).agg(
        Trade_Count=('Trade_ID', 'count'),
        Win_Rate_Pct=('Win_Rate_Pct', 'mean'),
        Avg_RR=('Avg_RR', 'mean'),
        Avg_Drawdown=('Avg_Drawdown', 'mean')
    ).round(2)
    print(audit_behavior.to_string())
    
    # Save results to disk
    audit_sim.to_csv(os.path.join(OUTPUT_DIR, "Validation_Audit_Similarity.csv"))
    audit_conf.to_csv(os.path.join(OUTPUT_DIR, "Validation_Audit_Confidence.csv"))
    audit_behavior.to_csv(os.path.join(OUTPUT_DIR, "Validation_Audit_Regimes.csv"))
    print(f"\nSUCCESS: Validation matrices compiled and saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    run_production_validation_audit()