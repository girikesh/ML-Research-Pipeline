import numpy as np
import pandas as pd

def run_leave_one_out_validation(df_master):
    print("=== STARTING PHASE 10 ARCHITECTURAL VALIDATION ===")
    
    # Extract 10 target validation trades
    np.random.seed(42) # Set seed purely for deterministic test split selection
    target_trade_ids = np.random.choice(df_master['Trade_ID'].unique(), size=10, replace=False)
    
    reference_library = df_master[~df_master['Trade_ID'].isin(target_trade_ids)].copy()
    validation_set = df_master[df_master['Trade_ID'].isin(target_trade_ids)].copy()
    
    print(f"Reference Library Size: {len(reference_library)} trades.")
    print(f"Validation Target Size: {len(validation_set)} trades.")
    
    match_successes = 0
    
    for _, target_trade in validation_set.iterrows():
        # Compute exact similarity score against the remaining library
        # (Using the existing Phase 10 Hybrid Distance Logic: Numerical Euclidean + Categorical Hamming)
        similarities = []
        for _, ref_trade in reference_library.iterrows():
            sim = calculate_phase10_similarity(target_trade, ref_trade)
            similarities.append((ref_trade['Trade_ID'], sim))
            
        # Sort by highest similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_neighbor_id, top_score = similarities[0]
        
        # Verify if the closest match shares historical properties (i.e. high structural alignment)
        if top_score >= 0.75:  # Evaluation threshold for true organic similarity
            match_successes += 1
            print(f"  [PASSED] Target {target_trade['Trade_ID']} matches closest with {top_neighbor_id} (Score: {top_score:.4f})")
        else:
            print(f"  [FAILED] Target {target_trade['Trade_ID']} failed to find a close match. Top score: {top_score:.4f}")
            
    print(f"=== SELF-TEST RESULTS: {match_successes}/10 TARGETS RETRIEVED WITH HIGH SIMILARITY ===")
    return match_successes == 10