#!/usr/bin/env python3
"""
Update ML_Models table to mark archived models as inactive
"""

import sqlite3
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def check_and_update_archived_models(db_path: str = "supply_chain.db"):
    """Check database and mark LSTM models as inactive"""
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    try:
        # First, check current models
        print("\n=== Current ML_Models in Database ===")
        cursor.execute("""
            SELECT model_id, model_name, model_type, model_path, is_active 
            FROM ML_Models 
            ORDER BY model_name
        """)
        rows = cursor.fetchall()
        
        for row in rows:
            model_id, model_name, model_type, model_path, is_active = row
            active_status = "[ACTIVE]" if is_active else "[INACTIVE]"
            print(f"{active_status} | ID: {model_id:3d} | {model_name:40s} | Type: {model_type:15s} | Path: {model_path}")
        
        # Check for LSTM models
        print("\n=== Checking for LSTM Models ===")
        cursor.execute("""
            SELECT model_id, model_name, model_path, is_active 
            FROM ML_Models 
            WHERE model_name LIKE '%LSTM%' OR model_type LIKE '%lstm%' OR model_path LIKE '%lstm%'
        """)
        lstm_models = cursor.fetchall()
        
        if lstm_models:
            print(f"Found {len(lstm_models)} LSTM-related model(s):")
            for model_id, model_name, model_path, is_active in lstm_models:
                print(f"  - ID: {model_id}, Name: {model_name}, Path: {model_path}, Active: {is_active}")
                
                # Mark as inactive if currently active
                if is_active:
                    print(f"    -> Marking as inactive (LSTM executor archived)")
                    cursor.execute("""
                        UPDATE ML_Models 
                        SET is_active = 0 
                        WHERE model_id = ?
                    """, (model_id,))
                    conn.commit()
                    print(f"    [OK] Updated model_id {model_id} to inactive")
        else:
            print("  No LSTM models found in database")
        
        # Check if model files exist
        print("\n=== Checking Model File Paths ===")
        cursor.execute("SELECT model_id, model_name, model_path FROM ML_Models WHERE is_active = 1")
        active_models = cursor.fetchall()
        
        missing_files = []
        for model_id, model_name, model_path in active_models:
            if model_path and not model_path.startswith('http'):
                full_path = Path(project_root) / model_path
                if not full_path.exists():
                    missing_files.append((model_id, model_name, model_path))
                    print(f"  [WARNING] Missing: {model_name} -> {model_path}")
        
        if missing_files:
            print(f"\n[WARNING] Found {len(missing_files)} model(s) with missing files")
            print("   These models should be marked as inactive or paths should be updated")
        else:
            print("  [OK] All active model files exist")
        
        # Check for models that should be archived (LSTM)
        print("\n=== Final Status ===")
        cursor.execute("SELECT COUNT(*) FROM ML_Models WHERE is_active = 1")
        active_count = cursor.fetchone()[0]
        cursor.execute("SELECT COUNT(*) FROM ML_Models WHERE is_active = 0")
        inactive_count = cursor.fetchone()[0]
        
        print(f"  Active models: {active_count}")
        print(f"  Inactive models: {inactive_count}")
        
        # Show inactive models
        if inactive_count > 0:
            print("\n=== Inactive Models ===")
            cursor.execute("""
                SELECT model_id, model_name, model_type, model_path 
                FROM ML_Models 
                WHERE is_active = 0
                ORDER BY model_name
            """)
            for row in cursor.fetchall():
                model_id, model_name, model_type, model_path = row
                print(f"  [INACTIVE] | ID: {model_id:3d} | {model_name:40s} | Type: {model_type}")
        
    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        conn.close()

if __name__ == "__main__":
    db_path = sys.argv[1] if len(sys.argv) > 1 else "supply_chain.db"
    check_and_update_archived_models(db_path)

