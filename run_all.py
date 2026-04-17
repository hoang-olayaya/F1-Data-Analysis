import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*50}\n[RUNNING]: {script_name}\n{'='*50}")
    result = subprocess.run([sys.executable, script_name])
    if result.returncode != 0:
        print(f"[ERROR] Failed to run {script_name}! Stopping.")
        sys.exit(1)
    print(f"[SUCCESS]: {script_name}\n")

if __name__ == "__main__":
    scripts = [
        "phase1_phase2.py",
        "phase3_feature_engineering.py",
        "phase4_modeling.py",
        "phase5_evaluation_insights.py"
    ]
    
    for script in scripts:
        run_script(script)
        
    print("[ALL DONE] The entire pipeline executed successfully! Check the Streamlit Web UI.")