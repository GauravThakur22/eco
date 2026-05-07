import subprocess
import time
import sys
import os

def run_services():
    print("Starting Carbon Emission Predictor Services...")

    # Start FastAPI backend
    # We use Popen to run it in the background
    backend_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    print("Started FastAPI Backend at http://127.0.0.1:8000")

    try:
        # Keep the script running to keep the processes alive
        backend_process.wait()
    except KeyboardInterrupt:
        print("\nStopping services...")
        backend_process.terminate()
        print("Services stopped.")

if __name__ == "__main__":
    run_services()
