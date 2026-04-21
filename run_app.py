import subprocess
import sys
import time
import os

print("Starting Fraud Detection Background API...")
api_process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend:app", "--port", "8000"])

time.sleep(2) # Given API time to start

print("Starting Streamlit Dashboard...")
# Added --server.headless true to prevent email prompt and browser opening issues
streamlit_process = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "frontend.py", "--server.headless", "true"])

try:
    print("Both services are running. Press Ctrl+C to stop.")
    api_process.wait()
    streamlit_process.wait()
except KeyboardInterrupt:
    print("Stopping services...")
    api_process.terminate()
    streamlit_process.terminate()
    print("Services stopped.")
