"""Alternative entry point — launches the Streamlit app."""
import subprocess, sys

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
