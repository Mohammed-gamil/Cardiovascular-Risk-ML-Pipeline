"""
Quick Deployment Script for Heart Disease Prediction App
Author: Noury
Date: August 23, 2025
"""

import subprocess
import sys
import time
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    packages = [
        "streamlit",
        "plotly", 
        "pyngrok"
    ]
    
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ {package} installed successfully")
        except subprocess.CalledProcessError:
            print(f"❌ Failed to install {package}")

def run_streamlit_app():
    """Run the Streamlit app"""
    print("🚀 Starting Streamlit app...")
    print("📱 Local URL: http://localhost:8501")
    print("🌐 Setting up public tunnel with ngrok...")
    
    try:
        # Start Streamlit
        process = subprocess.Popen([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port=8501",
            "--server.address=0.0.0.0"
        ])
        
        # Wait a moment for Streamlit to start
        time.sleep(3)
        
        # Instructions for ngrok
        print("\n" + "="*60)
        print("🎯 NEXT STEPS:")
        print("="*60)
        print("1. Open a new terminal/command prompt")
        print("2. Run: ngrok http 8501")
        print("3. Copy the https://[random].ngrok.io URL")
        print("4. Share the URL with users!")
        print("="*60)
        
        # Keep the app running
        print("\n🏃 App is running... Press Ctrl+C to stop")
        process.wait()
        
    except KeyboardInterrupt:
        print("\n🛑 Stopping the app...")
        process.terminate()
    except Exception as e:
        print(f"❌ Error running app: {e}")

def main():
    """Main deployment function"""
    print("🫀 Heart Disease Prediction App - Quick Deploy")
    print("Author: Noury")
    print("="*50)
    
    # Check if we're in the right directory
    if not Path("app.py").exists():
        print("❌ app.py not found!")
        print("📂 Please run this script from the 'ui' directory")
        return
    
    # Check if model files exist
    model_path = Path("../models/final_model.pkl")
    if not model_path.exists():
        print("❌ Model file not found!")
        print("📂 Please ensure models are trained and saved in ../models/")
        return
    
    choice = input("\n🤔 Install requirements? (y/n): ").lower()
    if choice == 'y':
        install_requirements()
    
    print("\n🚀 Starting deployment...")
    run_streamlit_app()

if __name__ == "__main__":
    main()