"""
run.py
------
Quick start script that checks environment variables and launches the app.
"""

import os
import subprocess
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def check_groq_api_key():
    """Check if GROQ_API_KEY is set."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not found!")
        print("\nTo get your API key:")
        print("1. Go to https://console.groq.com/keys")
        print("2. Create a new API key")
        print("3. Add it to a .env file or set it as an environment variable")
        print("\nExample .env file:")
        print("GROQ_API_KEY=your-api-key-here")
        return False
    print(f"✅ GROQ_API_KEY found (starts with: {api_key[:8]}...)")
    return True

def main():
    print("=" * 60)
    print("🤖 AI Debate Chamber - Groq Edition")
    print("=" * 60)
    
    if not check_groq_api_key():
        sys.exit(1)
    
    print("\n🚀 Starting Flask server...")
    print("📱 Open http://127.0.0.1:5000 in your browser")
    print("   (Actually, open frontend/index.html to see the UI)")
    print("=" * 60)
    
    # Run the app
    subprocess.run([sys.executable, "app.py"])

if __name__ == "__main__":
    main()