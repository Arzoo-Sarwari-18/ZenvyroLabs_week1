"""
test_groq.py - Quick test script to verify your Groq API key works
"""

import os
import json
from dotenv import load_dotenv
from services.aiService import DebateConductor

# Load environment variables from .env file
load_dotenv()

def test_groq_connection():
    """Test the Groq API connection with a simple prompt."""
    print("=" * 60)
    print("🔍 Testing Groq API Connection")
    print("=" * 60)
    
    # First, let's check the API key
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("❌ GROQ_API_KEY not found in environment variables!")
        print("\nPlease create a .env file with:")
        print("GROQ_API_KEY=your-api-key-here")
        print("\nOr set it manually:")
        print("  Windows: set GROQ_API_KEY=your-api-key-here")
        print("  Mac/Linux: export GROQ_API_KEY='your-api-key-here'")
        return
    
    print(f"✅ API Key found (starts with: {api_key[:10]}...)")
    
    try:
        # Try with the new model name
        print("\n🔄 Initializing DebateConductor with model: llama-3.1-8b-instant")
        conductor = DebateConductor(model="llama-3.1-8b-instant")
        print("✅ DebateConductor initialized successfully!")
        
        # Simple test prompt
        print("\n📤 Sending test prompt to Groq...")
        test_response = conductor._call_groq(
            system_prompt="You are a helpful assistant.",
            user_prompt="Say 'Groq API is working perfectly!' in exactly those words, nothing else."
        )
        
        print(f"📥 Response: {test_response}")
        
        if "ERROR" not in test_response:
            print("\n✅ Groq API is working correctly!")
            print("🎉 You're ready to run the debate system!")
        else:
            print(f"\n❌ Error: {test_response}")
            print("\n💡 Troubleshooting tips:")
            print("  1. Check your API key at https://console.groq.com/keys")
            print("  2. Make sure you have credits (free tier gives you 60,000 tokens/day)")
            print("  3. Try a different model name (e.g., 'mixtral-8x7b-32768')")
            print("  4. Check your internet connection")
            
    except ValueError as e:
        print(f"\n❌ Configuration Error: {e}")
        print("\nPlease set your GROQ_API_KEY:")
        print("  Option 1: Create a .env file with GROQ_API_KEY=your-key")
        print("  Option 2: Set environment variable: export GROQ_API_KEY='your-key'")
    except Exception as e:
        print(f"\n❌ Unexpected Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("=" * 60)

def test_with_curl():
    """Alternative test using direct curl command (for debugging)"""
    print("\n🔧 Alternative: Test with curl command")
    print("Run this in a new terminal to test your API key:")
    print("""
curl -X POST "https://api.groq.com/openai/v1/chat/completions" \\
  -H "Authorization: Bearer YOUR_API_KEY_HERE" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "llama-3.1-8b-instant",
    "messages": [
      {"role": "user", "content": "Say hello"}
    ]
  }'
    """)

if __name__ == "__main__":
    test_groq_connection()
    test_with_curl()