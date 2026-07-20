import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from services.aiService import DebateConductor
from services.mlJudge import DebateRegressionJudge

app = Flask(__name__)
CORS(app) 

# System Modules
# Initialize with Groq - you can change the model here
# Available models: "llama3-70b-8192", "llama3-8b-8192", 
# "mixtral-8x7b-32768", "gemma2-9b-it"
conductor = DebateConductor(
    model="llama-3.1-8b-instant",
)
ml_judge = DebateRegressionJudge()

DATASET_PATH = os.path.join(os.path.dirname(__file__), "historical_debates.csv")


@app.route('/api/debate/start', methods=['POST'])
def start_debate():
    """Initializes the debate and immediately generates Agent A's opening statement."""
    data = request.json or {}
    topic = data.get('topic')
    if not topic:
        return jsonify({"error": "A 'topic' field is required."}), 400

    conductor.reset(topic)
    opening_statement = conductor.generate_agent_a_response(topic)

    return jsonify({
        "status": "active",
        "topic": topic,
        "agent": "A",
        "message": opening_statement,
    })


@app.route('/api/debate/next-turn', methods=['POST'])
def next_turn():
    """Triggers the next LLM agent to generate via Groq API, using debate memory."""
    data = request.json or {}
    topic = data.get('topic') or getattr(conductor, "topic", None)
    last_speaker = data.get('last_speaker')

    if not topic:
        return jsonify({"error": "No active debate. Call /api/debate/start first."}), 400

    # Whoever did NOT speak last goes next.
    next_agent = "B" if last_speaker == "A" else "A"

    if next_agent == "A":
        message = conductor.generate_agent_a_response(topic)
    else:
        message = conductor.generate_agent_b_response(topic)

    return jsonify({
        "agent": next_agent,
        "message": message,
        "round": len(conductor.debate_history),
    })


@app.route('/api/machine-learning/train', methods=['POST'])
def trigger_training():
    """Triggers the SciKit-Learn Regression Model Training Loop."""
    try:
        accuracy_metrics = ml_judge.train_model(DATASET_PATH)
        return jsonify({"status": "Training Completed", "metrics": accuracy_metrics})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/machine-learning/evaluate', methods=['POST'])
def evaluate_debate():
    """Uses the trained ML model to score both sides and crown a winner."""
    data = request.json or {}
    advocate_text = data.get('advocate_text', '')
    challenger_text = data.get('challenger_text', '')

    if not ml_judge.is_trained:
        # Auto-train on first use so the judge always works even if the
        # frontend forgot to call /train explicitly.
        ml_judge.train_model(DATASET_PATH)

    advocate_score = ml_judge.predict_score(advocate_text)
    challenger_score = ml_judge.predict_score(challenger_text)

    if advocate_score > challenger_score:
        winner = "Advocate (Agent A)"
    elif challenger_score > advocate_score:
        winner = "Challenger (Agent B)"
    else:
        winner = "Draw"

    return jsonify({
        "winner": winner,
        "advocate_score": advocate_score,
        "challenger_score": challenger_score,
    })


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 AI Debate Chamber - Groq Edition")
    print("=" * 60)
    print("🔑 Using Groq API for LLM generation")
    print("📋 Free tier: 30 requests/minute, 60,000 tokens/day")
    print("💡 Get your API key at: https://console.groq.com/keys")
    print("=" * 60)
    
    # Check if API key is set
    if not os.environ.get("GROQ_API_KEY"):
        print("⚠️  WARNING: GROQ_API_KEY environment variable not set!")
        print("   Set it with: export GROQ_API_KEY='your-key-here'")
        print("   Or pass it in the DebateConductor constructor.")
        print("=" * 60)
    
    # Pre-train the ML judge on boot so the first /evaluate call is fast.
    try:
        ml_judge.train_model(DATASET_PATH)
        print("✅ ML Judge pre-trained successfully!")
    except Exception as exc:
        print(f"⚠️  Could not pre-train ML judge on boot: {exc}")
    
    print("\n🌐 Server running on http://127.0.0.1:5000")
    print("📱 Open frontend/index.html in your browser to start debating!")
    print("=" * 60)
    
    app.run(debug=True, port=5000)