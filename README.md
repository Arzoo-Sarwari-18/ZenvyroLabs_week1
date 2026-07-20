# 🤖 Autonomous AI Debate Chamber

An intelligent AI debate platform where two autonomous AI agents debate a user-defined topic while maintaining contextual memory. After the debate concludes, a Machine Learning model evaluates both agents using extracted linguistic features and predicts the winner using a trained **RandomForestRegressor**.

> **Developed as part of a Machine Learning Engineering Project**

---

# 📖 Overview

The **Autonomous AI Debate Chamber** demonstrates the integration of **Generative AI** and **Machine Learning** into a single application.

The system consists of two AI agents:

- **Agent A (Advocate)** – Defends the given topic.
- **Agent B (Challenger)** – Opposes the topic.

Both agents remember previous debate turns, enabling logical rebuttals instead of isolated responses.

Once the debate is completed, a Machine Learning regression model evaluates the quality of each agent's responses and predicts the winner.

---

# ✨ Features

- 🤖 Two Autonomous AI Debate Agents
- 🧠 Context Memory Between Debate Turns
- 💬 Dynamic Topic Generation
- ⚡ Groq LLM Integration
- 📊 Machine Learning Judge
- 🌲 RandomForestRegressor Evaluation
- 📈 Automatic Feature Extraction
- 🌐 Interactive Web Interface
- 🔄 REST API Architecture
- 🎯 Real-Time Debate Scoring

---

# 🏗️ Project Architecture

```
                   User
                     │
                     ▼
           Frontend (HTML/CSS/JS)
                     │
                     ▼
              Flask REST API
                     │
      ┌──────────────┴──────────────┐
      │                             │
      ▼                             ▼
 AI Debate Service            ML Judge Service
      │                             │
      ▼                             ▼
  Groq API                  RandomForestRegressor
      │                             │
      └──────────────┬──────────────┘
                     ▼
               Final Verdict
```

---

# 🛠 Tech Stack

## Backend

- Python
- Flask
- Flask-CORS

## AI

- Groq API
- Llama 3.1 8B Instant

## Machine Learning

- Scikit-Learn
- RandomForestRegressor
- Pandas
- NumPy

## Frontend

- HTML
- CSS
- JavaScript

---

# 📂 Project Structure

```
aiDebateChamber
│
├── app.py
├── run.py
├── requirements.txt
├── test_groq.py
├── historical_debates.csv
├── generate_dataset.py
├── .env.example
│
├── frontend
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── demo.html
│   ├── demo.js
│   └── demo.css
│
├── services
│   ├── aiService.py
│   └── mlJudge.py
│
└── README.md
```

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/aiDebateChamber.git

cd aiDebateChamber
```

---

## 2. Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 Groq API Setup

Create a `.env` file.

```
GROQ_API_KEY=YOUR_GROQ_API_KEY
```

Get your free API key from

https://console.groq.com/keys

---

# 📊 Generate Training Dataset

Run

```bash
python generate_dataset.py
```

This creates

```
historical_debates.csv
```

---

# 🤖 Test Groq API

Run

```bash
python test_groq.py
```

Expected output

```
Groq API is working correctly!
You're ready to run the debate system!
```

---

# 🚀 Run the Application

Start Flask

```bash
python run.py
```

or

```bash
python app.py
```

Expected output

```
Server running on:

http://127.0.0.1:5000
```

---

# 🌐 Open the Frontend

Open

```
frontend/index.html
```

Enter any debate topic and begin the debate.

---

# 🧠 AI Debate Workflow

```
User enters topic
        │
        ▼
Agent A generates argument
        │
        ▼
Memory Updated
        │
        ▼
Agent B generates rebuttal
        │
        ▼
Memory Updated
        │
        ▼
Repeat for N Rounds
        │
        ▼
Machine Learning Judge
        │
        ▼
Winner Prediction
```

---

# 🧮 Machine Learning Judge

The Machine Learning Judge is implemented using

```
RandomForestRegressor
```

The model is trained on historical debate data and predicts a persuasiveness score between **1 and 10**.

---

## Extracted Features

The regression model evaluates each debate using features such as:

- Total Word Count
- Average Sentence Length
- Vocabulary Richness
- Complexity Score
- Argument Length
- Readability Metrics

These numerical features are fed into the trained regression model.

---

# 📊 Machine Learning Pipeline

```
Debate Text
      │
      ▼
Feature Extraction
      │
      ▼
Feature Vector
      │
      ▼
RandomForestRegressor
      │
      ▼
Predicted Score
      │
      ▼
Winner
```

---

# 🌟 API Endpoints

## Start Debate

```
POST /api/debate/start
```

---

## Continue Debate

```
POST /api/debate/next-turn
```

---

## Train ML Judge

```
POST /api/machine-learning/train
```

---

## Evaluate Debate

```
POST /api/machine-learning/evaluate
```

---

# 📈 Example Debate Flow

Topic

```
Should Artificial Intelligence Replace Human Jobs?
```

Round 1

```
Agent A:
AI creates new employment opportunities.

Agent B:
AI automates existing professions faster than new jobs are created.
```

...

Final Output

```
Machine Learning Verdict

Advocate Score: 8.7

Challenger Score: 7.9

Winner:
Agent A
```

---

# 📷 Demo

The project includes:

- Live Debate Interface
- Real-time Debate Generation
- AI Context Memory
- ML Judge Overlay
- Automatic Winner Prediction

---

# 📚 Learning Outcomes

This project demonstrates practical experience with:

- Generative AI
- Prompt Engineering
- LLM API Integration
- Flask REST APIs
- Context Memory
- Machine Learning
- Regression Models
- Feature Engineering
- Full Stack AI Applications

---

# 🔮 Future Improvements

- Multi-Agent Debate
- Debate Analytics Dashboard
- Semantic Similarity Scoring
- BERT Embeddings
- Sentiment Analysis
- Speech-to-Text Debate
- Text-to-Speech Responses
- Docker Deployment
- User Authentication
- Database Integration
- Multiple LLM Provider Support (Groq, Ollama, OpenAI, LM Studio)

---

# 👨‍💻 Author

**Arzoo Sarwari**

Bachelor of Artificial Intelligence

SZABIST University Islamabad

---

# 🙏 Acknowledgements

Special thanks to **Zenvyro Labs** for providing this Machine Learning Engineering challenge, which offered valuable hands-on experience in integrating Generative AI with Machine Learning.

---

# 📄 License

This project was developed for educational and learning purposes as part of a Machine Learning Engineering assignment.