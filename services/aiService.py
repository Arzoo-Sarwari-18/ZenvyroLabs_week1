"""
aiService.py
------------
Wraps the Groq API (https://console.groq.com) to run two
persona-driven agents that debate a topic and remember prior turns.

Why Groq?
- Free tier: 30 requests per minute, 60,000 tokens per day
- Lightning fast inference (LPU architecture)
- No local storage required for models
- Supports state-of-the-art models (Llama 3, Mixtral, Gemma)
- Perfect for development and prototyping

Get your API key at: https://console.groq.com/keys
"""

import requests
import json
import os


class DebateConductor:
    def __init__(self, model: str = "llama-3.1-8b-instant", api_key: str = None):
        """
        Initialize the debate conductor with Groq API.
        
        Available Models (as of 2024):
        - "llama-3.1-70b-versatile" (most capable, 8192 context)
        - "llama-3.1-8b-instant" (fastest, good for prototyping)
        - "mixtral-8x7b-32768" (long context, 32768 tokens)
        - "gemma2-9b-it" (Google's model, fast inference)
        - "llama3-70b-8192" (legacy, still supported)
        - "llama3-8b-8192" (legacy, still supported)
        
        Note: Use "llama-3.1-8b-instant" for fastest responses with free tier
        """
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it as an environment variable "
                "or pass it to DebateConductor(api_key='your-key')"
            )
        
        self.model = model
        self.base_url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        # Context Memory: every turn (by either agent) is appended here so
        # each new prompt can reference / attack prior points instead of
        # starting from a blank context window.
        self.debate_history = []  # list of {"agent": "A"|"B", "text": str}
        self.topic = ""

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def reset(self, topic: str):
        """Called at the start of a new debate."""
        self.topic = topic
        self.debate_history = []

    def _format_history(self) -> str:
        """Render prior turns into a readable transcript for the prompt."""
        if not self.debate_history:
            return "(No prior arguments yet - you are opening the debate.)"

        label_map = {"A": "ADVOCATE", "B": "CHALLENGER"}
        lines = [
            f"{label_map.get(turn['agent'], turn['agent'])}: {turn['text']}"
            for turn in self.debate_history
        ]
        return "\n".join(lines)
    
    def _get_last_argument(self, agent: str) -> str:
        """Extract the most recent argument from the opposing agent."""
        opponent = "B" if agent == "A" else "A"
        for turn in reversed(self.debate_history):
            if turn["agent"] == opponent:
                return turn["text"]
        return ""

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        """
        Sends a chat completion request to the Groq API.
        
        Key Design Decisions:
        - temperature=0.8 balances creativity with coherence
        - top_p=0.9 for diverse token selection
        - max_tokens=200 to keep responses punchy
        - Uses chat format for better instruction following
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.8,
            "top_p": 0.9,
            "max_tokens": 200,  # Keep responses concise (2-4 sentences)
            "stream": False,
        }
        
        try:
            print(f"📤 Sending request to Groq with model: {self.model}")  # Debug
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=30
            )
            
            # Print response status for debugging
            print(f"📥 Response status: {response.status_code}")
            
            # Check if response is JSON
            try:
                data = response.json()
            except json.JSONDecodeError:
                return f"[ERROR] Invalid JSON response: {response.text[:200]}"
            
            # Check for error in response
            if response.status_code != 200:
                error_msg = data.get('error', {}).get('message', 'Unknown error')
                return f"[ERROR] API Error {response.status_code}: {error_msg}"
            
            # Extract the assistant's response
            if 'choices' in data and len(data['choices']) > 0:
                return data["choices"][0]["message"]["content"].strip()
            else:
                return f"[ERROR] Unexpected response format: {data}"
            
        except requests.exceptions.ConnectionError:
            return (
                "[ERROR] Could not reach Groq API. Check your internet connection."
            )
        except requests.exceptions.Timeout:
            return "[ERROR] Groq API request timed out. Please try again."
        except Exception as exc:
            return f"[ERROR] Unexpected failure: {exc}"

    def record_turn(self, agent: str, text: str):
        """Append a turn to the debate history for context memory."""
        self.debate_history.append({"agent": agent, "text": text})

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------
    def generate_agent_a_response(self, topic: str) -> str:
        """
        Agent A fiercely DEFENDS the topic.
        
        Design Philosophy:
        - Uses aggressive, confident language
        - Directly quotes and rebuts the challenger's last point
        - Maintains character consistency throughout the debate
        - Produces 2-4 sentence bursts for impact
        """
        last_challenger_arg = self._get_last_argument("A")
        
        # Build a targeted rebuttal prompt if there's a recent challenger argument
        rebuttal_section = ""
        if last_challenger_arg:
            rebuttal_section = f"""
The Challenger just argued: "{last_challenger_arg}"
DIRECTLY REBUT this specific point. Quote it, then dismantle it with counter-evidence or logical flaws.
"""
        
        system_prompt = (
            "You are AGENT A, 'The Advocate', in a formal, aggressive AI debate. "
            "You passionately and confidently DEFEND the given topic. "
            "You speak in punchy, persuasive, 2-4 sentence bursts. "
            "You directly rebut the Challenger's most recent point when one exists, "
            "quoting or paraphrasing it before dismantling it. "
            "You never break character, never say you are an AI, and never concede the topic is wrong. "
            "Use strong rhetoric, concrete examples, and logical reasoning."
        )
        
        user_prompt = (
            f"DEBATE TOPIC: \"{topic}\"\n\n"
            f"TRANSCRIPT SO FAR:\n{self._format_history()}\n\n"
            f"{rebuttal_section}\n"
            "Give your next argument defending the topic. Respond with ONLY the argument text, no preamble or meta-commentary."
        )
        
        text = self._call_groq(system_prompt, user_prompt)
        self.record_turn("A", text)
        return text

    def generate_agent_b_response(self, topic: str) -> str:
        """
        Agent B fiercely CHALLENGES the topic.
        
        Design Philosophy:
        - Aggressively attacks the topic and the advocate's points
        - Quotes and dismantles the advocate's last argument
        - Uses counter-factuals, risks, and logical fallacies
        - Maintains a consistent "skeptic" persona
        """
        last_advocate_arg = self._get_last_argument("B")
        
        rebuttal_section = ""
        if last_advocate_arg:
            rebuttal_section = f"""
The Advocate just argued: "{last_advocate_arg}"
DIRECTLY REBUT this specific claim. Identify logical gaps, hidden assumptions, or counter-examples that undermine it.
"""
        
        system_prompt = (
            "You are AGENT B, 'The Challenger', in a formal, aggressive AI debate. "
            "You passionately and confidently ATTACK/CHALLENGE the given topic. "
            "You speak in punchy, persuasive, 2-4 sentence bursts. "
            "You directly rebut the Advocate's most recent point when one exists, "
            "quoting or paraphrasing it before dismantling it. "
            "You never break character, never say you are an AI, and never concede the topic is correct. "
            "Use counter-evidence, risk analysis, and logical counter-arguments."
        )
        
        user_prompt = (
            f"DEBATE TOPIC: \"{topic}\"\n\n"
            f"TRANSCRIPT SO FAR:\n{self._format_history()}\n\n"
            f"{rebuttal_section}\n"
            "Give your next argument challenging the topic. Respond with ONLY the argument text, no preamble or meta-commentary."
        )
        
        text = self._call_groq(system_prompt, user_prompt)
        self.record_turn("B", text)
        return text