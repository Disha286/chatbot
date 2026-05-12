"""
server.py  —  Flask API wrapper for the chatbot
Run: python server.py
Then open chatbot.html in your browser (or via a local server).
"""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import SystemMessage, UserMessage, AssistantMessage
from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)  # allows chatbot.html (file://) to call this API

endpoint = "https://models.github.ai/inference"
model    = "deepseek/DeepSeek-V3-0324"
token    = os.environ["GITHUB_TOKEN"]

client = ChatCompletionsClient(
    endpoint=endpoint,
    credential=AzureKeyCredential(token),
)

# In-memory conversation history (resets on server restart)
conversation_history = []

SYSTEM_PROMPT = (
    "You are a helpful, friendly, and knowledgeable AI assistant powered by DeepSeek V3. "
    "Be concise, clear, and engaging. Format your answers with line breaks where appropriate."
)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Build messages list with proper history
    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    # Include last 10 turns (user + assistant pairs)
    for turn in conversation_history[-10:]:
        messages.append(UserMessage(content=turn["user"]))
        messages.append(AssistantMessage(content=turn["bot"]))

    messages.append(UserMessage(content=user_message))

    try:
        response = client.complete(
            messages=messages,
            temperature=0.8,
            top_p=0.1,
            max_tokens=2048,
            model=model,
        )
        reply = response.choices[0].message.content

        # Save to history
        conversation_history.append({"user": user_message, "bot": reply})

        return jsonify({"reply": reply})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/clear", methods=["POST"])
def clear_history():
    conversation_history.clear()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    print("🤖 Chatbot server running at http://localhost:5000")
    app.run(debug=True, port=5000)