from flask import Flask, render_template, request, jsonify
from src.conversation_flow import StudyBuddyChatbot

app = Flask(__name__)
chatbot = StudyBuddyChatbot(intents_path="data/intents.json")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    user_message = payload.get("message", "")
    session_id = payload.get("session_id", "web_user")

    result = chatbot.generate_response(user_message, session_id=session_id)
    return jsonify(result)


@app.route("/api/reset", methods=["POST"])
def reset_session():
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id", "web_user")
    session = chatbot.get_session(session_id)
    session.reset()
    return jsonify({
        "status": "ok",
        "message": "Conversation memory cleared.",
        "active_context": session.active_context,
    })


if __name__ == "__main__":
    print("Starting StudyBuddy Web Interface on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
