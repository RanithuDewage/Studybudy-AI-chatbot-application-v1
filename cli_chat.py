from src.conversation_flow import StudyBuddyChatbot


def run_cli_chat() -> None:
    bot = StudyBuddyChatbot(intents_path="data/intents.json")
    session_id = "cli_user"
    show_debug = True

    print("=" * 68)
    print("  StudyBuddy - Intelligent AI & NLP Chatbothi")
    print("  Commands: '/debug' to toggle NLP trace | '/reset' | 'exit' to quit")
    print("=" * 68)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStudyBuddy: Goodbye! Keep learning and coding.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            result = bot.generate_response(user_input, session_id=session_id)
            print(f"StudyBuddy: {result['reply']}")
            break

        if user_input.lower() == "/debug":
            show_debug = not show_debug
            state_str = "ENABLED" if show_debug else "DISABLED"
            print(f"[System] Live NLP pipeline trace is now {state_str}.")
            continue

        if user_input.lower() == "/reset":
            bot.get_session(session_id).reset()
            print("[System] Conversation state and memory have been reset.")
            continue

        result = bot.generate_response(user_input, session_id=session_id)
        print(f"StudyBuddy: {result['reply']}")

        if show_debug and result.get("preprocessing"):
            prep = result["preprocessing"]
            print("-" * 68)
            print(
                f"  [NLP Trace] Tokens: {prep.get('corrected_tokens', [])} "
                f"-> Stems: {prep.get('stemmed_tokens', [])}"
            )
            print(
                f"  [Classifier] Intent: '{result['intent']}' "
                f"(Confidence: {result['confidence']:.2f}) | "
                f"Context: '{result['active_context']}' | "
                f"Time: {result['latency_ms']} ms"
            )
            print("-" * 68)


if __name__ == "__main__":
    run_cli_chat()
