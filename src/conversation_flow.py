import random
import re
import time
from typing import Dict, Any, List, Optional
from src.intent_classifier import TFIDFIntentClassifier


class ConversationSession:
    """
    Represents the state of a user's conversation (Step 1: Design Conversation Flow).
    Tracks current topic context, extracted user entities (e.g., name), and chat history.
    """

    def __init__(self, session_id: str = "default"):
        self.session_id: str = session_id
        self.user_name: Optional[str] = None
        self.active_context: str = "general"
        self.turn_count: int = 0
        self.history: List[Dict[str, Any]] = []
        self.last_intent: Optional[str] = None

    def update_state(
        self,
        user_query: str,
        intent_tag: str,
        confidence: float,
        bot_response: str,
        new_context: Optional[str] = None,
    ) -> None:
        self.turn_count += 1
        self.last_intent = intent_tag
        if new_context:
            self.active_context = new_context

        self.history.append({
            "turn": self.turn_count,
            "user": user_query,
            "intent": intent_tag,
            "confidence": confidence,
            "context": self.active_context,
            "bot": bot_response,
        })

    def reset(self) -> None:
        self.user_name = None
        self.active_context = "general"
        self.turn_count = 0
        self.history.clear()
        self.last_intent = None


class StudyBuddyChatbot:
    """
    Main Object-Oriented Chatbot Controller (Steps 1-5).
    Coordinates input preprocessing, intent classification, context management,
    and dynamic response generation.
    """

    def __init__(self, intents_path: str, confidence_threshold: float = 0.28):
        self.classifier = TFIDFIntentClassifier()
        self.classifier.load_intents(intents_path)
        self.confidence_threshold = confidence_threshold
        self.sessions: Dict[str, ConversationSession] = {}

        # Build fast lookup map for intent responses and context transitions
        self.intent_map: Dict[str, Dict[str, Any]] = {
            item["tag"]: item for item in self.classifier.intents_data
        }

    def get_session(self, session_id: str = "default") -> ConversationSession:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationSession(session_id)
        return self.sessions[session_id]

    @staticmethod
    def _extract_user_name(text: str) -> Optional[str]:
        """Extracts a user's name from introduction phrases like 'My name is Kasun'."""
        patterns = [
            r"(?:my name is|i am called|you can call me|call me)\s+([a-zA-Z]{2,20})",
            r"^(?:i'm|im|i am)\s+([a-zA-Z]{2,20})$",
        ]
        for pat in patterns:
            match = re.search(pat, text.strip(), re.IGNORECASE)
            if match:
                candidate = match.group(1).capitalize()
                # Avoid mistaking common adjectives/states for a name
                ignored = {"Fine", "Good", "Great", "Leaving", "Here", "New", "Confused", "Ready", "Student"}
                if candidate not in ignored:
                    return candidate
        return None

    def generate_response(self, user_input: str, session_id: str = "default") -> Dict[str, Any]:
        """
        Executes the full 5-step chatbot workflow and returns the response along
        with diagnostic NLP metadata.
        """
        start_time = time.perf_counter()
        session = self.get_session(session_id)

        cleaned_raw = user_input.strip()
        if not cleaned_raw:
            return {
                "reply": "It looks like you sent an empty message. Feel free to ask me a question!",
                "intent": "empty_input",
                "confidence": 0.0,
                "active_context": session.active_context,
                "user_name": session.user_name,
                "latency_ms": 0.1,
                "top_predictions": [],
                "preprocessing": {},
            }

        # Check if user is introducing their name
        extracted_name = self._extract_user_name(cleaned_raw)
        if extracted_name:
            session.user_name = extracted_name

        # Step 2 & Step 4: Preprocess and Classify Intent
        prediction = self.classifier.predict(
            cleaned_raw,
            active_context=session.active_context,
            use_enhancements=True,
        )

        intent_tag = prediction["intent"]
        confidence = prediction["confidence"]

        # If a name was explicitly extracted on a short intro, route to introduce_name
        if extracted_name and confidence < 0.55:
            intent_tag = "introduce_name"
            confidence = 0.92

        # Step 3: Generate Appropriate Response (with fallback handling)
        if confidence < self.confidence_threshold or intent_tag == "fallback":
            intent_tag = "fallback"
            reply = self._build_fallback_response(session)
            new_context = session.active_context
        else:
            intent_obj = self.intent_map[intent_tag]
            responses = intent_obj.get("responses", ["I understand."])
            reply = random.choice(responses)
            new_context = intent_obj.get("context_set", session.active_context)

            # Personalize template placeholders
            display_name = session.user_name or "friend"
            reply = reply.replace("{user_name}", display_name)

        # Update Conversation Flow State (Step 1)
        session.update_state(
            user_query=cleaned_raw,
            intent_tag=intent_tag,
            confidence=confidence,
            bot_response=reply,
            new_context=new_context,
        )

        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "reply": reply,
            "intent": intent_tag,
            "confidence": confidence,
            "matched_pattern": prediction.get("matched_pattern"),
            "active_context": session.active_context,
            "user_name": session.user_name,
            "turn_count": session.turn_count,
            "latency_ms": latency_ms,
            "top_predictions": prediction.get("top_predictions", []),
            "preprocessing": prediction.get("preprocessing", {}),
        }

    @staticmethod
    def _build_fallback_response(session: ConversationSession) -> str:
        """Provides helpful context-aware suggestions when query confidence is low."""
        name_prefix = f"{session.user_name}, " if session.user_name else ""
        return (
            f"Sorry {name_prefix}I didn't quite catch that with high confidence. "
            "I specialize in Python, OOP, NLP fundamentals (Tokenization, Stemming, TF-IDF), "
            "and Machine Learning concepts. Try asking 'What is TF-IDF?' or 'Explain OOP'."
        )
