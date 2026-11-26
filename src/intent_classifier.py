import json
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from src.preprocessor import NLPPreprocessor


class TFIDFIntentClassifier:
    """
    Implements Step 4 (Basic NLP Techniques) & Step 5 (Performance Enhancement).
    Builds a custom TF-IDF matrix using NumPy and computes Cosine Similarity
    combined with Jaccard token overlap to classify user intents accurately.
    """

    def __init__(self, preprocessor: Optional[NLPPreprocessor] = None):
        self.preprocessor = preprocessor or NLPPreprocessor()
        self.intents_data: List[Dict[str, Any]] = []
        self.pattern_records: List[Dict[str, Any]] = []
        self.feature_to_idx: Dict[str, int] = {}
        self.idf_vector: Optional[np.ndarray] = None
        self.tfidf_matrix: Optional[np.ndarray] = None

    def load_intents(self, filepath: str) -> None:
        """Loads intent definitions from JSON and trains the TF-IDF representation."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.intents_data = data.get("intents", [])
        self._fit()

    def _fit(self) -> None:
        """
        Extracts vocabulary, computes Smooth Inverse Document Frequency (IDF),
        and builds L2-normalized TF-IDF vectors for every pattern.
        """
        all_raw_patterns = []
        for intent in self.intents_data:
            for pattern in intent.get("patterns", []):
                all_raw_patterns.append(pattern)

        # Fit spell-check vocabulary on raw training patterns
        self.preprocessor.fit_vocabulary(all_raw_patterns)

        self.pattern_records = []
        feature_set = set()

        for intent in self.intents_data:
            tag = intent["tag"]
            context_filter = intent.get("context_filter", None)
            for pattern in intent.get("patterns", []):
                processed = self.preprocessor.extract_features(
                    pattern, apply_spellcheck=False, include_bigrams=True
                )
                features = processed["features"]
                stemmed = set(processed["stemmed_tokens"])
                self.pattern_records.append({
                    "tag": tag,
                    "pattern": pattern,
                    "features": features,
                    "stemmed_set": stemmed,
                    "context_filter": context_filter,
                })
                for feat in features:
                    feature_set.add(feat)

        # Sort vocabulary for deterministic feature indexing
        sorted_features = sorted(list(feature_set))
        self.feature_to_idx = {feat: idx for idx, feat in enumerate(sorted_features)}

        num_docs = len(self.pattern_records)
        vocab_size = len(sorted_features)

        if num_docs == 0 or vocab_size == 0:
            self.idf_vector = np.zeros(0)
            self.tfidf_matrix = np.zeros((0, 0))
            return

        # Compute Document Frequency (DF) for each feature
        df = np.zeros(vocab_size, dtype=np.float64)
        tf_matrix = np.zeros((num_docs, vocab_size), dtype=np.float64)

        for doc_idx, record in enumerate(self.pattern_records):
            feats = record["features"]
            if not feats:
                continue
            unique_in_doc = set()
            for feat in feats:
                f_idx = self.feature_to_idx[feat]
                tf_matrix[doc_idx, f_idx] += 1.0
                unique_in_doc.add(f_idx)
            for f_idx in unique_in_doc:
                df[f_idx] += 1.0

        # Sublinear TF scaling: 1 + log(tf) if tf > 0
        nonzero_mask = tf_matrix > 0
        tf_matrix[nonzero_mask] = 1.0 + np.log(tf_matrix[nonzero_mask])

        # Smooth IDF formula: log((1 + N) / (1 + df)) + 1
        self.idf_vector = np.log((1.0 + num_docs) / (1.0 + df)) + 1.0

        # Multiply TF by IDF and apply L2 row normalization
        raw_tfidf = tf_matrix * self.idf_vector
        norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf_matrix = raw_tfidf / norms

    def _vectorize_query(self, features: List[str]) -> np.ndarray:
        """Converts preprocessed query features into a normalized TF-IDF vector."""
        vocab_size = len(self.feature_to_idx)
        vec = np.zeros(vocab_size, dtype=np.float64)

        for feat in features:
            if feat in self.feature_to_idx:
                idx = self.feature_to_idx[feat]
                vec[idx] += 1.0

        nonzero = vec > 0
        if not np.any(nonzero):
            return vec

        vec[nonzero] = (1.0 + np.log(vec[nonzero])) * self.idf_vector[nonzero]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def predict(
        self,
        user_input: str,
        active_context: Optional[str] = None,
        use_enhancements: bool = True,
    ) -> Dict[str, Any]:
        """
        Classifies user input into the best matching intent.
        When `use_enhancements=True` (Step 5), enables spelling correction,
        bigram features, hybrid Jaccard overlap weighting, and context boosting.
        """
        processed = self.preprocessor.extract_features(
            user_input,
            apply_spellcheck=use_enhancements,
            include_bigrams=use_enhancements,
        )

        query_features = processed["features"]
        query_stemmed_set = set(processed["stemmed_tokens"])

        if not query_features or self.tfidf_matrix is None or len(self.pattern_records) == 0:
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "matched_pattern": None,
                "top_predictions": [],
                "preprocessing": processed,
            }

        query_vec = self._vectorize_query(query_features)
        # Cosine similarity is simply the dot product of L2-normalized vectors
        cosine_scores = np.dot(self.tfidf_matrix, query_vec)

        intent_best_scores: Dict[str, Tuple[float, str]] = {}

        for idx, record in enumerate(self.pattern_records):
            tag = record["tag"]
            req_context = record["context_filter"]

            # Skip context-locked intents if user is not currently in that context
            if req_context and req_context != active_context:
                continue

            cos_sim = float(cosine_scores[idx])

            # Hybrid overlap score (Step 5 enhancement) helps short 1-2 word queries
            overlap_score = 0.0
            if use_enhancements and query_stemmed_set and record["stemmed_set"]:
                intersection = len(query_stemmed_set.intersection(record["stemmed_set"]))
                union = len(query_stemmed_set.union(record["stemmed_set"]))
                overlap_score = intersection / union if union > 0 else 0.0

            combined_score = (0.78 * cos_sim + 0.22 * overlap_score) if use_enhancements else cos_sim

            # Small boost if this intent specifically matches the active conversation context
            if use_enhancements and req_context and req_context == active_context and combined_score > 0.25:
                combined_score = min(1.0, combined_score * 1.15)

            if tag not in intent_best_scores or combined_score > intent_best_scores[tag][0]:
                intent_best_scores[tag] = (combined_score, record["pattern"])

        # Rank all candidate intents by confidence score
        ranked = sorted(
            [
                {"tag": k, "confidence": round(v[0], 4), "matched_pattern": v[1]}
                for k, v in intent_best_scores.items()
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )

        if not ranked or ranked[0]["confidence"] == 0.0:
            return {
                "intent": "fallback",
                "confidence": 0.0,
                "matched_pattern": None,
                "top_predictions": ranked[:3],
                "preprocessing": processed,
            }

        best = ranked[0]
        return {
            "intent": best["tag"],
            "confidence": best["confidence"],
            "matched_pattern": best["matched_pattern"],
            "top_predictions": ranked[:3],
            "preprocessing": processed,
        }
