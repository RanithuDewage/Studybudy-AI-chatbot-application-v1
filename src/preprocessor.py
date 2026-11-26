import re
from difflib import get_close_matches
from typing import List, Set, Dict


class NLPPreprocessor:
    """
    Handles Step 2 (Process User Input) and Step 4 (Basic NLP Techniques).
    Includes contraction expansion, regex tokenization, stopword filtering,
    rule-based Porter-style suffix stemming, bigram generation, and vocabulary-based
    spelling correction (Step 5 enhancement).
    """

    def __init__(self, use_stemming: bool = True, remove_stopwords: bool = True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.vocabulary: Set[str] = set()

        # Common English contractions mapped to expanded forms
        self.contractions: Dict[str, str] = {
            "what's": "what is",
            "whats": "what is",
            "who's": "who is",
            "how's": "how is",
            "i'm": "i am",
            "im": "i am",
            "don't": "do not",
            "dont": "do not",
            "can't": "cannot",
            "it's": "it is",
            "let's": "let us",
            "you're": "you are",
            "that's": "that is",
            "tf-idf": "tfidf",
            "tf idf": "tfidf",
            "scikit-learn": "scikitlearn",
            "object-oriented": "object oriented",
        }

        # Curated stopword list. Words like 'who', 'what', 'how', 'why' are kept
        # or lightly weighted in question-answering bots because they carry intent signal,
        # whereas pure filler words are removed.
        self.stopwords: Set[str] = {
            "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
            "to", "of", "in", "for", "on", "with", "at", "by", "from", "up",
            "about", "into", "over", "after", "please", "could", "would", "should",
            "can", "you", "me", "my", "your", "it", "this", "that", "some", "any"
        }

    def fit_vocabulary(self, sentences: List[str]) -> None:
        """
        Builds a reference vocabulary from raw training patterns so we can
        correct minor user spelling mistakes before stemming.
        """
        for text in sentences:
            cleaned = self.clean_text(text)
            raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
            for token in raw_tokens:
                if len(token) > 2:
                    self.vocabulary.add(token)

    def clean_text(self, text: str) -> str:
        """Lowercases text, expands contractions, and strips special characters."""
        text = text.lower().strip()
        for contraction, expansion in self.contractions.items():
            text = re.sub(r"\b" + re.escape(contraction) + r"\b", expansion, text)
        # Remove punctuation except spaces and alphanumerics
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Splits cleaned text into individual word tokens."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []
        return cleaned.split(" ")

    def correct_spelling(self, tokens: List[str], cutoff: float = 0.82) -> List[str]:
        """
        Step 5 Performance Enhancement:
        Uses edit-distance similarity (difflib) to fix minor typos in user queries
        against known domain vocabulary (e.g., 'machne' -> 'machine', 'pythn' -> 'python').
        """
        if not self.vocabulary:
            return tokens

        corrected = []
        for token in tokens:
            if token in self.vocabulary or token in self.stopwords or len(token) <= 3:
                corrected.append(token)
            else:
                matches = get_close_matches(token, self.vocabulary, n=1, cutoff=cutoff)
                corrected.append(matches[0] if matches else token)
        return corrected

    @staticmethod
    def stem_word(word: str) -> str:
        """
        Lightweight rule-based stemmer (inspired by Porter Stemmer steps) to reduce
        inflected words to their base root without requiring external corpus downloads.
        """
        if len(word) <= 3:
            return word

        # Handle common plural and verb endings
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"
        if word.endswith("ing") and len(word) > 5:
            base = word[:-3]
            # Handle doubled consonants like 'running' -> 'run'
            if len(base) >= 3 and base[-1] == base[-2]:
                base = base[:-1]
            return base
        if word.endswith("ed") and len(word) > 4:
            return word[:-2]
        if word.endswith("ational") and len(word) > 7:
            return word[:-7] + "ate"
        if word.endswith("tion") and len(word) > 6:
            return word[:-4]
        if word.endswith("ment") and len(word) > 6:
            return word[:-4]
        if word.endswith("ness") and len(word) > 6:
            return word[:-4]
        if word.endswith("es") and len(word) > 4:
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            return word[:-1]

        return word

    def extract_features(self, text: str, apply_spellcheck: bool = True, include_bigrams: bool = True) -> Dict[str, List[str]]:
        """
        Runs the full preprocessing pipeline and returns intermediate steps
        so we can inspect and visualize how the input was processed.
        """
        raw_tokens = self.tokenize(text)
        corrected_tokens = self.correct_spelling(raw_tokens) if apply_spellcheck else raw_tokens

        # Filter stopwords only if filtering doesn't empty the entire query
        if self.remove_stopwords:
            filtered_tokens = [t for t in corrected_tokens if t not in self.stopwords]
            if not filtered_tokens:
                filtered_tokens = corrected_tokens
        else:
            filtered_tokens = corrected_tokens

        stemmed_tokens = [self.stem_word(t) if self.use_stemming else t for t in filtered_tokens]

        # Generate bigrams (pairs of consecutive stemmed tokens) to capture phrase order
        bigrams = []
        if include_bigrams and len(stemmed_tokens) >= 2:
            for i in range(len(stemmed_tokens) - 1):
                bigrams.append(f"{stemmed_tokens[i]}_{stemmed_tokens[i+1]}")

        all_features = stemmed_tokens + bigrams

        return {
            "cleaned_text": self.clean_text(text),
            "raw_tokens": raw_tokens,
            "corrected_tokens": corrected_tokens,
            "filtered_tokens": filtered_tokens,
            "stemmed_tokens": stemmed_tokens,
            "bigrams": bigrams,
            "features": all_features,
        }
