import re

# Try importing spaCy / NLTK — graceful fallback if not installed
try:
    import spacy
    nlp_model = spacy.load("en_core_web_sm")
    USE_SPACY = True
except Exception:
    USE_SPACY = False
    print("[NLPAnalyzer] spaCy not available — using basic NLP.")

TECH_KEYWORDS = {
    'python', 'machine learning', 'deep learning', 'ai', 'data', 'model',
    'algorithm', 'neural network', 'flask', 'api', 'database', 'sql',
    'javascript', 'react', 'cloud', 'docker', 'git', 'tensorflow', 'pytorch',
    'computer vision', 'nlp', 'iot', 'raspberry', 'embedded', 'yolo',
}

POSITIVE_WORDS = {
    'achieved', 'built', 'developed', 'designed', 'implemented', 'led',
    'improved', 'created', 'solved', 'optimised', 'delivered', 'published',
    'researched', 'analysed', 'collaborated', 'managed', 'presented',
}


class NLPAnalyzer:
    def analyze(self, transcript):
        """Analyse transcript for grammar, clarity, vocabulary, keywords."""
        if not transcript or len(transcript.strip()) < 5:
            return {
                "sentence_count":   0,
                "avg_sentence_len": 0,
                "keyword_hits":     [],
                "keyword_score":    0,
                "vocab_richness":   0,
                "positive_action":  0,
                "content_score":    0,
                "feedback":         ["No speech detected. Please try again."],
            }

        text   = transcript.lower()
        words  = text.split()
        sentences = re.split(r'[.!?]+', transcript)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 3]

        sentence_count   = len(sentences)
        avg_sentence_len = int(len(words) / max(sentence_count, 1))

        # Keyword detection
        keyword_hits = [kw for kw in TECH_KEYWORDS if kw in text]
        keyword_score = min(100, len(keyword_hits) * 12)

        # Vocabulary richness (type-token ratio)
        unique_words   = set(words)
        vocab_richness = int(len(unique_words) / max(len(words), 1) * 100)

        # Positive action verbs
        positive_count = sum(1 for w in words if w in POSITIVE_WORDS)
        positive_score = min(100, positive_count * 15)

        # Content score
        content_score = int(0.4 * keyword_score + 0.3 * vocab_richness + 0.3 * positive_score)

        # Feedback generation
        feedback = []
        if keyword_score >= 60:
            feedback.append("✅ Good use of technical keywords.")
        else:
            feedback.append("💡 Include more technical keywords relevant to the role.")

        if vocab_richness >= 50:
            feedback.append("✅ Good vocabulary diversity.")
        else:
            feedback.append("⚠️  Try to vary your vocabulary more.")

        if avg_sentence_len <= 20:
            feedback.append("✅ Sentences are clear and concise.")
        else:
            feedback.append("⚠️  Try to keep sentences shorter for clarity.")

        if positive_count >= 3:
            feedback.append("✅ Good use of action verbs (achieved, built, developed).")
        else:
            feedback.append("💡 Use more action verbs: built, achieved, developed, led.")

        return {
            "sentence_count":   sentence_count,
            "avg_sentence_len": avg_sentence_len,
            "keyword_hits":     keyword_hits,
            "keyword_score":    keyword_score,
            "vocab_richness":   vocab_richness,
            "positive_action":  positive_score,
            "content_score":    content_score,
            "feedback":         feedback,
        }
