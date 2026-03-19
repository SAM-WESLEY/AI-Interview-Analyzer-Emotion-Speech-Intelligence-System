from collections import Counter


EMOTION_SCORES = {
    'Confident':  100,
    'Happy':       85,
    'Neutral':     65,
    'Surprised':   50,
    'Sad':         35,
    'Fearful':     25,
    'Disgusted':   20,
    'Angry':       15,
}

GRADE_MAP = [
    (90, "A+", "Excellent — Outstanding interview performance!"),
    (80, "A",  "Great — Very strong interview with minor areas to improve."),
    (70, "B+", "Good — Solid performance with some areas to work on."),
    (60, "B",  "Average — Needs improvement in key areas."),
    (50, "C",  "Below average — Significant improvement needed."),
    ( 0, "D",  "Needs major improvement — Practice more before interviews."),
]


class ScoreEngine:
    def compute_emotion_score(self, emotions):
        if not emotions:
            return 0, "No face detected", {}
        scores    = [EMOTION_SCORES.get(e, 50) for e in emotions]
        avg_score = int(sum(scores) / len(scores))
        freq      = Counter(emotions)
        dominant  = freq.most_common(1)[0][0]
        return avg_score, dominant, dict(freq)

    def get_grade(self, score):
        for threshold, grade, comment in GRADE_MAP:
            if score >= threshold:
                return grade, comment
        return "D", "Needs major improvement."

    def generate_feedback(self, emotion_score, speech_feats, nlp_results):
        feedback = []

        # Emotion feedback
        if emotion_score >= 80:
            feedback.append("✅ You appeared confident and composed throughout.")
        elif emotion_score >= 60:
            feedback.append("⚠️  Some nervousness detected — practice in front of a mirror.")
        else:
            feedback.append("❌ High stress detected — deep breathing before interviews helps.")

        # Speech feedback
        wpm = speech_feats.get("wpm", 0)
        if 120 <= wpm <= 160:
            feedback.append("✅ Speaking pace is ideal (120–160 WPM).")
        elif wpm < 120:
            feedback.append("⚠️  Speaking too slowly — try to be more dynamic.")
        elif wpm > 160:
            feedback.append("⚠️  Speaking too fast — slow down for clarity.")

        fillers = speech_feats.get("filler_count", 0)
        if fillers == 0:
            feedback.append("✅ No filler words detected — excellent!")
        elif fillers <= 5:
            feedback.append(f"⚠️  {fillers} filler words detected — try to reduce them.")
        else:
            feedback.append(f"❌ Too many filler words ({fillers}) — practice pausing instead.")

        # NLP feedback
        feedback.extend(nlp_results.get("feedback", []))
        return feedback

    def generate_report(self, emotions, audio_feats, nlp_results, transcript):
        emotion_score, dominant_emotion, emotion_freq = self.compute_emotion_score(emotions)
        speech_score  = audio_feats.get("speech_score", 0)
        content_score = nlp_results.get("content_score", 0)

        overall = int(0.35 * emotion_score + 0.35 * speech_score + 0.30 * content_score)
        grade, grade_comment = self.get_grade(overall)
        feedback = self.generate_feedback(emotion_score, audio_feats, nlp_results)

        return {
            "overall_score":    overall,
            "emotion_score":    emotion_score,
            "speech_score":     speech_score,
            "content_score":    content_score,
            "grade":            grade,
            "grade_comment":    grade_comment,
            "dominant_emotion": dominant_emotion,
            "emotion_freq":     emotion_freq,
            "word_count":       audio_feats.get("word_count", 0),
            "wpm":              audio_feats.get("wpm", 0),
            "filler_count":     audio_feats.get("filler_count", 0),
            "filler_words":     audio_feats.get("filler_words", []),
            "pace_label":       audio_feats.get("pace_label", "—"),
            "keyword_hits":     nlp_results.get("keyword_hits", []),
            "transcript":       transcript,
            "feedback":         feedback,
        }
