import speech_recognition as sr
import re
import time

FILLER_WORDS = {'um', 'uh', 'like', 'you know', 'basically', 'literally',
                'actually', 'so', 'right', 'okay', 'well'}

IDEAL_WPM_MIN = 120
IDEAL_WPM_MAX = 160


class SpeechAnalyzer:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold    = 300
        self.recognizer.dynamic_energy_threshold = True

    def analyze(self, duration=60):
        """Record audio and return transcript + features."""
        print(f"[SpeechAnalyzer] Recording for {duration} seconds...")
        transcript = ""
        features   = {}

        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                audio = self.recognizer.record(source, duration=duration)

            transcript = self.recognizer.recognize_google(audio)
            print(f"[SpeechAnalyzer] Transcript: {transcript[:80]}...")
        except sr.UnknownValueError:
            transcript = ""
            print("[SpeechAnalyzer] Could not understand audio.")
        except sr.RequestError as e:
            transcript = ""
            print(f"[SpeechAnalyzer] API error: {e}")
        except Exception as e:
            transcript = ""
            print(f"[SpeechAnalyzer] Error: {e}")

        features = self.extract_features(transcript, duration)
        return transcript, features

    def extract_features(self, transcript, duration_seconds):
        """Extract speech quality features from transcript."""
        if not transcript:
            return {
                "word_count":    0,
                "wpm":           0,
                "filler_count":  0,
                "filler_words":  [],
                "speech_score":  0,
                "pace_label":    "No speech detected",
            }

        words       = transcript.lower().split()
        word_count  = len(words)
        wpm         = int(word_count / max(duration_seconds / 60, 0.1))

        # Filler word detection
        found_fillers = [w for w in words if w in FILLER_WORDS]
        filler_count  = len(found_fillers)
        filler_ratio  = filler_count / max(word_count, 1)

        # Pace scoring
        if IDEAL_WPM_MIN <= wpm <= IDEAL_WPM_MAX:
            pace_score = 100
            pace_label = "Ideal pace"
        elif wpm < IDEAL_WPM_MIN:
            pace_score = max(0, int(70 * wpm / IDEAL_WPM_MIN))
            pace_label = "Too slow"
        else:
            pace_score = max(0, int(100 - (wpm - IDEAL_WPM_MAX) * 0.5))
            pace_label = "Too fast"

        # Filler score
        filler_score = max(0, int(100 - filler_ratio * 300))

        # Overall speech score
        speech_score = int(0.6 * pace_score + 0.4 * filler_score)

        return {
            "word_count":   word_count,
            "wpm":          wpm,
            "filler_count": filler_count,
            "filler_words": list(set(found_fillers)),
            "pace_label":   pace_label,
            "speech_score": speech_score,
        }
