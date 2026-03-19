from flask import Flask, render_template, jsonify, request, Response
import threading
import cv2
import time
import json

from modules.emotion_detector import EmotionDetector
from modules.speech_analyzer  import SpeechAnalyzer
from modules.nlp_analyzer      import NLPAnalyzer
from modules.score_engine      import ScoreEngine

app     = Flask(__name__)
emotion = EmotionDetector()
speech  = SpeechAnalyzer()
nlp     = NLPAnalyzer()
engine  = ScoreEngine()

# ── Shared session state ───────────────────────────────────────────────────────
session = {
    "running":       False,
    "emotions":      [],
    "transcript":    "",
    "audio_features":{},
    "report":        None,
}


# ── Video stream generator ─────────────────────────────────────────────────────
def generate_frames():
    cap = cv2.VideoCapture(0)
    while session["running"]:
        ret, frame = cap.read()
        if not ret:
            break
        frame, detected = emotion.process_frame(frame)
        if detected:
            session["emotions"].append(detected)
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')
    cap.release()


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/report')
def report_page():
    return render_template('report.html', report=session.get("report"))


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start', methods=['POST'])
def start_session():
    session["running"]        = True
    session["emotions"]       = []
    session["transcript"]     = ""
    session["audio_features"] = {}
    session["report"]         = None

    def record_audio():
        transcript, features = speech.analyze()
        session["transcript"]     = transcript
        session["audio_features"] = features

    t = threading.Thread(target=record_audio, daemon=True)
    t.start()
    return jsonify({"status": "started"})


@app.route('/stop', methods=['POST'])
def stop_session():
    session["running"] = False
    time.sleep(1)

    transcript    = session.get("transcript", "")
    emotions      = session.get("emotions", [])
    audio_feats   = session.get("audio_features", {})
    nlp_results   = nlp.analyze(transcript)
    report        = engine.generate_report(emotions, audio_feats, nlp_results, transcript)
    session["report"] = report

    return jsonify({"status": "stopped", "report": report})


@app.route('/status')
def status():
    return jsonify({
        "running":        session["running"],
        "emotion_count":  len(session["emotions"]),
        "transcript_len": len(session["transcript"].split()),
        "current_emotion": session["emotions"][-1] if session["emotions"] else "—",
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
