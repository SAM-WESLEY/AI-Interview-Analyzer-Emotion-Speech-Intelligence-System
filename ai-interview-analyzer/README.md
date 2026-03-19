# AI Interview Analyzer — Emotion + Speech Intelligence System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/NLP-spaCy-09A3D5?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

> A real-time AI system that analyses interview performance by combining Computer Vision, NLP, and Audio Processing — giving candidates a complete, data-driven feedback report like an HR review.

---

## 📌 Overview

AI Interview Analyzer is a multimodal intelligence system that evaluates three dimensions of interview performance simultaneously:

- 🎤 **Voice** — confidence level, tone, speaking pace, filler words
- 🙂 **Facial Expressions** — emotion detection (stress, nervousness, confidence)
- 🧠 **Speech Content** — grammar, clarity, vocabulary richness, keyword relevance

At the end of the session, the system generates a **complete interview performance report** with scores, insights, and improvement suggestions — just like a real HR review.

---

## 🚀 Features

- 🎥 **Real-time face emotion detection** — CNN classifies 7 emotions per frame
- 🎤 **Live speech transcription** — SpeechRecognition converts voice to text
- 📊 **Confidence score** — computed from facial, vocal, and content signals
- 🧾 **Feedback report** — structured HR-style performance summary
- 📈 **Emotion timeline** — chart showing emotion changes throughout the interview
- 🔴 **Live dashboard** — real-time metrics visible during the session

---

## 🏗️ System Architecture

```
[Webcam + Microphone]
         ↓
    ┌────────────────────────────────┐
    │  Emotion Detection (CNN)       │  ← OpenCV + TensorFlow
    │  Speech → Text                 │  ← SpeechRecognition
    │  NLP Text Analysis             │  ← spaCy / NLTK
    └────────────────────────────────┘
         ↓
    [Score Generator]
    ├── Emotion Score     (0–100)
    ├── Speech Score      (0–100)
    ├── Content Score     (0–100)
    └── Overall Score     (0–100)
         ↓
    [Dashboard Report]
    └── Flask Backend + React Frontend
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Face Detection | OpenCV (Haar Cascade / DNN) |
| Emotion Recognition | TensorFlow / PyTorch (CNN) |
| Speech to Text | SpeechRecognition + Google API |
| NLP Analysis | spaCy + NLTK |
| Score Engine | Python (custom algorithm) |
| Backend | Flask |
| Frontend | React.js + Chart.js |

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run the Application
```bash
git clone https://github.com/SAM-WESLEY/ai-interview-analyzer
cd ai-interview-analyzer
python app.py
```

### Access the Dashboard
```
http://localhost:5000
```

---

## 📊 Scoring Breakdown

| Dimension | Signals Analysed | Weight |
|---|---|---|
| Emotion Score | Confidence, calm, stress, nervousness | 35% |
| Speech Score | Pace, filler words, clarity, volume | 35% |
| Content Score | Grammar, vocabulary, keyword density | 30% |

### Emotion Labels
| Emotion | Interview Impact |
|---|---|
| Confident | +++ Positive |
| Happy | ++ Positive |
| Neutral | + Neutral |
| Surprised | - Mild concern |
| Fearful | -- Negative |
| Disgusted | -- Negative |
| Angry | --- Negative |

---

## 📄 Sample Report Output

```
╔══════════════════════════════════════════╗
║      AI INTERVIEW ANALYZER — REPORT      ║
╠══════════════════════════════════════════╣
║  Overall Score     :  78 / 100  ✅        ║
║  Emotion Score     :  82 / 100            ║
║  Speech Score      :  74 / 100            ║
║  Content Score     :  76 / 100            ║
╠══════════════════════════════════════════╣
║  Dominant Emotion  :  Confident           ║
║  Words Spoken      :  312                 ║
║  Filler Words      :  8  (um, uh, like)   ║
║  Speaking Pace     :  142 WPM  ✅         ║
╠══════════════════════════════════════════╣
║  FEEDBACK                                 ║
║  ✅ Good eye contact and confident tone   ║
║  ⚠️  Reduce filler words (um, uh)         ║
║  ⚠️  Speak slightly slower for clarity    ║
║  💡 Add more technical keywords           ║
╚══════════════════════════════════════════╝
```

---

## 🗂️ Project Structure

```
ai-interview-analyzer/
├── app.py                      # Main Flask application
├── modules/
│   ├── emotion_detector.py     # CNN face emotion detection
│   ├── speech_analyzer.py      # Speech-to-text + audio features
│   ├── nlp_analyzer.py         # spaCy NLP text analysis
│   └── score_engine.py         # Score computation + report generator
├── models/
│   └── emotion_model.h5        # Trained CNN emotion model
├── templates/
│   ├── index.html              # Home / Start page
│   └── report.html             # Interview report page
├── static/
│   └── style.css               # Stylesheet
├── requirements.txt
└── README.md
```

---

## 📬 Contact

**Sam Wesley S**
📧 samwesley@karunya.edu.in
🔗 [LinkedIn](https://linkedin.com/in/samwesleys)
🐙 [GitHub](https://github.com/SAM-WESLEY)

---

<p align="center">
  <i>Built with ❤️ at Karunya Institute of Technology and Sciences</i>
</p>

<p align="center">If this project helped you, please give it a ⭐</p>
