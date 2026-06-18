# 🎙️ Vocal-ID — Real-Time Spoken Language Identification System

> An offline-capable, full-stack voice intelligence platform that identifies spoken language from raw audio using a multi-stage AI pipeline: ASR transcription via OpenAI Whisper → N-gram statistical language modelling → confidence-scored classification.

---

## Table of Contents

1. [Why This Project?](#1-why-this-project)
2. [What It Solves](#2-what-it-solves)
3. [Real-World Impact](#3-real-world-impact)
4. [System Architecture](#4-system-architecture)
5. [AI & ML Pipeline](#5-ai--ml-pipeline)
6. [Tech Stack](#6-tech-stack)
7. [Project Structure](#7-project-structure)
8. [API Reference](#8-api-reference)
9. [Setup & Installation](#9-setup--installation)
10. [How It Works — Step by Step](#10-how-it-works--step-by-step)
11. [Team](#11-team)

---

## 1. Why This Project?

Language is the most fundamental signal of human identity. Yet the majority of automated voice systems today are built with a hard-wired assumption: **the speaker will communicate in English**.

In reality, the world speaks in thousands of languages. When a voice-driven application encounters speech it wasn't trained to handle, it fails silently — returning garbled output, defaulting to incorrect language settings, or crashing entirely. This is not a minor inconvenience. It is a **systemic exclusion** of non-English speakers from the benefits of voice AI technology.

### The Core Problem

| Failure Mode | Consequence |
|---|---|
| **ASR systems default to English** | Non-English audio is mis-transcribed or rejected |
| **No language pre-identification layer** | Downstream NLP models receive wrong-language input, producing nonsense |
| **Cloud-dependent language detection** | Requires internet, introduces latency, and raises privacy concerns |
| **Single-model, single-language pipelines** | Cannot route multilingual audio to the correct processing engine |

**Vocal-ID solves the routing problem** — the critical missing layer between raw audio input and any downstream NLP, ASR, or voice assistant pipeline.

---

## 2. What It Solves

**Vocal-ID** is a spoken language identification (LID) system that takes raw audio — from a microphone or a file — and identifies the human language being spoken, along with a statistical confidence score.

### Core Capabilities

- 🎤 **Live microphone recording** via the Web Audio API (`MediaRecorder`)
- 📁 **Audio file upload** with drag-and-drop support (WAV, MP3, OGG, M4A, FLAC)
- 🔁 **Automatic format normalization** — any input is converted to 16 kHz mono PCM WAV via FFmpeg before processing
- 🧠 **Automatic Speech Recognition (ASR)** using OpenAI's Whisper (quantized `tiny` model, `int8` compute type, CPU inference)
- 🌐 **Statistical language identification** using N-gram character model profiles via the Optimaize Language Detector library
- 📊 **Probabilistic confidence scoring** — returns a normalized probability score (0.0–1.0) for the detected language
- 🔒 **Fully offline inference** — no audio data is sent to any external API

Currently supports: **English (en)**, **German (de)**, **Spanish (es)**

---

## 3. Real-World Impact

### The Scale of the Problem

Over **7,000 languages** are spoken on Earth. The top 10 NLP research languages account for less than 15% of the world's linguistic diversity. Voice AI systems that cannot identify language before processing exclude billions of speakers from digital services.

### Direct Use Cases

#### 1. 🌍 Multilingual Call Centre Routing
Contact centres handling international customers can use Vocal-ID as a **real-time pre-routing layer**: before a call is transcribed or an agent is assigned, the system identifies the spoken language and routes to the correct regional team or NLP pipeline — reducing average handle time and eliminating mis-routing errors.

#### 2. 🏥 Healthcare Voice Interfaces
In multilingual clinical environments (hospitals, telehealth platforms), a patient's first spoken sentence can trigger automatic language identification, ensuring that voice-driven intake forms, symptom checkers, and medical assistants respond in the correct language without requiring the user to manually select from a menu.

#### 3. 🎓 Education Technology
Language learning platforms can use Vocal-ID to **verify which language a student is practising** — detecting if a learner switches away from the target language mid-exercise and providing feedback accordingly.

#### 4. 🔐 Voice Biometrics Pre-Processing
Language identification is a prerequisite for speaker verification. Before comparing a voice against a stored voiceprint, the language must be confirmed to ensure the correct acoustic model and MFCC (Mel-Frequency Cepstral Coefficients) feature extractor is applied. Vocal-ID can serve as this pre-screening layer.

#### 5. 📡 Media Monitoring & Broadcast Analytics
Automated monitoring of multilingual broadcast streams (radio, podcasts, news) requires language tagging before any content analysis can occur. Vocal-ID can classify language segments in near-real-time.

### Why Offline Matters

Cloud-based language detection APIs (Google Cloud Speech, AWS Transcribe) introduce 3 critical constraints:
1. **Network latency** (100ms–2s round trip)
2. **Privacy risk** — raw audio leaves the user's device
3. **Cost** — per-request billing at scale

Vocal-ID's local inference stack (Whisper `tiny` + N-gram LID) runs entirely on-device with **zero egress**, making it suitable for privacy-sensitive deployments (healthcare, legal, government) and low-connectivity environments.

---

## 4. System Architecture

```mermaid
flowchart TD
    subgraph Browser["🌐 Frontend — Vanilla JS + Web Audio API"]
        A["🎤 Microphone\n(MediaRecorder API)"]
        B["📁 File Upload / Drag-Drop\n(WAV, MP3, OGG, M4A, FLAC)"]
        C["FormData Blob\n(audio/wav)"]
        A --> C
        B --> C
    end

    subgraph Spring["☕ Backend — Spring Boot 3 (Java 17, Port 8080)"]
        D["POST /api/detect\nLanguageController"]
        E["File Validation\n(extension whitelist, 10MB limit)"]
        F["FFmpeg Process\n(→ 16kHz mono PCM WAV)"]
        G["Python Subprocess\ntranscribe.py"]
        H["Whisper ASR\n(faster-whisper, tiny model, int8)"]
        I["Transcribed Text\n(JSON stdout)"]
        J["N-gram Language Detector\n(Optimaize LangDetect)"]
        K["Confidence Scorer\nProbability Vector"]
        L["Threshold Filter\n(confidence ≥ 0.70)"]
        M["JSON Response\n{language, confidence, text}"]

        D --> E --> F --> G --> H --> I --> J --> K --> L --> M
    end

    subgraph UI["🖥️ Result Display"]
        N["Language Name + Flag"]
        O["Confidence Progress Bar"]
        P["Transcribed Text Excerpt"]
    end

    C -->|"HTTP POST multipart/form-data"| D
    M -->|"HTTP 200 JSON"| UI
```

### Request Lifecycle

```
Browser Audio Input
       │
       ▼
  [FormData POST] ──────────────────────────────────────────▶ Spring Boot API
                                                                    │
                                                           ┌────────▼────────┐
                                                           │  File Validation │
                                                           │  Extension Check │
                                                           │  Size Guard 10MB │
                                                           └────────┬────────┘
                                                                    │
                                                           ┌────────▼────────┐
                                                           │  FFmpeg Resampler│
                                                           │  → 16kHz, Mono  │
                                                           │  → PCM WAV      │
                                                           └────────┬────────┘
                                                                    │
                                                           ┌────────▼────────┐
                                                           │  Python Process  │
                                                           │  faster-whisper  │
                                                           │  Whisper [tiny]  │
                                                           │  int8 Quantized  │
                                                           │  beam_size = 5   │
                                                           └────────┬────────┘
                                                                    │ JSON stdout
                                                           ┌────────▼────────┐
                                                           │ Optimaize LID    │
                                                           │ N-gram Profiles  │
                                                           │ (en / de / es)   │
                                                           │ Confidence ≥ 0.7 │
                                                           └────────┬────────┘
                                                                    │
                                                           ┌────────▼────────┐
                                                           │  JSON Response   │
                                                           │  language_code   │
                                                           │  language_name   │
                                                           │  confidence      │
                                                           │  transcribed_text│
                                                           └─────────────────┘
```

---

## 5. AI & ML Pipeline

### 5.1 Stage 1 — Automatic Speech Recognition (ASR): OpenAI Whisper

**Whisper** is a large-scale, general-purpose ASR model developed by OpenAI and trained on 680,000 hours of multilingual supervised audio data. It uses a **Transformer encoder-decoder architecture**:

- The **encoder** processes log-scale Mel spectrogram features extracted from the 16kHz PCM audio signal. These spectrograms are derived from the Short-Time Fourier Transform (STFT), which converts the time-domain waveform into a time-frequency representation.
- The **decoder** autoregressively generates token sequences conditioned on the encoder's hidden states.

**Implementation Details:**
- Model: `tiny` (39M parameters) — selected for CPU inference speed and low memory footprint
- Compute type: `int8` quantized inference via `faster-whisper` (CTranslate2 backend)
- Beam search: `beam_size=5` for optimal transcription accuracy-speed tradeoff
- Language: `None` (auto-detect mode at the ASR level, allowing Whisper to process any input)
- The model performs **end-to-end speech-to-text** without requiring manual acoustic feature engineering (e.g., no hand-crafted MFCC pipeline — Whisper's encoder learns spectral representations internally)

> **Why not use raw MFCC features with an HMM or GMM-HMM system?**  
> Classical ASR pipelines extract **Mel-Frequency Cepstral Coefficients (MFCCs)** as fixed acoustic features fed into Hidden Markov Models (HMMs) or Gaussian Mixture Models (GMMs). Whisper supersedes this approach by learning its own internal spectral representations via attention mechanisms, achieving significantly higher word error rates (WER) without feature engineering overhead. However, MFCC-based pipelines remain relevant in ultra-low-resource settings.

### 5.2 Stage 2 — Text-Based Language Identification: N-gram Statistical Model

Once the audio is transcribed to text, the language identification problem is reformulated as a **text classification task**. The **Optimaize Language Detector** implements a **character-level N-gram Language Model**:

**How it works:**
1. The transcribed text is tokenized into overlapping character N-grams (typically trigrams and quadrigrams).
2. Each language model (English, German, Spanish) maintains a **probability distribution** over character N-gram sequences, built from large training corpora.
3. For a given text input, the log-likelihood of the text under each language model is computed:

```
P(text | language) = Π P(ngram_i | language)
```

4. The language with the highest log-likelihood is selected, with Bayesian probability normalization to produce a **confidence score** in [0.0, 1.0].
5. A **confidence threshold of 0.70** (70%) is enforced — detections below this threshold are classified as `unknown` to prevent low-quality transcription noise from producing spurious language assignments.

**Why N-gram LM over a Neural Text Classifier?**
- N-gram models require zero inference hardware and run in microseconds on CPU
- Character-level N-grams are robust to OCR errors, ASR substitutions, and out-of-vocabulary words
- Language-discriminative character patterns (e.g., `sch`, `tion`, `ñ`) are reliably captured by trigram models
- No GPU required — critical for offline deployment

### 5.3 Audio Pre-Processing: FFmpeg Resampling

Before ASR, all uploaded audio is normalized to:
- **Sample rate**: 16,000 Hz (16kHz) — Whisper's required input format
- **Channels**: 1 (mono) — reduces computational cost and eliminates channel-mixing artifacts
- **Format**: PCM WAV — lossless, no decoding overhead

This normalization ensures that acoustic features extracted by the Whisper encoder are consistent regardless of the original audio codec (MP3 at 44.1kHz stereo, OGG at 22kHz, etc.).

### 5.4 Confidence Scoring & Rejection

The system implements a **two-level confidence gate**:

| Gate | Threshold | Logic |
|---|---|---|
| ASR Quality | Empty transcript | If Whisper returns empty string → classify as `unknown` |
| LID Confidence | `confidence < 0.70` | If N-gram probability is low → classify as `unknown` |
| Language Whitelist | Not in {en, de, es} | If detected language outside whitelist → classify as `unknown` |

This prevents the system from returning false positives on low-quality audio, background noise, or unsupported languages.

---

## 6. Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Frontend** | Vanilla HTML5 / CSS3 / JavaScript | UI, microphone capture, file upload, result display |
| **Web Audio API** | `MediaRecorder` (browser-native) | Real-time PCM audio capture from microphone |
| **Backend Framework** | Spring Boot 3.2 (Java 17) | REST API, multipart file handling, process orchestration |
| **ASR Engine** | `faster-whisper` (Python) | Quantized Whisper inference — speech-to-text |
| **Whisper Backend** | CTranslate2 (`int8` mode) | Efficient Transformer inference on CPU |
| **Language Detector** | Optimaize Language Detector (Java) | N-gram statistical LID with probability scoring |
| **Audio Processing** | FFmpeg | Resampling, format conversion (→ 16kHz mono WAV) |
| **JSON Serialization** | Jackson Databind | API request/response marshalling |
| **IPC** | Java `ProcessBuilder` → Python subprocess | Cross-language inter-process communication |
| **Build System** | Apache Maven | Dependency management, JAR packaging |
| **Configuration** | Spring `application.yml` | Multipart limits, log levels, port binding |

---

## 7. Project Structure

```
Vocal-ID/
├── dummy_test.wav                      # Sample WAV file for local testing
│
└── voicedetect/                        # Maven project root
    ├── pom.xml                         # Maven build descriptor & dependencies
    ├── transcribe.py                   # Python ASR script (Whisper inference)
    │
    ├── frontend/                       # Vanilla JS web client
    │   ├── index.html                  # UI: recorder, upload, result card
    │   ├── app.js                      # MediaRecorder, fetch API, result rendering
    │   ├── style.css                   # Glassmorphism dark UI
    │   └── images/                     # Language flag assets (gb.png, de.png, es.png)
    │
    └── src/main/
        ├── java/com/example/voicedetect/
        │   ├── VoiceDetectApplication.java   # Spring Boot entry point
        │   └── LanguageController.java       # REST controller + full AI pipeline:
        │                                     #   - File validation
        │                                     #   - FFmpeg resampling
        │                                     #   - Python ASR subprocess
        │                                     #   - N-gram LID + confidence scoring
        └── resources/
            └── application.yml               # Server config (port, multipart limits)
```

---

## 8. API Reference

### `POST /api/detect`

Accepts a multipart audio file, runs the full ASR → LID pipeline, and returns the detected language with confidence.

**Request**
```
Content-Type: multipart/form-data
Field: audio  (file)  — Supported: .wav, .mp3, .ogg, .m4a, .flac  |  Max: 10MB
```

**Success Response** `200 OK`
```json
{
  "language": "en",
  "language_name": "English",
  "confidence": 0.97,
  "transcribed_text": "Hello, my name is Suriyaa and I am speaking in English."
}
```

**Unknown Language Response** `200 OK`
```json
{
  "language": "unknown",
  "language_name": "Unknown",
  "confidence": 0.0,
  "transcribed_text": ""
}
```

**Error Response** `400 / 500`
```json
{
  "error": "Invalid audio file format. Allowed: [wav, mp3, ogg, m4a, flac]",
  "status": 400
}
```

**Validation Rules**
| Rule | Constraint |
|---|---|
| File size | ≤ 10 MB |
| File extension | `.wav`, `.mp3`, `.ogg`, `.m4a`, `.flac` |
| Confidence threshold | ≥ 0.70 to classify; else → `unknown` |
| Supported languages | `en`, `de`, `es` only |

---

## 9. Setup & Installation

### Prerequisites

| Dependency | Version | Purpose |
|---|---|---|
| Java JDK | 17+ | Spring Boot runtime |
| Apache Maven | 3.8+ | Build & dependency management |
| Python | 3.8+ | Whisper ASR inference |
| FFmpeg | Any recent | Audio resampling & format conversion |
| pip packages | — | `faster-whisper` |

### Step 1 — Install Python Dependencies

```bash
pip install faster-whisper
```

> On first run, Whisper will automatically download the `tiny` model weights (~75MB) and cache them locally.

### Step 2 — Install FFmpeg

**Windows (via Winget):**
```powershell
winget install ffmpeg
```

**Windows (via Chocolatey):**
```powershell
choco install ffmpeg
```

Ensure `ffmpeg` is on your system `PATH`.

### Step 3 — Build & Run the Backend

```bash
cd voicedetect
mvn clean package -DskipTests
mvn spring-boot:run
```

The Spring Boot server starts on **`http://localhost:8080`**.

### Step 4 — Open the Frontend

Open `voicedetect/frontend/index.html` directly in your browser (no bundler needed):

```bash
start voicedetect/frontend/index.html   # Windows
```

Or serve it with any static file server:
```bash
npx serve voicedetect/frontend
```

### Step 5 — Test with the Sample File

```bash
curl -X POST http://localhost:8080/api/detect \
  -F "audio=@dummy_test.wav"
```

---

## 10. How It Works — Step by Step

```
User speaks into mic
       │
       ▼
Browser captures raw PCM audio via MediaRecorder API
       │
       ▼ (HTTP POST multipart/form-data)
Spring Boot validates file (extension ✓, size ✓)
       │
       ▼
FFmpeg resamples to 16kHz mono PCM WAV
(normalizes any codec: MP3, OGG, M4A → WAV)
       │
       ▼
Java ProcessBuilder spawns: python transcribe.py <wav_path>
       │
       ▼
faster-whisper loads Whisper [tiny, int8] model
Runs beam search (beam_size=5) over Mel spectrogram
Returns transcribed text as JSON on stdout
       │
       ▼
Java reads stdout JSON → extracts "text" field
       │
       ▼
Optimaize LanguageDetector processes text as character N-grams
Computes log-likelihood under English, German, Spanish profiles
Returns (language_code, confidence_probability)
       │
       ▼
Confidence gate: is confidence ≥ 0.70?
 ├─ YES → return {language, confidence, transcribed_text}
 └─ NO  → return {language: "unknown", confidence: 0.0}
       │
       ▼
Frontend renders: flag image, language name, confidence bar, transcript
```

---

## Key Technical Concepts Glossary

| Term | Definition in Context |
|---|---|
| **ASR** | Automatic Speech Recognition — converting audio waveforms to text |
| **MFCC** | Mel-Frequency Cepstral Coefficients — classical acoustic features for speech; superseded by Whisper's learned spectral representations |
| **Mel Spectrogram** | Time-frequency representation of audio, perceptually scaled to match human auditory sensitivity |
| **STFT** | Short-Time Fourier Transform — converts time-domain audio to frequency domain in overlapping windows |
| **LID** | Language Identification — classifying the language of a given audio or text sample |
| **N-gram** | Contiguous sequence of N characters or words used as statistical features for text classification |
| **Beam Search** | Heuristic search algorithm used in sequence decoding — explores the top-K most probable output sequences |
| **int8 Quantization** | Model weight compression from float32 → int8, reducing memory and enabling faster CPU inference |
| **Confidence Score** | Normalized posterior probability (0.0–1.0) of the predicted language class |
| **IPC** | Inter-Process Communication — Java spawning a Python subprocess via `ProcessBuilder` and reading JSON from stdout |
| **CTranslate2** | Efficient inference engine for Transformer models used by `faster-whisper` |
| **PCM WAV** | Pulse Code Modulation — raw, uncompressed audio format required by Whisper |
| **Multipart Upload** | HTTP content type for sending binary file data alongside metadata in a single request |
| **NLP** | Natural Language Processing — computational analysis of human language text |
| **Transformer** | Neural architecture based on self-attention, underlying both Whisper (ASR) and modern LLMs |
