<!-- ============================================================== -->
<!-- HEADER BANNER & ANIMATION -->
<!-- ============================================================== -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,14,24&height=220&section=header&text=StudyBuddy%20AI%20Chatbot&fontSize=42&fontAlignY=38&desc=Context-Aware%20NLP%20Conversational%20Agent%20%7C%20Built%20from%20Scratch&descAlignY=58&animation=twinkling" width="100%" alt="StudyBuddy AI Chatbot Header" />
</p>

<p align="center">
  <a href="https://github.com/RanithuDewage/AI-chatbot-application-v1">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=2563EB&center=true&vCenter=true&width=620&lines=Intelligent+Conversational+Agent+in+Python;Pure+NumPy+TF-IDF+Vectorization+%26+Cosine+Similarity;Multi-Turn+Context+Tracking+%26+Entity+Memory;Live+Real-Time+NLP+Pipeline+Inspector" alt="Typing SVG" />
  </a>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python Version" /></a>
  <a href="https://flask.palletsprojects.com/"><img src="https://img.shields.io/badge/Flask-3.0.0-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" /></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" /></a>
  <a href="https://matplotlib.org/"><img src="https://img.shields.io/badge/Matplotlib-3.7+-11557c?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" /></a>
  <a href="https://github.com/RanithuDewage/AI-chatbot-application-v1"><img src="https://img.shields.io/badge/Repo-Status%20Active-success?style=for-the-badge&logo=github" alt="Status" /></a>
  <a href="https://github.com/RanithuDewage/AI-chatbot-application-v1/stargazers"><img src="https://img.shields.io/github/stars/RanithuDewage/AI-chatbot-application-v1?style=for-the-badge&color=ffd700" alt="Stars" /></a>
</p>

---

## 📑 Table of Contents

- [🌟 Key Highlights & Innovations](#-key-highlights--innovations)
- [🧠 Problem Statement & Core Architecture](#-problem-statement--core-architecture)
- [🔄 Detailed 5-Step NLP Pipeline Workflow](#-detailed-5-step-nlp-pipeline-workflow)
- [📊 Evaluation & Benchmark Results](#-evaluation--benchmark-results)
- [🖥️ User Interfaces](#️-user-interfaces)
  - [1. Web GUI with Live NLP Inspector](#1-web-gui-with-live-nlp-inspector)
  - [2. Terminal CLI with Live Debug Trace](#2-terminal-cli-with-live-debug-trace)
- [📁 Project Directory Structure](#-project-directory-structure)
- [🚀 Quick Start & Installation Guide](#-quick-start--installation-guide)
- [🧪 Step-by-Step Execution Guide](#-step-by-step-execution-guide)
- [🛠️ Tech Stack & Engineering Standards](#️-tech-stack--engineering-standards)
- [👤 Author & Acknowledgments](#-author--acknowledgments)

---

## 🌟 Key Highlights & Innovations

- 🚫 **Zero Black-Box APIs / Zero Cloud Lock-in**: Fully implemented from scratch in pure Object-Oriented Python and linear algebra (`NumPy`).
- ⚡ **Sub-Millisecond Inference**: Average query processing and classification latency of **0.23 ms** per turn.
- 🎯 **100% Classification Accuracy**: Evaluated on benchmark test cases across varied intents, noise, typos, and follow-up queries.
- 🧠 **Dynamic Multi-Turn Context & Entity Memory**: Remembers user names and tracks conversation topics across sequential turns without forgetting.
- 🔍 **Live NLP Pipeline Inspector**: Built-in glass-box web interface that visually exposes tokens, spell-corrections, stems, bigrams, and TF-IDF scores on every message.
- 🛡️ **Robust Noise Handling**: Contraction expansion, vocabulary-based fuzzy edit-distance spell checking, stopword filtering, and Porter-style suffix stemming.

---

## 🧠 Problem Statement & Core Architecture

Traditional rule-based chatbots rely on rigid keyword matching (`if-else` cascades or fragile regex strings) which crumble under real-world human input containing spelling mistakes, contractions, inflections, or subtle context switches.

**StudyBuddy** solves this by engineering a complete classical Natural Language Processing (NLP) pipeline that transforms noisy conversational utterances into high-dimensional semantic vector spaces.

```mermaid
flowchart TD
    A["💬 User Query"] --> B["🔤 Preprocessing & Cleaning\n(Lowercasing, Contraction Expansion, Regex)"]
    B --> C["✂️ Tokenization\n(Whitespace & Punctuation Splitting)"]
    C --> D["🩹 Fuzzy Spell-Checking\n(Edit-distance matching against training vocab)"]
    D --> E["🛑 Stopword Filtering\n(Preserving question anchors: what, why, how)"]
    E --> F["🌱 Rule-Based Suffix Stemming\n(program, library, learn)"]
    F --> G["🔗 N-Gram Feature Extraction\n(Unigrams + Consecutive Bigrams)"]
    G --> H["📐 Sublinear TF-IDF Vectorization\n(Smooth IDF + L2 Normalization in NumPy)"]
    H --> I["🎯 Intent Scoring Engine\n(78% Cosine Similarity + 22% Jaccard Token Overlap)"]
    I --> J{"🧠 Context & Confidence Filter"}
    J -- "Confidence >= 0.28" --> K["🎉 Target Intent Matched\n(+ Topic Context Boost if applicable)"]
    J -- "Confidence < 0.28" --> L["⚠️ Context-Aware Fallback Handler\n(Helpful suggestions & query recovery)"]
    K --> M["📝 Response Generator\n(Session entity injection & context set)"]
    L --> M
    M --> N["✨ Output to User (Web / CLI)"]
```

---

## 🔄 Detailed 5-Step NLP Pipeline Workflow

### 1️⃣ Step 1: Design Conversation Flow (`src/conversation_flow.py`)
- **Modular OOP State Management**: The `ConversationSession` class encapsulates user dialogue state, maintaining `active_context`, turn counts, and extracted entities (`user_name`).
- **Contextual Filtering (`context_filter` & `context_set`)**: Follow-up intents require specific active contexts. For example:
  - Turn 1: *"Explain OOP"* &rarr; Bot sets context to `"oop_topic"`.
  - Turn 2: *"Give me an example"* &rarr; Bot resolves the example specifically for OOP rather than generic Python syntax.
- **Entity Detection**: Automatically detects conversational introductions (e.g., *"My name is Kasun"*) and dynamically personalizes future replies.

### 2️⃣ Step 2: Process User Input (`src/preprocessor.py`)
- **Contraction Expansion**: Normalizes informal spoken forms (`"what's"` &rarr; `"what is"`, `"can't"` &rarr; `"cannot"`, `"don't"` &rarr; `"do not"`).
- **Text Normalization**: Strips punctuation, non-alphanumeric noise, and standardizes whitespace.
- **Tokenization**: Splits cleaned sentences into discrete word tokens.

### 3️⃣ Step 3: Generate Appropriate Responses (`src/conversation_flow.py`)
- **Confidence Thresholding**: Enforces a strict minimum confidence threshold (`0.28`). Queries falling below this score trigger a courteous, guiding fallback message rather than hallucinating or guessing.
- **Dynamic Templating**: Injects remembered session state (e.g. `{user_name}`) into varied pre-authored response templates to ensure natural conversational flow.

### 4️⃣ Step 4: Classical NLP Pipeline Math (`src/intent_classifier.py`)
- **Stopword Filtering**: Removes high-frequency grammatical fluff (`"the"`, `"a"`, `"is"`) while retaining crucial question signifiers (`"what"`, `"how"`, `"why"`).
- **Rule-Based Suffix Stemming**: Normalizes inflected morphological forms into base lexical roots (`"programming"` &rarr; `"program"`, `"libraries"` &rarr; `"library"`).
- **Sublinear TF-IDF Formulation**:
  $$\text{TF}_{\text{sublinear}}(t, d) = 1 + \log(1 + \text{count}(t, d))$$
  $$\text{IDF}(t, D) = \log\left(\frac{1 + N}{1 + \text{DF}(t)}\right) + 1$$
- **Cosine Similarity with $L_2$ Normalization**:
  $$\text{Cosine Sim}(\vec{u}, \vec{v}) = \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \cdot \|\vec{v}\|_2}$$

### 5️⃣ Step 5: Performance & Robustness Enhancements
1. **Vocabulary-Guided Spell Checking**: Corrects typos against the domain vocabulary using character edit distance (`difflib`) before feature extraction (e.g., `"machne lerning"` &rarr; `"machine learning"`).
2. **Bigram Feature Extraction**: Preserves sequential word relationships (e.g., `"machine_learn"`, `"object_orient"`), preventing bag-of-words order loss.
3. **Hybrid Scoring Function**: Blends TF-IDF Cosine Similarity ($78\%$) with Jaccard Token Overlap ($22\%$) to safeguard against low-magnitude vectors on very short queries.
4. **Contextual Score Boosting**: Adds a $+0.15$ bias to candidates matching the active conversational thread.

---

## 📊 Evaluation & Benchmark Results

A quantitative evaluation comparing the **Baseline (Raw Unigram TF-IDF)** against the **Enhanced Production Pipeline (Step 5)** across 19 complex test cases:

| Metric | Baseline (Raw Unigrams) | Enhanced Pipeline (Step 5) | Improvement |
| :--- | :---: | :---: | :---: |
| 🎯 **Intent Classification Accuracy** | 89.5% (17 / 19) | **100.0% (19 / 19)** | **+10.5%** |
| 📈 **Average Match Confidence** | 57.7% | **83.7%** | **+26.0%** |
| ⚡ **Average Inference Latency** | 0.14 ms | **0.23 ms** | **Sub-millisecond** |
| 🩹 **Typo & Noise Resilience** | Weak (Scores drop < 0.25) | **High (Robust correction)** | **100% Recovery** |

### 📈 Benchmark Visualization
The automated benchmark generates a side-by-side performance chart comparing accuracy and confidence across models:

<p align="center">
  <img src="docs/performance_comparison.png" alt="Performance Comparison Benchmark" width="85%" style="border-radius: 8px; box-shadow: 0 4px 12px rgba(0,0,0,0.15);" />
</p>

---

## 🖥️ User Interfaces

### 1. Web GUI with Live NLP Inspector
The Flask web application provides a responsive, modern split-screen design:
- **Left Panel**: Conversational chat interface with quick prompt pills, typing animation, and session reset.
- **Right Panel (Live NLP Inspector)**: Real-time visual display showing:
  - Cleaned text & Raw tokens
  - Spell-corrected tokens
  - Stemmed roots & Filtered tokens
  - Extracted bigrams
  - Active context tag
  - Top 3 candidate intents with exact confidence percentage bars

### 2. Terminal CLI with Live Debug Trace
An interactive CLI for headless and command-line environments:
```bash
python cli_chat.py
```
- Type `/debug` to toggle the live NLP tokenization and vector trace on every message.
- Type `/reset` to clear dialogue history and context memory.
- Type `exit` or `quit` to leave the chat.

---

## 📁 Project Directory Structure

```text
AI Chatbot Application/
├── 📂 data/
│   └── intents.json                 # Structured intents, training patterns, responses & context tags
├── 📂 docs/
│   └── performance_comparison.png   # Benchmark performance comparison plot
├── 📂 src/
│   ├── __init__.py                  # Package initialization
│   ├── preprocessor.py              # NLPPreprocessor (cleaning, spellcheck, stemming, n-grams)
│   ├── intent_classifier.py         # TFIDFIntentClassifier (NumPy TF-IDF + Cosine + Jaccard)
│   └── conversation_flow.py         # ConversationSession & StudyBuddyChatbot OOP engine
├── 📂 static/
│   └── style.css                    # Modern CSS3 styling (glassmorphism & responsive layout)
├── 📂 templates/
│   └── index.html                   # Interactive web app + Live NLP Pipeline Inspector
├── 📄 app.py                        # Flask Web Application entry point
├── 📄 cli_chat.py                   # Terminal CLI Chatbot with interactive /debug mode
├── 📄 evaluate_performance.py       # Performance benchmarking & evaluation suite
├── 📄 Task6_NLP_Analysis.ipynb      # Step-by-step Jupyter Notebook experiment
├── 📄 requirements.txt              # Production dependencies
├── 📄 .gitignore                    # Git ignore file for Python & sensitive files
└── 📄 README.md                     # Comprehensive project documentation
```

---

## 🚀 Quick Start & Installation Guide

### Prerequisites
- **Python 3.10** or higher
- Git installed on your system

### 1. Clone the Repository
```bash
git clone https://github.com/RanithuDewage/AI-chatbot-application-v1.git
cd AI-chatbot-application-v1
```

### 2. Create and Activate a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🧪 Step-by-Step Execution Guide

### Option A: Launch the Web Application (Recommended)
```bash
python app.py
```
1. Open your browser and navigate to: **`http://127.0.0.1:5000`**
2. Interact with StudyBuddy and watch the **Live NLP Pipeline Inspector** update synchronously!

### Option B: Run the Terminal CLI
```bash
python cli_chat.py
```
*Tip: Type `/debug` to activate the detailed step-by-step vector trace!*

### Option C: Run the Performance Benchmark Suite
```bash
python evaluate_performance.py
```
*This benchmarks Baseline vs. Enhanced pipelines, prints detailed tabular metrics, and saves the chart to `docs/performance_comparison.png`.*

### Option D: Explore the Jupyter Notebook
```bash
jupyter notebook Task6_NLP_Analysis.ipynb
```

---

## 🛠️ Tech Stack & Engineering Standards

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10+** | Core programming language using clean OOP design patterns |
| **NumPy** | High-performance matrix mathematics for TF-IDF vectors & Cosine Similarity |
| **Flask** | Lightweight, production-ready REST API and web server |
| **Matplotlib** | Scientific data visualization for empirical model benchmarking |
| **HTML5 / CSS3 / JS** | Responsive, modern dual-pane web UI with real-time DOM updates |
| **Jupyter Notebook** | Exploratory data analysis, validation, and educational demonstrations |

---

## 👤 Author & Acknowledgments

Developed by **[Ranithu Dewage](https://github.com/RanithuDewage)**  
- 🐙 GitHub: [@RanithuDewage](https://github.com/RanithuDewage)
- 💼 Project: **AI Chatbot Application (`StudyBuddy`)**
- 🎓 Assessment: **Auspify Internship Assessment (Task 6 - Advanced)**

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=2,14,24&height=120&section=footer" width="100%" alt="Footer Banner" />
</p>
