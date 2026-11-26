import os
import time
import matplotlib.pyplot as plt
import numpy as np
from src.preprocessor import NLPPreprocessor
from src.intent_classifier import TFIDFIntentClassifier


# Evaluation benchmark dataset covering standard queries, phrased variations, and typos
TEST_CASES = [
    ("hello there", "greeting", "general"),
    ("good morning bot", "greeting", "general"),
    ("who are you and how do you work", "bot_identity", "general"),
    ("what is object oriented programming", "oop_concepts", "general"),
    ("explain the four pillars of oop", "oop_concepts", "general"),
    ("give an example", "oop_followup", "oop_topic"),
    ("explain natural language processing basics", "nlp_fundamentals", "general"),
    ("how does tokenization and stemming work", "nlp_fundamentals", "general"),
    ("what is tf-idf and cosine similarity", "tfidf_explanation", "general"),
    ("how do we measure text similarity", "tfidf_explanation", "general"),
    ("supervised vs unsupervised machine learning", "machine_learning", "general"),
    ("what is machne lerning", "machine_learning", "general"),          # Typo test
    ("explain pythn libraries for data science", "python_libraries", "general"),  # Typo test
    ("which packages are used in this project", "python_libraries", "general"),
    ("how to prepare for an ai internship", "internship_advice", "general"),
    ("what do interviewers look for in a portfolio", "internship_advice", "general"),
    ("what questions can i ask you", "capabilities_help", "general"),
    ("thanks a lot for the explanation", "gratitude", "general"),
    ("goodbye see you later", "goodbye", "general"),
]


def evaluate_models(intents_path: str = "data/intents.json") -> None:
    # 1. Baseline Classifier: No stemming, no spellcheck, no bigrams, no hybrid boost
    baseline_prep = NLPPreprocessor(use_stemming=False, remove_stopwords=False)
    baseline_clf = TFIDFIntentClassifier(preprocessor=baseline_prep)
    baseline_clf.load_intents(intents_path)

    # 2. Enhanced Classifier (Step 5): Stemming + Stopwords + Spellcheck + Bigrams + Context
    enhanced_prep = NLPPreprocessor(use_stemming=True, remove_stopwords=True)
    enhanced_clf = TFIDFIntentClassifier(preprocessor=enhanced_prep)
    enhanced_clf.load_intents(intents_path)

    base_correct = 0
    enh_correct = 0
    base_confidences = []
    enh_confidences = []
    latencies_ms = []

    print("=" * 82)
    print(f"{'QUERY':<42} | {'EXPECTED':<18} | {'BASE':<6} | {'ENHANCED':<8}")
    print("=" * 82)

    for query, expected_tag, context in TEST_CASES:
        # Baseline prediction
        b_res = baseline_clf.predict(query, active_context=None, use_enhancements=False)
        b_ok = b_res["intent"] == expected_tag and b_res["confidence"] >= 0.28
        if b_ok:
            base_correct += 1
        base_confidences.append(b_res["confidence"])

        # Enhanced prediction
        t0 = time.perf_counter()
        e_res = enhanced_clf.predict(query, active_context=context, use_enhancements=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        e_ok = e_res["intent"] == expected_tag and e_res["confidence"] >= 0.28
        if e_ok:
            enh_correct += 1
        enh_confidences.append(e_res["confidence"])

        b_status = f"{b_res['confidence']:.2f}" + ("*" if b_ok else " ")
        e_status = f"{e_res['confidence']:.2f}" + ("*" if e_ok else " ")
        print(f"{query[:40]:<42} | {expected_tag:<18} | {b_status:<6} | {e_status:<8}")

    total = len(TEST_CASES)
    base_acc = (base_correct / total) * 100
    enh_acc = (enh_correct / total) * 100
    avg_base_conf = float(np.mean(base_confidences)) * 100
    avg_enh_conf = float(np.mean(enh_confidences)) * 100
    avg_latency = float(np.mean(latencies_ms))

    print("=" * 82)
    print(f"Baseline Accuracy : {base_correct}/{total} ({base_acc:.1f}%) | Avg Confidence: {avg_base_conf:.1f}%")
    print(f"Enhanced Accuracy : {enh_correct}/{total} ({enh_acc:.1f}%) | Avg Confidence: {avg_enh_conf:.1f}%")
    print(f"Average Inference Latency: {avg_latency:.2f} ms per query")
    print("=" * 82)

    # Save visual comparison chart for documentation
    os.makedirs("docs", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Subplot 1: Accuracy & Mean Confidence Comparison
    metrics = ["Intent Accuracy (%)", "Mean Confidence (%)"]
    baseline_vals = [base_acc, avg_base_conf]
    enhanced_vals = [enh_acc, avg_enh_conf]

    x = np.arange(len(metrics))
    width = 0.32

    rects1 = axes[0].bar(x - width / 2, baseline_vals, width, label="Baseline (Raw TF-IDF)", color="#94a3b8")
    rects2 = axes[0].bar(x + width / 2, enhanced_vals, width, label="Enhanced (Step 5 Pipeline)", color="#2563eb")

    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Step 5: Baseline vs. Enhanced NLP Pipeline")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].set_ylim(0, 115)
    axes[0].legend(loc="upper right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for rect in rects1 + rects2:
        h = rect.get_height()
        axes[0].annotate(
            f"{h:.1f}%",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # Subplot 2: Per-query confidence gain on tricky / typo queries
    sample_indices = [3, 5, 7, 11, 12, 14]
    sample_labels = [
        "OOP Pillars",
        "Context Followup",
        "Token/Stemming",
        "Typo: machne",
        "Typo: pythn",
        "Internship Prep",
    ]
    b_sample = [base_confidences[i] * 100 for i in sample_indices]
    e_sample = [enh_confidences[i] * 100 for i in sample_indices]

    y_pos = np.arange(len(sample_labels))
    axes[1].barh(y_pos - 0.18, b_sample, height=0.35, label="Baseline", color="#94a3b8")
    axes[1].barh(y_pos + 0.18, e_sample, height=0.35, label="Enhanced", color="#10b981")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sample_labels)
    axes[1].set_xlabel("Confidence Score (%)")
    axes[1].set_title("Confidence Score on Challenging & Typo Queries")
    axes[1].set_xlim(0, 105)
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    chart_path = os.path.join("docs", "performance_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved evaluation plot to: {chart_path}")


if __name__ == "__main__":
    evaluate_models()
