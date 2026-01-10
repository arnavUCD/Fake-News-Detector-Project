# 📰 Fake-News-Detector-Project
An end-to-end fake news detection system using TF-IDF + Logistic Regression and a DistilBERT transformer to analyze news articles and output probability-based credibility scores. Trained on a large Kaggle dataset, the system achieves ~99% accuracy.

---

## 🚀 Overview

This project is an end-to-end **Fake News Classification System** designed to identify misinformation in online news articles using natural language processing and machine learning.

It combines a strong **classical NLP baseline** with a **modern Transformer-based model** to analyze real-world news content and assign credibility scores rather than only binary labels.

The system outputs:
- A probability score between 0 and 1  
- A mapped credibility label: Likely Fake, Uncertain, or Likely Real  

This design supports nuanced interpretation and ethical use.

---

## 🎯 Key Features

- Dual-model architecture (TF-IDF baseline + DistilBERT transformer)  
- Probability-based credibility scoring  
- Full preprocessing and data-cleaning pipeline  
- Detailed evaluation with multiple metrics  
- Explainability through TF-IDF feature analysis  
- High-performance NLP system (~99% accuracy)

---

## 🗂 Dataset

- **Source:** Kaggle Fake and Real News Dataset  
- **Size:** ~44,000 articles  
- **Content:** Real and fabricated news articles across multiple topics  

### Processing
- Merged title and article body  
- Removed duplicates and empty entries  
- Standardized and normalized text  
- Train / validation / test split (80 / 10 / 10)

---

## 🧪 Models Implemented

### 🔹 Baseline Model — TF-IDF + Logistic Regression

This model converts articles into weighted word-frequency vectors and applies logistic regression for classification. It is highly interpretable, efficient, and serves as a strong benchmark for classical NLP systems.

- **Validation accuracy:** ~98.8%

Used for:
- Feature importance analysis  
- Model interpretability  
- Baseline performance comparison  

---

### 🔹 Transformer Model — DistilBERT + Logistic Regression

This model uses pretrained DistilBERT to generate contextual embeddings that capture semantics, tone, and structure. A logistic regression classifier is trained on top of these embeddings.

- **Validation accuracy:** ~99.1%  
- **Test accuracy:** ~99.0%

This model performed better on ambiguous, misleading, and stylistically complex articles.

---

## 📊 Results Summary

### Baseline (TF-IDF)
- Accuracy: 98.79%  
- Precision: 98.38%  
- Recall: 99.11%  
- F1 Score: 98.74%

### DistilBERT
- Accuracy: 99.00%  
- Precision: 98.96%  
- Recall: 99.16%  
- F1 Score: 99.06%

**Key observations:**
- Transformer model generalizes better to deceptive writing styles  
- Most errors occurred on sensational real articles or professionally written fake ones  

---

## 🧠 Credibility Scoring Framework

Instead of forcing strict binary labels, the system outputs a probability-based credibility score.

This enables:
- Reduced overconfidence  
- Better interpretability  
- Flexible thresholding  
- More responsible real-world deployment

Predictions are mapped into:
- Likely Fake  
- Uncertain  
- Likely Real  

---

## ⚙️ Tech Stack

- Python  
- scikit-learn  
- HuggingFace Transformers  
- PyTorch  
- pandas, NumPy  
- matplotlib, seaborn  
- Jupyter Notebook, VS Code  

---

## 🔮 Future Improvements

- Full fine-tuning of Transformer models  
- Support for satire and partially misleading content  
- Headline-only and short-text predictions  
- Explainability tools (SHAP, attention visualization)  
- Real-time API or web deployment  
- Multilingual fake news detection  

---

## ⚠️ Ethical Considerations

Fake news detection systems have serious social implications. This project emphasizes:

- Credibility scoring instead of absolute claims  
- Explicit uncertainty handling  
- Decision support rather than automated judgment  

The system is designed to assist humans, not replace them.

---

## ⭐ Why This Project Matters

This project demonstrates the full modern machine learning workflow:

- Data preprocessing  
- Feature engineering  
- Baseline modeling  
- Transformer integration  
- Performance benchmarking  
- Error analysis  
- Ethical framing  

It reflects how real-world NLP systems are designed, evaluated, and improved.



