# 🧠 Explainable Mental Health Misinformation Detection System

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python\&logoColor=white)
![Model](https://img.shields.io/badge/Model-BioClinicalBERT-0B5CAD)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFB000?logo=huggingface\&logoColor=black)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn\&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-82.99%25-brightgreen)
![F1 Score](https://img.shields.io/badge/F1%20Score-82.89%25-blue)
![Status](https://img.shields.io/badge/Status-Under%20Development-orange)

## 📌 Project Overview

The Explainable Mental Health Misinformation Detection System is a Final Year Capstone Project designed to identify whether a mental health claim is:

* ✅ True
* ❌ False
* ⚠️ Misleading

Unlike traditional mental health systems that focus on depression or anxiety diagnosis, this project focuses on detecting misinformation related to mental health treatments, therapies, medications, stigma, PTSD, bipolar disorder, schizophrenia, suicide awareness, and general mental health topics.

The system uses BioClinicalBERT, a healthcare-focused transformer model, fine-tuned on a custom mental health misinformation dataset.

---

## 🎯 Problem Statement

Mental health misinformation spreads rapidly across social media, online forums, blogs, and messaging platforms.

Examples include:

❌ "Mental illness is weakness"

❌ "Antidepressants instantly cure depression"

⚠️ "Meditation alone cures severe depression"

Such claims can mislead vulnerable individuals and discourage evidence-based treatment.

This project aims to build an intelligent system capable of automatically identifying and classifying such claims while providing transparency and explainability.

---

## ✨ Features

* Mental Health Misinformation Detection
* Three-Class Classification:

  * True
  * False
  * Misleading
* BioClinicalBERT Fine-Tuning
* Explainable AI Support (LIME)
* Retrieval-Augmented Generation (RAG)
* Federated Learning Integration (Under Development)
* FastAPI Backend Integration (Planned)
* Multimodal Architecture Support (Future)

---

## 🧪 Sample Predictions

### Example 1

Input:

```text
Mental illness is weakness
```

Output:

```json
{
  "label": "False"
}
```

### Example 2

Input:

```text
Therapy can help treat depression
```

Output:

```json
{
  "label": "True"
}
```

### Example 3

Input:

```text
Meditation alone cures severe depression
```

Output:

```json
{
  "label": "Misleading"
}
```

---

## 📊 Model Performance

| Metric              | Score  |
| ------------------- | ------ |
| Validation Accuracy | 86.5%  |
| Validation F1 Score | 86.5%  |
| Test Accuracy       | 82.99% |
| Test F1 Score       | 82.89% |

The model was trained using BioClinicalBERT and evaluated on a held-out test dataset.

---

## 📥 Model Download

The trained model is intentionally excluded from GitHub because it exceeds GitHub file size limitations.

Download the trained model from:

https://drive.google.com/drive/folders/1ZxxanQU9DfWfQiiN69-xqrwGak588pMn?usp=sharing

After downloading, place the folder:

mental_health_classifier

inside:

backend/ml/

Final path:

backend/ml/mental_health_classifier/

---

## 👨‍💻 Contributors

| Role          | Name                        |
| ------------- | --------------------------- |
| Project Owner | Soham Kesarkar              |
| Project Type  | Final Year Capstone Project |

---
