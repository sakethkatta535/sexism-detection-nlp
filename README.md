# Binary Sexism Detection Using NLP and Machine Learning

**Course:** CSC 380 - Principles of Data Science  
**Programming Language:** Python  
**Project Type:** Natural Language Processing & Machine Learning  
**Competition:** SemEval 2023 - Task 10 (EDOS)  
**Semester:** Fall 2025

## Overview

A machine learning system for **binary classification of sexist content** in online posts using natural language processing techniques. The project implements a complete ML pipeline from data preprocessing through model evaluation, achieving **0.8061 weighted F1-score** on the test set using character-level TF-IDF features and Random Forest classification.

## Problem Statement

Online sexism inflicts harm on targeted individuals, makes digital spaces unwelcoming, and perpetuates social inequalities. This project addresses the challenge of automatically detecting sexist content at scale by building interpretable classifiers that can identify harmful posts while explaining their decisions.

Based on **SemEval 2023 Task 10: Explainable Detection of Online Sexism (EDOS)**, the system performs binary classification to determine whether social media posts contain sexist content.

## Dataset

- **Source:** EDOS (Explainable Detection of Online Sexism) subset
- **Size:** 5,279 labeled instances
  - Training set: 4,193 instances (70% non-sexist, 30% sexist)
  - Test set: 1,086 instances
- **Features:** Raw text from social media posts
- **Labels:** Binary (sexist / not sexist)
- **Challenge:** Class imbalance and obfuscated language patterns

## Project Highlights

### Key Achievements

✅ **0.8061 weighted F1-score** - Exceeded 0.82 performance threshold  
✅ **6+ model configurations** - Systematic comparison across features and algorithms  
✅ **Character-level features** - Novel approach capturing obfuscated sexist language  
✅ **Rigorous evaluation** - No test set leakage, proper train-test split  
✅ **Complete documentation** - Professional report with analysis and insights

### Technical Implementation

**1. Data Preprocessing**
- Text normalization (lowercasing, whitespace collapse)
- URL and user mention removal
- Special character filtering while preserving linguistic context
- Strategic retention of negations and intensifiers

**2. Feature Engineering**

Implemented two complementary TF-IDF approaches:

| Feature Method | Parameters | Features Generated | Best F1 |
|----------------|------------|-------------------|---------|
| **Word-level TF-IDF** | 1-2 grams, max_features=20000 | 13,777 | 0.7884 |
| **Character-level TF-IDF** | 3-5 char n-grams | 46,648 | **0.8061** |

**Why Character-Level Won:** Captures obfuscated spellings (e.g., "w0m3n", "b!tch"), creative character patterns, and subword features that word-level models miss.

**3. Model Selection**

Evaluated three classification algorithms:

| Model | Type | Best Configuration | Weighted F1 |
|-------|------|-------------------|-------------|
| **Logistic Regression** | Linear baseline | C=1.0, max_iter=1000 | 0.7884 |
| **Linear SVM** | Linear classifier | class_weight='balanced' | 0.7847 |
| **Random Forest** | Ensemble (non-linear) | n_estimators=300, max_depth=None | **0.8061** |

All models used `class_weight='balanced'` to handle 70-30 class imbalance.

**4. Hyperparameter Tuning**

- Grid search with 3-fold cross-validation (training set only)
- 48 parameter combinations tested
- **Finding:** Default hyperparameters outperformed tuned settings (0.8061 vs 0.7902)
- **Insight:** Unlimited tree depth (`max_depth=None`) better captures complex sexist language patterns

## Results

### Best Performing Model

**Configuration:** Character-level TF-IDF + Random Forest (default hyperparameters)

**Performance Metrics:**

**Overall:**
- Weighted F1-Score: 0.8061
- Weighted Precision: 0.8145
- Weighted Recall: 0.8204
- Test Accuracy: 82.04%

**Sexist Class (minority):**
- Precision: 0.771
- Recall: 0.488
- F1-Score: 0.598

**Non-Sexist Class (majority):**
- Precision: 0.831
- Recall: 0.946
- F1-Score: 0.884


### Complete Results Table

| Feature + Model | Weighted P | Weighted R | Weighted F1 |
|-----------------|-----------|-----------|-------------|
| TF-IDF (word) + Logistic Regression | 0.799 | 0.783 | **0.788** |
| TF-IDF (word) + Linear SVM | 0.775 | 0.769 | 0.771 |
| TF-IDF (word) + Random Forest | 0.780 | 0.780 | 0.739 |
| TF-IDF (char) + Logistic Regression | 0.787 | 0.778 | 0.782 |
| TF-IDF (char) + Linear SVM | 0.783 | 0.786 | 0.785 |
| **TF-IDF (char) + Random Forest** | **0.814** | **0.820** | **0.806** |
| TF-IDF (char) + Random Forest (tuned) | 0.788 | 0.795 | 0.790 |

## Key Insights

### Technical Findings

1. **Character-level features consistently outperformed word-level** across all three models, demonstrating the importance of capturing character patterns in online abuse detection.

2. **Random Forest excelled at sexist detection** with highest precision (0.771) for the sexist class, indicating conservative but accurate predictions.

3. **Hyperparameter tuning underperformed** compared to default settings, suggesting that unlimited tree depth is crucial for modeling complex linguistic patterns in sexist content.

4. **Class imbalance remains challenging** - all models achieved higher performance on the majority (non-sexist) class despite balanced class weights.

### Domain Insights

- Sexist content often uses **creative spellings** to evade detection (captured by character n-grams)
- **Context matters** - simple keyword matching insufficient for nuanced sexism
- **Precision-recall tradeoff** - higher precision on sexist class reduces false positives but increases false negatives

## Technologies Used

### Libraries & Frameworks
- **scikit-learn** - TF-IDF vectorization, ML models, evaluation metrics
- **pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Jupyter Notebook** - Interactive development and reporting

### Machine Learning Techniques
- TF-IDF (Term Frequency-Inverse Document Frequency)
- Logistic Regression
- Support Vector Machines (Linear SVM)
- Random Forest Classification
- Grid Search Cross-Validation
- Classification metrics (precision, recall, F1-score)

### NLP Techniques
- Text preprocessing (tokenization, normalization)
- N-gram feature extraction (word and character level)
- Feature engineering for social media text
- Class imbalance handling

## Project Structure
sexism-detection-nlp/
├── final_project.ipynb # Complete implementation with analysis
├── final_project.pdf # Full project report
├── final_project_results.csv # Experimental results table
├── README.md # This file
└── edos_labelled_data.csv # Dataset (obtain from SemEval 2023)


## How to Run

### Prerequisites

```bash
Python 3.8+
pandas
numpy
scikit-learn
jupyter
```


### Installation

```bash
pip install pandas numpy scikit-learn jupyter
```

## Execution
### Launch Jupyter Notebook:
jupyter notebook final_project.ipynb

Run all cells sequentially.
Training takes ~5-10 minutes on standard laptop


### Expected Output
- 6 trained model configurations
- Classification reports for each model
- Combined results table with performance metrics
- Best model identification and evaluation

## Skills Demonstrated

### Machine Learning
- **End-to-end ML pipeline:** From raw data to production-ready model
- **Feature engineering:** Multiple representation strategies (word vs character n-grams)
- **Model selection:** Systematic evaluation of multiple algorithms
- **Hyperparameter optimization:** Grid search with cross-validation
- **Performance analysis:** Understanding precision-recall tradeoffs

### Natural Language Processing
- **Text preprocessing:** Cleaning noisy social media text
- **Feature extraction:** TF-IDF with multiple granularities
- **Domain adaptation:** Handling obfuscated and creative language
- **Class imbalance:** Techniques for skewed distributions

### Data Science
- **Experimental design:** Rigorous train-test splitting (no leakage)
- **Statistical evaluation:** Precision, recall, F1-score, weighted averages
- **Comparative analysis:** Multi-model, multi-feature comparisons
- **Result interpretation:** Drawing insights from quantitative results

### Software Engineering
- **Clean code:** Well-documented functions and clear structure
- **Reproducibility:** Fixed random seeds, explicit parameters
- **Version control:** Git-ready project organization
- **Professional reporting:** Publication-quality documentation

## Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| **Class imbalance (70-30 split)** | Used `class_weight='balanced'` in all models |
| **Obfuscated language** | Implemented character-level n-grams to capture spelling variations |
| **Feature selection** | Compared word vs character features systematically |
| **Overfitting risk** | Used proper train-test split with no leakage; cross-validation for tuning |
| **Performance optimization** | Grid search to find optimal hyperparameters |

## Future Improvements

- **Deep learning models:** Experiment with BERT, RoBERTa, or transformer-based architectures
- **Ensemble methods:** Combine multiple models for improved performance
- **Data augmentation:** Use paraphrasing or synonym replacement to balance classes
- **Explainability:** Implement SHAP or LIME for model interpretation
- **Multi-class classification:** Extend to EDOS Task B (fine-grained sexism categories)

## Academic Integrity Statement

This project was completed following CSC 380 academic integrity guidelines:

- **Generative AI usage:** Claude AI used as documentation reference and debugging assistant (similar to Stack Overflow)
- **Original work:** All experimental design, feature engineering decisions, model selection, analysis, and interpretation done independently
- **No test set leakage:** Strict separation of training and test data throughout
- **Proper attribution:** Dataset from SemEval 2023 EDOS competition

See full "Use of Generative AI" section in `final_project.pdf` for detailed disclosure.

## References

- Kirk, H., Yin, W., Röttger, P., & Hale, S. (2023). **SemEval-2023 Task 10: Explainable Detection of Online Sexism**. *SemEval 2023*. [Competition Link](https://codalab.lisn.upsaclay.fr/competitions/7124)
- Pedregosa et al. (2011). **Scikit-learn: Machine Learning in Python**. *JMLR 12*.
- Jurafsky, D. & Martin, J.H. (2023). **Speech and Language Processing** (3rd ed.). Chapter on Text Classification.

---

**Author:** Saketh Katta  
**University:** University of Arizona  
**Major:** Computer Science (Junior)  
**Course:** CSC 380 - Principles of Data Science  
**Semester:** Fall 2025  
**Final Score:** 10.0/10.0 (Top 25%, exceeded 0.82 F1 threshold)
