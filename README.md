# 📘 Sentiment Analysis with Logistic Regression

---

## 🔹 Project Overview

This project implements a **Logistic Regression model from scratch** to perform **sentiment analysis on tweets**.

The goal is to classify a tweet as:

- **Positive (1)**
- **Negative (0)**

---

## 🔹 Objectives

- Build a complete NLP pipeline
- Implement logistic regression **without using ML libraries**
- Understand feature extraction from text
- Train and evaluate a sentiment classifier
- Perform error analysis

---

## 🔹 Dataset

We use the **NLTK Twitter Samples dataset**:

- 5,000 positive tweets
- 5,000 negative tweets

### 📊 Data Split

| Dataset  | Size  |
| -------- | ----- |
| Training | 8,000 |
| Testing  | 2,000 |

---

## 🔹 Installation & Setup

### Install dependencies

```python
import nltk
nltk.download('twitter_samples')
nltk.download('stopwords')
```

## 🔹 Project Structure

```text
├── Sentiment_Analysis_on_Tweets_LR.ipynb
├── utils.py
│   ├── process_tweet()
│   ├── build_freqs()
└── README.md
```

## 🔹 Key Components

## 1. Text Preprocessing

Tweets are cleaned using:

- Lowercasing
- Removing stopwords
- Removing punctuation
- Stemming words

```python
process_tweet(tweet)
```

## 2. Frequency Dictionary

We construct a **frequency dictionary** that maps each _(word, label)_ pair to the number of times it appears in the dataset.

### Definition

$$
\text{freqs}[(\text{word}, \text{label})] = \text{count}
$$

### Interpretation

- Each word is counted **separately for positive and negative classes**
- This allows us to capture how strongly a word is associated with each sentiment

### Example

- ("happy", 1) → 120 → appears 120 times in positive tweets
- ("happy", 0) → 15 → appears 15 times in negative tweets

---

## 3. Feature Extraction

Each tweet is converted into a **numerical feature vector**:

$$
x = [1,\ \text{positive\-score},\ \text{negative\-score}]
$$

### Components

- **Bias term (1):** Allows the model to learn an intercept
- **Positive score:**  
  Sum of frequencies of words associated with label = 1
- **Negative score:**  
  Sum of frequencies of words associated with label = 0

### Key Idea

- We reduce an entire tweet into just **two meaningful features**
- This is a **bag-of-words frequency-based representation**

---

## 4. Logistic Regression Model

### Hypothesis Function

$$
h\_\theta(x) = \sigma(\theta^T x)
$$

Where:

- $( \theta $): weight vector
- $( x $): feature vector
- $( \theta^T x $): linear combination (logits)

---

### Sigmoid Function

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

### Properties

- Output range: **(0, 1)**
- Interpreted as a **probability**
- Smooth and differentiable (important for optimization)

---

## 5. Cost Function (Log Loss)

$$
J(\theta) =
-\frac{1}{m}
\sum\_{i=1}^{m}
\left[
y^{(i)} \log(h^{(i)}) +
(1 - y^{(i)}) \log(1 - h^{(i)})
\right]
$$

### Key Points

- Measures how well predictions match true labels
- Penalizes **confident wrong predictions heavily**
- Always **non-negative**

---

## 6. Gradient Descent

### Update Rule

$$
\theta = \theta - \frac{\alpha}{m} X^T (h - y)
$$

Where:

- $( \alpha $): learning rate
- $( m $): number of training examples
- $( X $): feature matrix
- $( h $): predictions
- $( y $): true labels

### Intuition

- Adjust weights to **reduce prediction error**
- Iteratively moves toward **minimum cost**

---

## 🔹 Training the Model

- Feature matrix:

$$
  X \in \mathbb{R}^{8000 \times 3}
$$

- Labels:

$$
  Y \in \mathbb{R}^{8000 \times 1}
$$

- Optimization:
  - Gradient descent applied over multiple iterations

---

## 🔹 Results

- **Final Cost:** ~0.24
- **Accuracy:** ~99.6%

---

## 🔹 Example Predictions

```python
"I am happy" → 0.518
"I am bad" → 0.494
"great great great" → 0.546
```

## 🔹 Model Evaluation

### Accuracy Formula

$$
\text{Accuracy} =
\frac{\text{Correct Predictions}}{\text{Total Samples}}
$$

### Interpretation

- Measures proportion of correctly classified tweets
- Simple but effective metric for balanced datasets

---

## 🔹 Error Analysis

### Common Failure Cases

- Neutral tweets
- Sarcasm
- Mixed sentiment
- Rare or unseen words

### Example

> "off to the park to get some sunlight :)"

- **Actual:** Positive
- **Predicted:** Negative

### Why?

- Lacks strong sentiment words in training vocabulary

---

## 🔹 Key Insights

- Words carry strong sentiment signals
- Frequency-based features are surprisingly powerful
- Logistic regression performs very well on this task
- Simple models can achieve high accuracy

---

## 🔹 Limitations

- Ignores word order (**Bag-of-Words assumption**)
- Cannot detect sarcasm
- No contextual understanding
- Limited representation power

---

## 🔹 Future Improvements

- Use **TF-IDF** instead of raw counts
- Add **n-grams** (bigrams, trigrams)
- Use **word embeddings** (Word2Vec, GloVe)
- Apply **deep learning models** (LSTM, Transformers)

---

## 🔹 Conclusion

This project demonstrates a complete pipeline:

$$
\text{Text} \rightarrow \text{Feature Extraction} \rightarrow \text{Logistic Regression}
$$

Despite its simplicity, this approach achieves **~99.6% accuracy** on sentiment classification.

---

## 🔹 Author Notes

This notebook serves as:

- A **learning resource** for foundational ML concepts
- A **reference guide** for logistic regression
- A **starting point** for more advanced NLP techniques

---

## ✅ Key Takeaways

- Transforming text into meaningful features is critical
- Logistic regression is a powerful baseline model
- Understanding the math improves implementation clarity
- Simple approaches can yield strong results when applied correctly
