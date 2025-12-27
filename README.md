# News Classification using Naïve Bayes

## Project Overview

This project classifies news articles into **Sports** and **Politics** using **Naïve Bayes**.

## Dataset

* File: `news_dataset.csv`
* Total samples: 100 news articles (50 Sports, 50 Politics)

## Preprocessing Steps

1. Convert text to lowercase
2. Remove punctuation, numbers, and extra spaces
3. Remove stopwords using NLTK
4. Apply lemmatization using WordNetLemmatizer

## Feature Extraction

* Technique: **TF-IDF Vectorization**
* Formula:
  [
  TF\text{-}IDF(t,d) = TF(t,d) \times \log\left(\frac{N}{DF(t)}\right)
  ]

## Model

* **Algorithm:** Multinomial Naïve Bayes
* Equation:
  [
  P(C|X) = \frac{P(X|C) \cdot P(C)}{P(X)}
  ]

## Train-Test Split

* 80% training, 20% testing
* Random state = 42

## Evaluation Metrics

1. Accuracy
2. Precision
3. Recall
4. F1-Score
5. Confusion Matrix

## Results

| Class        | Precision | Recall | F1-score | Support |
| ------------ | --------- | ------ | -------- | ------- |
| Sports       | 0.91      | 0.83   | 0.87     | 12      |
| Politics     | 0.78      | 0.88   | 0.82     | 8       |
| Accuracy     |           |        | 0.85     | 20      |
| Macro Avg    | 0.84      | 0.85   | 0.85     | 20      |
| Weighted Avg | 0.86      | 0.85   | 0.85     | 20      |


## Observation

* Politics class is classified slightly better due to distinctive keywords.

## Installation Steps (Windows)

1. Clone repo or download files

```bash
git clone https://github.com/fnnaeem1881/news-classification-naive-bayes
cd news_classification_naive_bayes
```

2. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Run the code

```bash
python naive_bayes_news.py
```

## Files

| File                  | Description                                             |
| --------------------- | ------------------------------------------------------- |
| `news_dataset.csv`    | Dataset of 100 news articles                            |
| `naive_bayes_news.py` | Python code for preprocessing, training, and evaluation |
| `requirements.txt`    | Required Python packages                                |
| `README.md`           | Project overview and instructions                       |

## GitHub Repository Structure

```
news-classification-naive-bayes/
├── news_dataset.csv
├── naive_bayes_news.py
├── requirements.txt
├── README.md
```

## References

1. [Scikit-learn MultinomialNB Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
2. [NLTK Documentation](https://www.nltk.org/)
