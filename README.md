 # Amazon Fine Food Reviews – Sentiment Analysis

# Project Overview

This project focuses on analyzing Amazon Fine Food Reviews using Natural Language Processing (NLP) and Machine Learning techniques.

The objective is to build a machine learning model that predicts the rating of a customer review based on its text.

A Streamlit web application allows users to enter reviews and receive predictions.

# Dataset

# Dataset: Amazon Fine Food Reviews

# Source: "Kaggle – Amazon Fine Food Reviews" (https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

Dataset contains approximately 568,454 customer reviews collected over multiple years.

# Important columns:

- Score
- Summary
- Text
- UserId
- ProductId
- Time

# Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Natural Language Processing
- TF-IDF Vectorization
- Scikit-learn
- Machine Learning
- Streamlit
- Joblib
- Jupyter Notebook

# Project Workflow

1. Data collection and loading
2. Data cleaning and preprocessing
3. Exploratory Data Analysis
4. Text preprocessing
5. Tokenization and normalization
6. Bag of Words and TF-IDF
7. Model training
8. Hyperparameter tuning
9. Model evaluation
10. Error analysis
11. Final model selection
12. Model serialization
13. Streamlit application development

# Machine Learning Models

# Models explored:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier
- Decision Tree
- Random Forest

Models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

# Application Features

- Single review prediction
- Multiple review prediction
- Predicted rating
- Sentiment category
- CSV download for batch predictions

# How to Run

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project

cd Amazon-Sentiment-Analysis

3. Install dependencies

pip install -r requirements.txt

4. Run the application

streamlit run app.py

Sentiment Mapping

For the optional three-class sentiment display:

- Rating 1–2: Negative
- Rating 3: Neutral
- Rating 4–5: Positive

This mapping is based on the review rating, not manually annotated sentiment labels.

Project Results

Add your actual model evaluation results here after final model selection.

Model| Accuracy| Macro F1-score
Naive Bayes| Add result| Add result
Logistic Regression| Add result| Add result
Linear SVM| Add result| Add result
Decision Tree| Add result| Add result
Random Forest| Add result| Add result

Note: Clearly mention which models were trained on the full dataset and which were trained on the 20K sample. Do not compare these experiments as if they used identical training data.

# Future Improvements

- Improve model performance
- Experiment with advanced NLP techniques
- Add model monitoring
- Deploy the application to a cloud platform

# Author

 Vamsi