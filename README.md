# maven-fuzzy-factory-purchase-prediction
Predicting e-commerce purchase likelihood using Logistic Regression and website session behaviour.

Maven Fuzzy Factory: Website Purchase Conversion Prediction

1. Project Overview

This project applies machine learning to website purchase conversion prediction using data from Maven Fuzzy Factory.

The primary objective is to develop a classification model that identifies website sessions with a higher likelihood of resulting in a purchase.

Businesses invest in digital marketing to attract website visitors, but not every visitor converts into a customer. Understanding the characteristics of sessions associated with purchasing behaviour can help businesses improve their marketing decisions and allocate resources more effectively.

This project explores the use of Logistic Regression to distinguish between converting and non-converting website sessions, with particular attention to the challenges associated with imbalanced classification.

2. Business Problem

Website traffic does not necessarily translate into sales.

A business may receive thousands of website sessions daily, yet only a small proportion may result in purchases.

The challenge is to identify sessions that are more likely to convert, rather than treating all website visitors equally.

A predictive model can help identify potentially valuable sessions and provide insights into the characteristics associated with purchase conversion.

Project Objective

Develop a Logistic Regression model that predicts whether a website session will result in a purchase.

The prediction problem is formulated as binary classification:

- 1 – Converted: The website session resulted in a purchase.
- 0 – Not Converted: The website session did not result in a purchase.

3. Dataset Description

Two datasets were used for this project.

Website Sessions Dataset

"website_sessions.csv"

This dataset contains information about website sessions, including session identifiers and available acquisition, device and temporal characteristics.

Examples of relevant variables include:

- Website session identifiers
- UTM sources
- UTM campaigns
- UTM content
- Device type
- HTTP referrer
- Session date and time

Orders Dataset

"orders_mav.csv"

This dataset contains website purchase records.

It was used to identify sessions that resulted in purchases and construct the target variable.

Dataset Integration

The two datasets were combined using the common "website_session_id" identifier.

The resulting modelling dataset contains session-level observations and a binary conversion target.

The website pageviews dataset was excluded from this modelling exercise.

4. Data Preparation

The following preparation activities were performed:

1. Loaded the website sessions and orders datasets.
2. Examined the structure and available variables.
3. Identified the common session identifier.
4. Connected purchase records to their corresponding website sessions.
5. Created the binary "converted" target variable.
6. Prepared the predictor variables for machine learning.
7. Separated the predictor variables from the target variable.
8. Split the data into training and testing datasets.

The target variable was constructed from purchase records rather than being treated as an independent predictor.

This distinction is important because purchase information must not be supplied to the model as an input feature when predicting purchases.

5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand the dataset and identify patterns relevant to purchase conversion.

The analysis focused on:

- Distribution of converting and non-converting sessions.
- Class imbalance.
- Distribution of numerical variables.
- Categorical feature distributions.
- Website acquisition sources.
- Campaign characteristics.
- Device types.
- Temporal characteristics of website sessions.

Class Imbalance

The target variable exhibited significant class imbalance.

The training dataset contained approximately:

- 93.52% non-converting sessions.
- 6.48% converting sessions.

The test dataset contained approximately:

- 91.77% non-converting sessions.
- 8.23% converting sessions.

This imbalance presented an important modelling challenge.

A classifier that predominantly predicts the majority class could achieve relatively high accuracy while failing to identify purchasing sessions.

For this reason, accuracy alone was not considered sufficient for model evaluation.

6. Model Development

Logistic Regression was selected as the primary machine learning algorithm.

It is a supervised classification algorithm that estimates the probability of an observation belonging to a particular class.

Two models were initially developed.

6.1 Baseline Logistic Regression

The first model was trained without class weighting.

It served as the baseline for evaluating the effect of class imbalance handling.

The baseline model achieved:

Metric| Result
Accuracy| 91.77%
Precision| 0.00%
Recall| 0.00%
F1-score| 0.00%

The model classified all test observations as non-converting sessions.

Although its accuracy appeared relatively high, it failed to identify any purchasing sessions.

This demonstrated why accuracy can be misleading when dealing with imbalanced datasets.

6.2 Balanced Logistic Regression

The second model was developed using:

"class_weight='balanced'"

This option automatically adjusts the weights assigned to the different classes during training.

The objective was to reduce the tendency of the classifier to favour the majority class.

The balanced model achieved:

Metric| Result
Accuracy| 37.75%
Precision| 10.39%
Recall| 86.05%
F1-score| 18.53%

The balanced model substantially improved the detection of purchasing sessions.

It identified 6,697 out of 7,783 actual purchasing sessions in the test dataset.

This represented a recall of approximately 86.05%.

7. Model Evaluation

The models were evaluated using four primary classification metrics.

Accuracy

Measures the proportion of all predictions that were correct.

Precision

Measures the proportion of sessions predicted as converting that actually resulted in purchases.

Recall

Measures the proportion of actual purchasing sessions successfully identified by the model.

F1-score

Represents the harmonic mean of precision and recall.

Confusion Matrix

The confusion matrix of the balanced model was:

| Predicted Not Converted| Predicted Converted
Actual Not Converted| 29,008| 57,784
Actual Converted| 1,086| 6,697

Interpretation:

- True Negatives: 29,008
- False Positives: 57,784
- False Negatives: 1,086
- True Positives: 6,697

The model successfully identified most purchasing sessions but also generated a considerable number of false-positive predictions.

Model Comparison

Metric| Baseline| Balanced
Accuracy| 91.77%| 37.75%
Precision| 0.00%| 10.39%
Recall| 0.00%| 86.05%
F1-score| 0.00%| 18.53%

The balanced Logistic Regression was selected as the final model because identifying purchasing sessions was more important to the project's objective than achieving high accuracy by predominantly predicting the majority class.

8. Feature Importance and Interpretation

The coefficients of the selected Logistic Regression model were examined to understand the influence of the input variables on its predictions.

Logistic Regression coefficients indicate the direction and magnitude of the association between transformed input features and the log-odds of conversion.

- Positive coefficients indicate an association with higher predicted conversion odds.
- Negative coefficients indicate an association with lower predicted conversion odds.
- Larger absolute coefficients indicate stronger associations on the corresponding transformed feature scale.

Categorical variables were encoded, while numerical variables were scaled as part of the modelling preparation.

The coefficient analysis provides insight into the characteristics that contribute to the model's purchase predictions.

Feature importance should be interpreted as model-derived association rather than evidence of causation.

9. Final Model Selection

The Balanced Logistic Regression was retained as the final model.

Although additional experiments were considered, the original balanced model provided a strong recall-oriented baseline for the project's objective.

The final model configuration retained:

- Algorithm: Logistic Regression.
- Class weighting: Balanced.
- Classification threshold: 0.50.
- Target variable: "converted".

The trained model was saved using Joblib to allow subsequent loading and prediction without repeating the training process.

10. Model Deployment Readiness

The trained model and its associated evaluation results were saved for future use.

The saved model can be loaded using Joblib and supplied with new session observations that follow the same feature schema used during training.

Example:

import joblib

model = joblib.load(
    'final_balanced_logistic_regression.joblib'
)

probabilities = model.predict_proba(new_sessions)[:, 1]

predictions = model.predict(new_sessions)

The output provides:

- Predicted probability of purchase conversion.
- Predicted conversion class.

The current implementation is an offline prediction workflow and has not yet been integrated into a live website.

11. Limitations

Several limitations should be considered when interpreting the results.

Limited behavioural information

The website pageviews dataset was excluded.

Consequently, the model does not use detailed browsing behaviour such as product views, cart interactions or the sequence of pages visited.

Low precision

The selected model achieved approximately 10.39% precision.

This indicates that a substantial proportion of sessions predicted as potential purchases did not actually convert.

Class imbalance

Despite class weighting, the dataset remains highly imbalanced, and the model demonstrates a trade-off between detecting purchasing sessions and avoiding false-positive predictions.

Real-time prediction

The current model uses available session-level information and does not continuously update predictions as a visitor interacts with the website.

A real-time implementation would require an appropriate event collection and prediction pipeline.

12. Recommendations and Future Improvements

Potential future improvements include:

1. Incorporating website pageview and product interaction data.
2. Developing a real-time prediction system that updates conversion probabilities during an active session.
3. Investigating probability calibration.
4. Exploring additional classification algorithms.
5. Improving precision while maintaining an acceptable level of recall.
6. Evaluating model performance across different acquisition channels and device categories.
7. Monitoring model performance as website traffic and customer behaviour change.

13. Conclusion

This project demonstrates how machine learning can be applied to website purchase conversion prediction.

The initial baseline Logistic Regression struggled to identify the minority purchasing class because of the significant class imbalance.

Introducing class weighting substantially improved the model's ability to detect purchasing sessions.

The final Balanced Logistic Regression achieved 86.05% recall, successfully identifying 6,697 of the 7,783 actual purchasing sessions in the test dataset.

Although the model generated a considerable number of false positives, it provides a useful foundation for further development of website conversion prediction systems.

The project also highlights the importance of selecting appropriate evaluation metrics and considering the business objective when developing machine learning models.

14. Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
---

Project: Maven Fuzzy Factory Website Purchase Conversion Prediction

Approach: Supervised Machine Learning – Binary Classification

Final Algorithm: Balanced Logistic Regression
