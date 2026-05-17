# Heart Disease Prediction using Machine Learning

## Project Overview

This project builds a machine learning model to predict whether a person has heart disease based on health-related features. It follows a complete ML workflow including data preprocessing, pipelining, model training, evaluation, and saving the final model.

The project is implemented using Python and scikit-learn.

## Dataset

The dataset includes features like age, cholesterol, blood pressure, heart rate, exercise hours, smoking, alcohol intake, and others.

The target column is heart disease, which indicates whether the person has heart disease or not.

## Workflow

- Data loading from CSV file
- Data cleaning (handling missing values, fixing data types, removing extra spaces, removing duplicates)
- Splitting data into features (X) and target (y)
- Identifying numerical and categorical columns
- Building preprocessing pipeline using ColumnTransformer
- Applying scaling for numerical data and encoding for categorical data
- Training multiple machine learning models
- Evaluating models using accuracy and cross-validation
- Selecting the best model
- Saving the final pipeline using joblib
- Models Used
- Logistic Regression
- Random Forest Classifier
- Final Model (Random Classifier)

The final model is saved as a complete pipeline including preprocessing and the trained model. This allows direct prediction on raw input data without manual preprocessing.

The model is stored inside the models folder.

## How to Run

### Install dependencies:

- pip install pandas numpy scikit-learn joblib, seaborn, matplotlib

Run the notebook inside the notebook folder to train the model.

After training, the model will be saved inside the models folder.

Load the model using joblib for predictions.

## Prediction Process

The saved pipeline automatically handles:

Missing values (if included in pipeline)
Encoding categorical variables
Scaling numerical features
Passing processed data to the model


# Note:
- This project is for learning and portfolio purposes only. It should not be used as a medical diagnosis tool.