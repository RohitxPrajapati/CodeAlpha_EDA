# CodeAlpha_EDA - Exploratory Data Analysis

CodeAlpha Data Analytics Internship (M1) | Task 2  
Author: Rohit Prajapati (RohitxPrajapati) | B.Tech CSE (Data Science & AI)

## Overview
Exploratory Data Analysis (EDA) on the Women's E-Commerce Clothing Reviews dataset (Kaggle: nicapotato/womens-ecommerce-clothing-reviews; 23,486 rows, 10 features).

## Key Analytical Questions
1. What are the overall rating and recommendation distributions?
2. Which divisions, departments, and product classes have the highest and lowest recommendation rates?
3. Are there missing values, duplicate rows, or outlier anomalies in age, feedback count, or review length?
4. Do customer age or review length differ significantly between recommended and non-recommended products?
5. Is product recommendation independent of product division?
6. How do rating, age, review length, and Positive Feedback Count correlate?

## Setup & How to Run
1. Download the CSV dataset from Kaggle (`Womens Clothing E-Commerce Reviews.csv`) and place it at `data/Womens Clothing E-Commerce Reviews.csv`.
2. Install dependencies and run:
   - `pip install -r requirements.txt`
   - `python eda_analysis.py`

## Files
- `eda_analysis.py`: Inspection, cleaning, IQR outlier checks, scipy.stats hypothesis tests (Welch t-test, Chi-square, Spearman correlation), and EDA plot export to `visuals/`.
- `requirements.txt`: Python dependencies.
