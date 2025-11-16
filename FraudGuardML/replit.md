# Credit Card Fraud Detection System

## Overview

This is a machine learning-based credit card fraud detection system built with Streamlit. The application provides an interactive web interface for analyzing transaction data, training multiple classification models (Logistic Regression, Random Forest, XGBoost), and detecting fraudulent credit card transactions. The system handles imbalanced datasets using SMOTE (Synthetic Minority Over-sampling Technique) and provides comprehensive model evaluation metrics including accuracy, precision, recall, F1-score, confusion matrices, and ROC curves.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web application framework
- **Visualization Libraries**: 
  - Matplotlib and Seaborn for static visualizations
  - Plotly (Express and Graph Objects) for interactive charts and dashboards
- **Layout**: Wide layout configuration for better data visualization and analysis space
- **Design Pattern**: Single-page application with tab-based or section-based navigation (implementation appears incomplete in provided code)

### Backend Architecture
- **Core Technology**: Python-based data processing and machine learning pipeline
- **Machine Learning Stack**:
  - scikit-learn for traditional ML models and preprocessing
  - XGBoost for gradient boosting classification
  - imbalanced-learn (imblearn) for handling class imbalance via SMOTE
- **Data Processing**: 
  - Pandas for data manipulation and analysis
  - NumPy for numerical operations
  - StandardScaler for feature normalization

### Model Architecture
- **Multi-Model Approach**: Supports three classification algorithms
  1. Logistic Regression (baseline linear model)
  2. Random Forest Classifier (ensemble method)
  3. XGBoost Classifier (advanced gradient boosting)
- **Data Handling Strategy**: SMOTE oversampling to address the inherent class imbalance in fraud detection datasets
- **Train-Test Split**: Standard scikit-learn train/test splitting methodology
- **Evaluation Metrics**: Comprehensive evaluation including accuracy, precision, recall, F1-score, confusion matrix, classification report, and ROC-AUC curves

### Data Validation Layer
- **Input Requirements**: 
  - Mandatory 'Class' column containing binary labels (0 for legitimate, 1 for fraud)
  - All features must be numeric
  - Missing value detection and warnings
- **Validation Strategy**: Multi-level validation with errors (blocking issues) and warnings (non-blocking issues)
- **Error Handling**: Warning suppression for cleaner user experience

## External Dependencies

### Python Libraries
- **streamlit**: Web application framework for data science applications
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib**: Static plotting and visualization
- **seaborn**: Statistical data visualization
- **plotly**: Interactive visualization library
- **scikit-learn**: Machine learning algorithms and utilities
- **xgboost**: Gradient boosting framework
- **imbalanced-learn**: Tools for handling imbalanced datasets

### Data Requirements
- **Input Format**: CSV or compatible tabular data format (assumed based on Streamlit/Pandas usage)
- **Expected Schema**: 
  - Binary classification target variable named 'Class' (0/1)
  - Numeric feature columns (likely V1-V28 based on standard credit card fraud datasets like Kaggle's)
  - No categorical variables without encoding

### No External Services
- No database connections (in-memory data processing)
- No external API integrations
- No authentication/authorization systems
- All processing happens locally within the Streamlit application