import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.markdown("### Machine Learning-Based Fraud Detection and Analysis")

def validate_dataset(df):
    errors = []
    warnings = []
    
    if 'Class' not in df.columns:
        errors.append("Dataset must contain a 'Class' column (target variable with 0 for normal, 1 for fraud)")
    
    if df.isnull().any().any():
        null_cols = df.columns[df.isnull().any()].tolist()
        warnings.append(f"Dataset contains missing values in columns: {', '.join(null_cols)}")
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    non_numeric_cols = [col for col in df.columns if col not in numeric_cols]
    
    if non_numeric_cols and len(non_numeric_cols) > 0:
        errors.append(f"Dataset contains non-numeric columns: {', '.join(non_numeric_cols)}. All features must be numeric.")
    
    if 'Class' in df.columns:
        unique_classes = df['Class'].unique()
        if not all(c in [0, 1] for c in unique_classes):
            errors.append("'Class' column must contain only 0 (normal) and 1 (fraud) values")
        
        if 0 not in unique_classes or 1 not in unique_classes:
            errors.append("Dataset must contain both normal (0) and fraudulent (1) transactions for training. Please ensure your dataset has examples of both classes.")
    
    if len(df) < 100:
        warnings.append("Dataset has less than 100 rows. Consider using more data for better model performance.")
    
    return errors, warnings

def preprocess_dataset(df):
    df_clean = df.copy()
    
    if df_clean.isnull().any().any():
        df_clean = df_clean.fillna(df_clean.median(numeric_only=True))
    
    return df_clean

def generate_sample_data(n_samples=10000):
    np.random.seed(42)
    
    fraud_ratio = 0.02
    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud
    
    normal_transactions = {
        'Time': np.random.randint(0, 172800, n_normal),
        'V1': np.random.normal(-0.5, 1.5, n_normal),
        'V2': np.random.normal(0.5, 1.2, n_normal),
        'V3': np.random.normal(-0.3, 1.3, n_normal),
        'V4': np.random.normal(0.2, 1.4, n_normal),
        'V5': np.random.normal(-0.1, 1.1, n_normal),
        'V6': np.random.normal(0.3, 1.2, n_normal),
        'V7': np.random.normal(-0.2, 1.3, n_normal),
        'V8': np.random.normal(0.1, 1.2, n_normal),
        'V9': np.random.normal(-0.4, 1.1, n_normal),
        'V10': np.random.normal(0.2, 1.3, n_normal),
        'Amount': np.random.gamma(2, 50, n_normal),
        'Class': np.zeros(n_normal, dtype=int)
    }
    
    fraud_transactions = {
        'Time': np.random.randint(0, 172800, n_fraud),
        'V1': np.random.normal(2.5, 2.0, n_fraud),
        'V2': np.random.normal(-3.0, 2.5, n_fraud),
        'V3': np.random.normal(3.5, 2.2, n_fraud),
        'V4': np.random.normal(-2.5, 2.3, n_fraud),
        'V5': np.random.normal(2.0, 2.1, n_fraud),
        'V6': np.random.normal(-2.8, 2.4, n_fraud),
        'V7': np.random.normal(3.2, 2.3, n_fraud),
        'V8': np.random.normal(-1.8, 2.2, n_fraud),
        'V9': np.random.normal(2.5, 2.0, n_fraud),
        'V10': np.random.normal(-3.0, 2.5, n_fraud),
        'Amount': np.random.gamma(3, 150, n_fraud),
        'Class': np.ones(n_fraud, dtype=int)
    }
    
    df_normal = pd.DataFrame(normal_transactions)
    df_fraud = pd.DataFrame(fraud_transactions)
    df = pd.concat([df_normal, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def plot_class_distribution(df):
    fig = go.Figure()
    class_counts = df['Class'].value_counts()
    
    fig.add_trace(go.Bar(
        x=['Normal (0)', 'Fraud (1)'],
        y=class_counts.values,
        marker_color=['#2ecc71', '#e74c3c'],
        text=class_counts.values,
        textposition='auto',
    ))
    
    fig.update_layout(
        title='Transaction Class Distribution',
        xaxis_title='Transaction Type',
        yaxis_title='Count',
        height=400
    )
    
    return fig

def plot_correlation_heatmap(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0
    ))
    
    fig.update_layout(
        title='Feature Correlation Heatmap',
        height=600,
        width=800
    )
    
    return fig

def plot_amount_distribution(df):
    fig = go.Figure()
    
    fraud_amounts = df[df['Class'] == 1]['Amount']
    normal_amounts = df[df['Class'] == 0]['Amount']
    
    fig.add_trace(go.Histogram(
        x=normal_amounts,
        name='Normal',
        opacity=0.7,
        marker_color='#2ecc71',
        nbinsx=50
    ))
    
    fig.add_trace(go.Histogram(
        x=fraud_amounts,
        name='Fraud',
        opacity=0.7,
        marker_color='#e74c3c',
        nbinsx=50
    ))
    
    fig.update_layout(
        title='Transaction Amount Distribution by Class',
        xaxis_title='Amount',
        yaxis_title='Frequency',
        barmode='overlay',
        height=400
    )
    
    return fig

def train_models(X_train, X_test, y_train, y_test, use_smote=True):
    results = {}
    
    if use_smote:
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    }
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for idx, (name, model) in enumerate(models.items()):
        status_text.text(f"Training {name}...")
        
        model.fit(X_train_resampled, y_train_resampled)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'model': model,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        progress_bar.progress((idx + 1) / len(models))
    
    status_text.text("Training complete!")
    progress_bar.empty()
    status_text.empty()
    
    return results

def plot_confusion_matrix(cm, model_name):
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted Normal', 'Predicted Fraud'],
        y=['Actual Normal', 'Actual Fraud'],
        colorscale='Blues',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16}
    ))
    
    fig.update_layout(
        title=f'Confusion Matrix - {model_name}',
        height=400
    )
    
    return fig

def plot_roc_curve(y_test, results):
    fig = go.Figure()
    
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
        roc_auc = auc(fpr, tpr)
        
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            name=f'{name} (AUC = {roc_auc:.3f})',
            mode='lines'
        ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        name='Random Classifier',
        mode='lines',
        line=dict(dash='dash', color='gray')
    ))
    
    fig.update_layout(
        title='ROC Curves - Model Comparison',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=500
    )
    
    return fig

def plot_feature_importance(model, feature_names, model_name):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(10)
    
    fig = go.Figure(go.Bar(
        x=importance_df['Importance'],
        y=importance_df['Feature'],
        orientation='h',
        marker_color='#3498db'
    ))
    
    fig.update_layout(
        title=f'Top 10 Feature Importances - {model_name}',
        xaxis_title='Importance',
        yaxis_title='Feature',
        height=400
    )
    
    return fig

if 'data' not in st.session_state:
    st.session_state.data = None
if 'models' not in st.session_state:
    st.session_state.models = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Upload & EDA", "🤖 Model Training", "📈 Model Evaluation", "🔍 Fraud Prediction"])

with tab1:
    st.header("Data Upload and Exploratory Data Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Data")
        uploaded_file = st.file_uploader("Upload CSV file with transaction data", type=['csv'])
        
        if uploaded_file is not None:
            try:
                raw_data = pd.read_csv(uploaded_file)
                errors, warnings = validate_dataset(raw_data)
                
                if errors:
                    for error in errors:
                        st.error(f"❌ {error}")
                    st.session_state.data = None
                else:
                    st.session_state.data = preprocess_dataset(raw_data)
                    st.success(f"✅ Loaded {len(st.session_state.data)} transactions")
                    
                    if warnings:
                        for warning in warnings:
                            st.warning(f"⚠️ {warning}")
                            st.info("Missing values have been automatically filled with column medians.")
            except Exception as e:
                st.error(f"❌ Error reading file: {str(e)}")
                st.session_state.data = None
    
    with col2:
        st.subheader("Or Use Sample Data")
        if st.button("Generate Sample Dataset"):
            st.session_state.data = generate_sample_data(10000)
            st.success("✅ Generated 10,000 sample transactions")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Transactions", len(df))
        with col2:
            st.metric("Normal Transactions", len(df[df['Class'] == 0]))
        with col3:
            st.metric("Fraudulent Transactions", len(df[df['Class'] == 1]))
        with col4:
            fraud_percentage = (len(df[df['Class'] == 1]) / len(df)) * 100
            st.metric("Fraud Rate", f"{fraud_percentage:.2f}%")
        
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("Statistical Summary")
        st.dataframe(df.describe(), use_container_width=True)
        
        st.subheader("Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            try:
                st.plotly_chart(plot_class_distribution(df), use_container_width=True)
            except Exception as e:
                st.error(f"Error creating class distribution plot: {str(e)}")
        
        with col2:
            try:
                if 'Amount' in df.columns:
                    st.plotly_chart(plot_amount_distribution(df), use_container_width=True)
                else:
                    st.info("'Amount' column not found in dataset. Skipping amount distribution plot.")
            except Exception as e:
                st.error(f"Error creating amount distribution plot: {str(e)}")
        
        if st.checkbox("Show Correlation Heatmap"):
            try:
                st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
            except Exception as e:
                st.error(f"Error creating correlation heatmap: {str(e)}")

with tab2:
    st.header("Model Training")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        st.subheader("Training Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
            use_smote = st.checkbox("Use SMOTE for class balancing", value=True)
        
        with col2:
            st.info(f"""
            **Training Settings:**
            - Training Set: {int((1-test_size)*100)}%
            - Test Set: {int(test_size*100)}%
            - SMOTE: {'Enabled' if use_smote else 'Disabled'}
            """)
        
        if st.button("🚀 Train Models", type="primary"):
            try:
                with st.spinner("Preparing data and training models..."):
                    X = df.drop('Class', axis=1)
                    y = df['Class']
                    
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42, stratify=y
                    )
                    
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                    
                    st.session_state.scaler = scaler
                    st.session_state.feature_names = X.columns.tolist()
                    st.session_state.X_test = X_test_scaled
                    st.session_state.y_test = y_test
                    
                    st.session_state.models = train_models(
                        X_train_scaled, X_test_scaled, y_train, y_test, use_smote
                    )
                
                st.success("✅ All models trained successfully!")
                
                st.subheader("Model Performance Summary")
                
                performance_data = []
                for name, result in st.session_state.models.items():
                    performance_data.append({
                        'Model': name,
                        'Accuracy': f"{result['accuracy']:.4f}",
                        'Precision': f"{result['precision']:.4f}",
                        'Recall': f"{result['recall']:.4f}",
                        'F1-Score': f"{result['f1']:.4f}"
                    })
                
                performance_df = pd.DataFrame(performance_data)
                st.dataframe(performance_df, use_container_width=True, hide_index=True)
            except ValueError as e:
                error_msg = str(e).lower()
                if 'class' in error_msg or 'label' in error_msg or 'stratify' in error_msg:
                    st.error(f"❌ Class imbalance error: {str(e)}")
                    st.info("Your dataset may not have enough examples of both classes. Please ensure:\n"
                           "- You have at least 2 examples of both normal (0) and fraudulent (1) transactions\n"
                           "- Both classes are present in sufficient quantity for splitting into train/test sets")
                else:
                    st.error(f"❌ Data validation error: {str(e)}")
                    st.info("Please check that all features are numeric and properly formatted.")
            except Exception as e:
                st.error(f"❌ Error during model training: {str(e)}")
                st.info("Please ensure your dataset is properly formatted and contains sufficient data.")
    else:
        st.warning("⚠️ Please upload or generate data in the 'Data Upload & EDA' tab first.")

with tab3:
    st.header("Model Evaluation")
    
    if st.session_state.models is not None:
        model_names = list(st.session_state.models.keys())
        selected_model = st.selectbox("Select Model for Detailed Analysis", model_names)
        
        result = st.session_state.models[selected_model]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{result['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{result['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{result['recall']:.4f}")
        with col4:
            st.metric("F1-Score", f"{result['f1']:.4f}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(
                plot_confusion_matrix(result['confusion_matrix'], selected_model),
                use_container_width=True
            )
        
        with col2:
            fig_imp = plot_feature_importance(
                result['model'],
                st.session_state.feature_names,
                selected_model
            )
            if fig_imp:
                st.plotly_chart(fig_imp, use_container_width=True)
        
        st.subheader("ROC Curve Comparison")
        st.plotly_chart(
            plot_roc_curve(st.session_state.y_test, st.session_state.models),
            use_container_width=True
        )
        
        st.subheader("Classification Report")
        report = classification_report(
            st.session_state.y_test,
            result['y_pred'],
            target_names=['Normal', 'Fraud'],
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)
        
    else:
        st.warning("⚠️ Please train models in the 'Model Training' tab first.")

with tab4:
    st.header("Fraud Prediction")
    
    if st.session_state.models is not None and st.session_state.scaler is not None:
        st.subheader("Enter Transaction Details")
        
        model_choice = st.selectbox(
            "Select Model for Prediction",
            list(st.session_state.models.keys())
        )
        
        st.write("Enter feature values for the transaction:")
        
        cols = st.columns(3)
        input_data = {}
        
        for idx, feature in enumerate(st.session_state.feature_names):
            with cols[idx % 3]:
                input_data[feature] = st.number_input(
                    feature,
                    value=0.0,
                    format="%.4f",
                    key=f"input_{feature}"
                )
        
        if st.button("🔍 Predict Fraud", type="primary"):
            try:
                input_df = pd.DataFrame([input_data])
                input_scaled = st.session_state.scaler.transform(input_df)
                
                model = st.session_state.models[model_choice]['model']
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                st.subheader("Prediction Result")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.error("🚨 FRAUDULENT TRANSACTION DETECTED!")
                    else:
                        st.success("✅ NORMAL TRANSACTION")
                
                with col2:
                    st.metric("Fraud Probability", f"{probability[1]*100:.2f}%")
                
                st.subheader("Prediction Confidence")
                
                fig = go.Figure(go.Bar(
                    x=['Normal', 'Fraud'],
                    y=[probability[0]*100, probability[1]*100],
                    marker_color=['#2ecc71', '#e74c3c'],
                    text=[f"{probability[0]*100:.2f}%", f"{probability[1]*100:.2f}%"],
                    textposition='auto',
                ))
                
                fig.update_layout(
                    title='Prediction Probabilities',
                    xaxis_title='Class',
                    yaxis_title='Probability (%)',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.info("Please ensure all feature values are properly entered.")
    else:
        st.warning("⚠️ Please train models in the 'Model Training' tab first.")

st.sidebar.title("About")
st.sidebar.info("""
**Credit Card Fraud Detection System**

This application uses machine learning to detect fraudulent credit card transactions.

**Features:**
- Upload custom datasets or use sample data
- Exploratory data analysis with visualizations
- Train multiple ML models
- Compare model performance
- Real-time fraud prediction

**Models:**
- Logistic Regression
- Random Forest
- XGBoost

**Techniques:**
- SMOTE for class imbalance
- Standard scaling
- Cross-validation
""")

st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit 🎈")
