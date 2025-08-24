"""
Heart Disease Prediction Streamlit App
Author: Noury
Date: August 23, 2025

A comprehensive web application for heart disease prediction using machine learning.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="❤️ Heart Disease Prediction - by Noury",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #e74c3c;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #e74c3c;
        margin: 0.5rem 0;
    }
    .prediction-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .low-risk {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #c3e6cb;
    }
    .high-risk {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #f5c6cb;
    }
    .author-credit {
        text-align: center;
        font-style: italic;
        color: #6c757d;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_model_and_metadata():
    """Load the trained model and its metadata"""
    try:
        # Load model
        model = joblib.load('../models/final_model.pkl')
        
        # Load metadata
        with open('../models/final_model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        return model, metadata
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

@st.cache_data
def load_sample_data():
    """Load sample data for visualization"""
    try:
        # Load training data for visualizations
        X_train = pd.read_csv('../notebooks/data/X_train_selected.csv')
        y_train = pd.read_csv('../notebooks/data/y_train.csv').values.ravel()
        return X_train, y_train
    except Exception as e:
        st.error(f"Error loading sample data: {str(e)}")
        return None, None

def create_input_form():
    """Create the input form for user data"""
    st.markdown('<div class="sub-header">📝 Patient Information</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", min_value=20, max_value=100, value=50, 
                       help="Patient's age in years")
        
        sex = st.selectbox("Sex", options=[0, 1], 
                          format_func=lambda x: "Female" if x == 0 else "Male",
                          help="0: Female, 1: Male")
        
        cp = st.selectbox("Chest Pain Type", options=[0, 1, 2, 3],
                         format_func=lambda x: {
                             0: "Typical Angina",
                             1: "Atypical Angina", 
                             2: "Non-anginal Pain",
                             3: "Asymptomatic"
                         }[x],
                         help="Type of chest pain experienced")
        
        trestbps = st.slider("Resting Blood Pressure", min_value=80, max_value=200, 
                            value=120, help="Resting blood pressure in mm Hg")
    
    with col2:
        chol = st.slider("Cholesterol", min_value=100, max_value=600, 
                        value=250, help="Serum cholesterol in mg/dl")
        
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1],
                          format_func=lambda x: "No" if x == 0 else "Yes",
                          help="1 if fasting blood sugar > 120 mg/dl, 0 otherwise")
        
        restecg = st.selectbox("Resting ECG", options=[0, 1, 2],
                              format_func=lambda x: {
                                  0: "Normal",
                                  1: "ST-T Abnormality",
                                  2: "LV Hypertrophy"
                              }[x],
                              help="Resting electrocardiographic results")
        
        thalach = st.slider("Maximum Heart Rate", min_value=60, max_value=220, 
                           value=150, help="Maximum heart rate achieved")
    
    # Additional features in expandable section
    with st.expander("🔬 Advanced Parameters"):
        col3, col4 = st.columns(2)
        
        with col3:
            exang = st.selectbox("Exercise Induced Angina", options=[0, 1],
                               format_func=lambda x: "No" if x == 0 else "Yes",
                               help="Exercise induced angina")
            
            oldpeak = st.slider("ST Depression", min_value=0.0, max_value=6.0, 
                               value=1.0, step=0.1,
                               help="ST depression induced by exercise relative to rest")
        
        with col4:
            slope = st.selectbox("Slope of Peak Exercise ST", options=[0, 1, 2],
                                format_func=lambda x: {
                                    0: "Downsloping",
                                    1: "Flat", 
                                    2: "Upsloping"
                                }[x],
                                help="Slope of the peak exercise ST segment")
            
            ca = st.selectbox("Number of Major Vessels", options=[0, 1, 2, 3],
                             help="Number of major vessels colored by fluoroscopy")
            
            thal = st.selectbox("Thalassemia", options=[0, 1, 2, 3],
                               format_func=lambda x: {
                                   0: "Unknown",
                                   1: "Normal",
                                   2: "Fixed Defect",
                                   3: "Reversible Defect"
                               }[x],
                               help="Thalassemia type")
    
    return {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }

def make_prediction(model, input_data, metadata):
    """Make prediction based on user input"""
    # Convert input to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Ensure columns match training data
    feature_columns = metadata['features_used']
    
    # Reorder columns to match training data
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)
    
    # Make prediction
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0] if hasattr(model, 'predict_proba') else None
    
    return prediction, prediction_proba

def display_prediction_result(prediction, prediction_proba, metadata):
    """Display the prediction result with styling"""
    target_classes = metadata['target_classes']
    
    if prediction == 0:
        st.markdown("""
        <div class="prediction-result low-risk">
            🟢 LOW RISK - No Heart Disease Detected
        </div>
        """, unsafe_allow_html=True)
        risk_level = "Low"
        risk_color = "#28a745"
    else:
        st.markdown(f"""
        <div class="prediction-result high-risk">
            🔴 HIGH RISK - Heart Disease Detected (Stage {prediction})
        </div>
        """, unsafe_allow_html=True)
        risk_level = "High"
        risk_color = "#dc3545"
    
    # Display prediction probabilities if available
    if prediction_proba is not None:
        st.markdown('<div class="sub-header">📊 Prediction Confidence</div>', unsafe_allow_html=True)
        
        prob_df = pd.DataFrame({
            'Risk Level': [f'Stage {i}' for i in target_classes],
            'Probability': prediction_proba
        })
        
        fig = px.bar(prob_df, x='Risk Level', y='Probability', 
                    color='Probability', color_continuous_scale='RdYlGn_r',
                    title='Prediction Confidence by Risk Stage')
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

def create_risk_assessment_chart(input_data):
    """Create a risk assessment radar chart"""
    # Normalize input values for radar chart
    risk_factors = {
        'Age Risk': min(input_data['age'] / 80, 1),
        'BP Risk': min(input_data['trestbps'] / 180, 1),
        'Cholesterol Risk': min(input_data['chol'] / 400, 1),
        'Heart Rate Risk': 1 - min(input_data['thalach'] / 200, 1),  # Lower HR is riskier
        'Exercise Risk': input_data['exang'],
        'Chest Pain Risk': input_data['cp'] / 3
    }
    
    categories = list(risk_factors.keys())
    values = list(risk_factors.values())
    values += values[:1]  # Complete the circle
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories + [categories[0]],
        fill='toself',
        name='Risk Profile',
        line_color='rgb(231, 76, 60)'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        title="Individual Risk Factor Assessment",
        height=500
    )
    
    return fig

def create_feature_comparison_chart(input_data, sample_data):
    """Create comparison chart with population averages"""
    if sample_data[0] is None:
        return None
    
    X_train, y_train = sample_data
    
    # Calculate population averages for numerical features
    numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    
    comparison_data = []
    for feature in numerical_features:
        if feature in X_train.columns:
            user_value = input_data[feature]
            pop_avg = X_train[feature].mean()
            
            comparison_data.append({
                'Feature': feature.upper(),
                'Your Value': user_value,
                'Population Average': pop_avg,
                'Difference': user_value - pop_avg
            })
    
    if comparison_data:
        comp_df = pd.DataFrame(comparison_data)
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Your Values vs Population Average', 'Difference from Average'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Bar chart comparison
        fig.add_trace(
            go.Bar(name='Your Value', x=comp_df['Feature'], y=comp_df['Your Value'], 
                  marker_color='lightblue'),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(name='Population Avg', x=comp_df['Feature'], y=comp_df['Population Average'], 
                  marker_color='lightgreen'),
            row=1, col=1
        )
        
        # Difference chart
        colors = ['red' if x > 0 else 'green' for x in comp_df['Difference']]
        fig.add_trace(
            go.Bar(name='Difference', x=comp_df['Feature'], y=comp_df['Difference'],
                  marker_color=colors, showlegend=False),
            row=1, col=2
        )
        
        fig.update_layout(height=400, title_text="Personal Health Metrics Analysis")
        return fig
    
    return None

def create_data_visualization_dashboard(sample_data):
    """Create interactive data visualization dashboard"""
    if sample_data[0] is None:
        st.warning("Sample data not available for visualization.")
        return
    
    X_train, y_train = sample_data
    
    st.markdown('<div class="sub-header">📈 Heart Disease Data Insights</div>', unsafe_allow_html=True)
    
    # Create tabs for different visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distribution", "🔗 Correlations", "👥 Demographics", "🏥 Clinical"])
    
    with tab1:
        st.subheader("Feature Distributions by Heart Disease Status")
        
        # Combine data for visualization
        viz_data = X_train.copy()
        viz_data['target'] = y_train
        viz_data['heart_disease'] = (y_train > 0).astype(int)
        
        # Select feature for distribution plot
        feature = st.selectbox("Select feature to analyze:", X_train.columns.tolist())
        
        fig = px.histogram(viz_data, x=feature, color='heart_disease', 
                          color_discrete_map={0: 'lightblue', 1: 'lightcoral'},
                          title=f'Distribution of {feature} by Heart Disease Status',
                          labels={'heart_disease': 'Heart Disease', 'count': 'Count'})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Feature Correlation Matrix")
        
        # Calculate correlation matrix
        corr_matrix = X_train.corr()
        
        fig = px.imshow(corr_matrix, 
                       title="Feature Correlation Heatmap",
                       color_continuous_scale='RdBu',
                       aspect="auto")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Demographic Analysis")
        
        viz_data = X_train.copy()
        viz_data['target'] = y_train
        viz_data['heart_disease'] = (y_train > 0).astype(int)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Age distribution
            fig_age = px.box(viz_data, x='heart_disease', y='age',
                           color='heart_disease',
                           title="Age Distribution by Heart Disease Status",
                           labels={'heart_disease': 'Heart Disease', 'age': 'Age'})
            st.plotly_chart(fig_age, use_container_width=True)
        
        with col2:
            # Sex distribution
            if 'sex' in viz_data.columns:
                sex_counts = viz_data.groupby(['sex', 'heart_disease']).size().reset_index(name='count')
                fig_sex = px.bar(sex_counts, x='sex', y='count', color='heart_disease',
                               title="Heart Disease by Gender",
                               labels={'sex': 'Gender (0=Female, 1=Male)', 'count': 'Count'})
                st.plotly_chart(fig_sex, use_container_width=True)
    
    with tab4:
        st.subheader("Clinical Parameters")
        
        viz_data = X_train.copy()
        viz_data['target'] = y_train
        viz_data['heart_disease'] = (y_train > 0).astype(int)
        
        # Chest pain analysis
        if 'cp' in viz_data.columns:
            cp_counts = viz_data.groupby(['cp', 'heart_disease']).size().reset_index(name='count')
            fig_cp = px.bar(cp_counts, x='cp', y='count', color='heart_disease',
                          title="Heart Disease by Chest Pain Type",
                          labels={'cp': 'Chest Pain Type', 'count': 'Count'})
            st.plotly_chart(fig_cp, use_container_width=True)
        
        # Blood pressure vs cholesterol scatter
        if 'trestbps' in viz_data.columns and 'chol' in viz_data.columns:
            fig_scatter = px.scatter(viz_data, x='trestbps', y='chol', color='heart_disease',
                                   title="Blood Pressure vs Cholesterol",
                                   labels={'trestbps': 'Resting Blood Pressure', 
                                          'chol': 'Cholesterol',
                                          'heart_disease': 'Heart Disease'})
            st.plotly_chart(fig_scatter, use_container_width=True)

def main():
    """Main application function"""
    # Header
    st.markdown('<div class="main-header">🫀 Heart Disease Prediction System</div>', unsafe_allow_html=True)
    st.markdown('<div class="author-credit">Developed by <strong>Noury</strong></div>', unsafe_allow_html=True)
    
    # Load model and data
    model, metadata = load_model_and_metadata()
    sample_data = load_sample_data()
    
    if model is None or metadata is None:
        st.error("Unable to load the prediction model. Please ensure the model files are available.")
        return
    
    # Sidebar for navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio("Choose a section:", 
                           ["🏥 Prediction", "📊 Data Insights", "ℹ️ Model Info"])
    
    if page == "🏥 Prediction":
        st.markdown("---")
        
        # Create two columns for input and results
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Input form
            input_data = create_input_form()
            
            # Prediction button
            if st.button("🔮 Predict Heart Disease Risk", type="primary"):
                with st.spinner("Analyzing patient data..."):
                    prediction, prediction_proba = make_prediction(model, input_data, metadata)
                    
                    # Store results in session state
                    st.session_state.prediction = prediction
                    st.session_state.prediction_proba = prediction_proba
                    st.session_state.input_data = input_data
        
        with col2:
            # Model information card
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("### 🤖 Model Information")
            st.write(f"**Algorithm:** {metadata['model_name']}")
            st.write(f"**Tuning Method:** {metadata['tuning_method']}")
            st.write(f"**Accuracy:** {metadata['test_performance']['accuracy']:.1%}")
            st.write(f"**F1 Score:** {metadata['test_performance']['f1_score']:.3f}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Display results if prediction has been made
        if hasattr(st.session_state, 'prediction'):
            st.markdown("---")
            st.markdown('<div class="sub-header">🎯 Prediction Results</div>', unsafe_allow_html=True)
            
            # Display prediction
            display_prediction_result(st.session_state.prediction, 
                                    st.session_state.prediction_proba, 
                                    metadata)
            
            # Additional analysis
            col3, col4 = st.columns(2)
            
            with col3:
                # Risk assessment radar chart
                st.markdown("### 🎯 Risk Factor Analysis")
                risk_chart = create_risk_assessment_chart(st.session_state.input_data)
                st.plotly_chart(risk_chart, use_container_width=True)
            
            with col4:
                # Feature comparison
                st.markdown("### 📈 Personal vs Population Average")
                comp_chart = create_feature_comparison_chart(st.session_state.input_data, sample_data)
                if comp_chart:
                    st.plotly_chart(comp_chart, use_container_width=True)
                else:
                    st.info("Comparison data not available.")
    
    elif page == "📊 Data Insights":
        st.markdown("---")
        create_data_visualization_dashboard(sample_data)
    
    elif page == "ℹ️ Model Info":
        st.markdown("---")
        st.markdown('<div class="sub-header">🤖 Model Information</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 Model Details")
            st.write(f"**Model Type:** {metadata['model_name']}")
            st.write(f"**Tuning Method:** {metadata['tuning_method']}")
            st.write(f"**Features Used:** {len(metadata['features_used'])}")
            st.write(f"**Target Classes:** {len(metadata['target_classes'])}")
            
            st.markdown("### 🎯 Performance Metrics")
            perf = metadata['test_performance']
            st.write(f"**Accuracy:** {perf['accuracy']:.1%}")
            st.write(f"**Precision:** {perf['precision']:.1%}")
            st.write(f"**Recall:** {perf['recall']:.1%}")
            st.write(f"**F1 Score:** {perf['f1_score']:.3f}")
            st.write(f"**CV F1 Mean:** {perf['cv_f1_mean']:.3f} ± {perf['cv_f1_std']:.3f}")
        
        with col2:
            st.markdown("### 🔧 Features Used")
            features_df = pd.DataFrame({
                'Feature': metadata['features_used'],
                'Index': range(len(metadata['features_used']))
            })
            st.dataframe(features_df, use_container_width=True)
            
            st.markdown("### 🏥 Target Classes")
            target_df = pd.DataFrame({
                'Class': metadata['target_classes'],
                'Description': [f'Stage {i}' for i in metadata['target_classes']]
            })
            st.dataframe(target_df, use_container_width=True)
        
        # Model parameters
        st.markdown("### ⚙️ Model Parameters")
        if isinstance(metadata['best_parameters'], dict):
            params_df = pd.DataFrame(list(metadata['best_parameters'].items()), 
                                   columns=['Parameter', 'Value'])
            st.dataframe(params_df, use_container_width=True)
        else:
            st.write(metadata['best_parameters'])
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="author-credit">
        <p>🫀 Heart Disease Prediction System - Developed by <strong>Noury</strong></p>
        <p><em>This application is for educational purposes only and should not replace professional medical advice.</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()