# app.py
import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(
    page_title="Social Media Trend Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.2rem;
    }
    .viral {
        background-color: #d4edda;
        border: 2px solid #c3e6cb;
        color: #155724;
    }
    .not-viral {
        background-color: #f8d7da;
        border: 2px solid #f5c6cb;
        color: #721c24;
    }
    .feature-importance {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        padding: 0.5rem 1rem;
        border: none;
        border-radius: 5px;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

def load_model():
    """Load the trained model from pickle file"""
    try:
        with open('social_media_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        st.error("❌ Model file not found. Please run 'train_model.py' first.")
        st.info("💡 Run this command in your terminal: `python train_model.py`")
        return None
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

def predict_virality(input_data, model_data):
    """Make prediction on new data"""
    try:
        # Create DataFrame with correct column order
        input_df = pd.DataFrame([input_data])
        
        # Ensure all columns are present
        missing_cols = [col for col in model_data['feature_names'] if col not in input_df.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
            return 0, 0.0
        
        # Reorder columns to match training data
        input_df = input_df[model_data['feature_names']]
        
        # Encode categorical variables
        for col in model_data['categorical_columns']:
            if col in model_data['label_encoders']:
                le = model_data['label_encoders'][col]
                # Handle unseen labels
                if input_data[col] in le.classes_:
                    input_df[col] = le.transform([input_data[col]])[0]
                else:
                    # Default to the first class
                    input_df[col] = 0
        
        # Scale numerical features
        input_df[model_data['numerical_columns']] = model_data['scaler'].transform(
            input_df[model_data['numerical_columns']]
        )
        
        # Make prediction
        prediction = model_data['model'].predict(input_df)[0]
        probability = model_data['model'].predict_proba(input_df)[0][1]
        
        return prediction, probability
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return 0, 0.0

def main():
    # Header
    st.markdown('<h1 class="main-header">📱 Social Media Trend Predictor</h1>', unsafe_allow_html=True)
    st.markdown("### Predict which posts will go viral! 🚀")
    
    # Load model
    model_data = load_model()
    if model_data is None:
        st.stop()
    
    # Sidebar for input
    st.sidebar.header("📊 Post Features")
    
    with st.sidebar.form("post_features"):
        # User features
        user_followers = st.slider("👥 User Followers", 100, 1000000, 10000)
        user_verified = st.selectbox("✅ Verified User", ["No", "Yes"])
        
        # Post content features
        content_type = st.selectbox("📄 Content Type", ["Text", "Image", "Video", "Poll"])
        post_length = st.slider("📝 Post Length", 10, 500, 150)
        
        # Engagement features
        has_hashtags = st.selectbox("🏷️ Has Hashtags", ["No", "Yes"])
        num_hashtags = st.slider("🔢 Number of Hashtags", 0, 10, 3)
        has_mentions = st.selectbox("👥 Has Mentions", ["No", "Yes"])
        has_links = st.selectbox("🔗 Has Links", ["No", "Yes"])
        has_emojis = st.selectbox("😊 Has Emojis", ["No", "Yes"])
        
        # Timing features
        posting_hour = st.slider("🕒 Posting Hour", 0, 23, 18)
        day_of_week = st.selectbox("📅 Day of Week", 
                                 ["Monday", "Tuesday", "Wednesday", "Thursday", 
                                  "Friday", "Saturday", "Sunday"])
        
        # Sentiment
        sentiment_score = st.slider("😊 Sentiment Score", -1.0, 1.0, 0.5, 0.1)
        
        # Submit button
        submitted = st.form_submit_button("🔮 Predict Virality!")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🎯 Prediction Results")
        
        if submitted:
            # Prepare input data
            input_data = {
                'post_length': post_length,
                'has_hashtags': 1 if has_hashtags == "Yes" else 0,
                'num_hashtags': num_hashtags,
                'has_mentions': 1 if has_mentions == "Yes" else 0,
                'has_links': 1 if has_links == "Yes" else 0,
                'has_emojis': 1 if has_emojis == "Yes" else 0,
                'posting_hour': posting_hour,
                'day_of_week': ["Monday", "Tuesday", "Wednesday", "Thursday", 
                               "Friday", "Saturday", "Sunday"].index(day_of_week),
                'user_followers': user_followers,
                'user_verified': 1 if user_verified == "Yes" else 0,
                'content_type': content_type,
                'sentiment_score': sentiment_score
            }
            
            # Make prediction
            prediction, probability = predict_virality(input_data, model_data)
            
            # Display results
            if prediction == 1:
                st.markdown(f"""
                <div class="prediction-box viral">
                    <h2>🔥 VIRAL POTENTIAL DETECTED!</h2>
                    <h3>Probability: {probability:.1%}</h3>
                    <p>This post has high potential to go viral! 🚀</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box not-viral">
                    <h2>❌ UNLIKELY TO GO VIRAL</h2>
                    <h3>Probability: {probability:.1%}</h3>
                    <p>This post may need optimization to increase virality.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability gauge
            st.subheader("📊 Viral Probability Meter")
            st.progress(float(probability))
            st.write(f"Viral Chance: {probability:.1%}")
    
    with col2:
        st.header("📈 Feature Importance")
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': model_data['feature_names'],
            'importance': model_data['model'].feature_importances_
        }).sort_values('importance', ascending=True)
        
        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue')
        ax.set_xlabel('Importance')
        ax.set_title('Feature Importance')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Quick stats
        st.header("📊 Model Stats")
        st.metric("Accuracy", f"{model_data.get('accuracy', 0):.1%}")
        st.metric("Precision", f"{model_data.get('precision', 0):.1%}")

if __name__ == "__main__":
    main()