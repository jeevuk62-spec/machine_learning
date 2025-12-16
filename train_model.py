# train_model.py
import pandas as pd
import numpy as np
import pickle
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score
import warnings
warnings.filterwarnings('ignore')

def check_versions():
    """Check package versions and warn about compatibility issues"""
    print("📦 Checking package versions...")
    print(f"Python version: {sys.version}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    
    try:
        import sklearn
        print(f"Scikit-learn version: {sklearn.__version__}")
    except:
        print("Scikit-learn: Not found or error loading")

def create_social_media_data():
    """Create realistic social media post dataset"""
    np.random.seed(42)
    n_posts = 2500

    data = {
        'post_length': np.random.randint(10, 500, n_posts),
        'has_hashtags': np.random.choice([0, 1], n_posts, p=[0.3, 0.7]),
        'num_hashtags': np.random.poisson(3, n_posts),
        'has_mentions': np.random.choice([0, 1], n_posts, p=[0.6, 0.4]),
        'has_links': np.random.choice([0, 1], n_posts, p=[0.7, 0.3]),
        'has_emojis': np.random.choice([0, 1], n_posts, p=[0.4, 0.6]),
        'posting_hour': np.random.randint(0, 24, n_posts),
        'day_of_week': np.random.randint(0, 7, n_posts),
        'user_followers': np.random.lognormal(8, 2, n_posts).astype(int),
        'user_verified': np.random.choice([0, 1], n_posts, p=[0.8, 0.2]),
        'content_type': np.random.choice(['Text', 'Image', 'Video', 'Poll'], n_posts, p=[0.5, 0.3, 0.15, 0.05]),
        'sentiment_score': np.random.uniform(-1, 1, n_posts)
    }

    # Create target variable
    viral_probability = (
        (data['user_followers'] > 10000) * 0.3 +
        (data['user_verified'] == 1) * 0.2 +
        (np.array([1 if ct == 'Video' else 0 for ct in data['content_type']])) * 0.15 +
        ((data['posting_hour'] >= 17) & (data['posting_hour'] <= 22)) * 0.1 +
        ((data['num_hashtags'] >= 2) & (data['num_hashtags'] <= 5)) * 0.05 +
        (data['has_emojis'] == 1) * 0.05 +
        (data['sentiment_score'] > 0) * 0.05 +
        np.random.normal(0, 0.1, n_posts)
    )

    data['will_go_viral'] = (viral_probability > 0.4).astype(int)
    
    return pd.DataFrame(data)

def train_and_save_model():
    """Train the model and save it as pickle file"""
    check_versions()
    print("\n🔄 Creating dataset...")
    df = create_social_media_data()
    
    # Prepare features and target
    X = df.drop('will_go_viral', axis=1)
    y = df['will_go_viral']
    
    # Encode categorical variables
    label_encoders = {}
    categorical_columns = ['content_type']
    
    for col in categorical_columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale numerical features
    scaler = StandardScaler()
    numerical_columns = ['post_length', 'user_followers', 'sentiment_score', 'posting_hour', 'day_of_week', 'num_hashtags']
    X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])
    
    # Train model
    print("🔄 Training model...")
    model = RandomForestClassifier(
        n_estimators=50,  # Reduced for faster training
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    
    print(f"\n✅ Model trained successfully!")
    print(f"📊 Accuracy: {accuracy:.4f}")
    print(f"🎯 Precision: {precision:.4f}")
    print(f"📈 Class distribution:")
    print(f"   - Viral posts: {y.sum()} ({(y.sum()/len(y))*100:.1f}%)")
    print(f"   - Non-viral posts: {len(y)-y.sum()} ({((len(y)-y.sum())/len(y))*100:.1f}%)")
    
    # Save model and preprocessing objects
    model_data = {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_names': X.columns.tolist(),
        'numerical_columns': numerical_columns,
        'categorical_columns': categorical_columns,
        'accuracy': accuracy,
        'precision': precision
    }
    
    with open('social_media_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("💾 Model saved as 'social_media_model.pkl'")
    
    # Show feature importance
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print("\n🔍 Top 5 Most Important Features:")
    for i, row in feature_importance.head().iterrows():
        print(f"   {row['Feature']}: {row['Importance']:.3f}")
    
    return model_data

if __name__ == "__main__":
    try:
        train_and_save_model()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Troubleshooting steps:")
        print("1. Update NumPy: pip install --upgrade numpy")
        print("2. Update SciPy: pip install --upgrade scipy")
        print("3. Install required packages: pip install pandas scikit-learn matplotlib seaborn")