# src/model_training.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
from src.preprocessing import clean_text
import os
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

def load_and_preprocess(csv_path):
    df = pd.read_csv(csv_path)

    # Rename columns for consistency
    df = df.rename(columns={
        'Ticket Description': 'ticket_text',
        'Ticket Type': 'category',
        'Ticket Priority': 'priority'
    })

    df['cleaned_text'] = df['ticket_text'].apply(clean_text)
    return df

def train_models(df):
    # Feature extraction
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['cleaned_text'])
    
    # Encode category and priority labels
    cat_encoder = LabelEncoder()
    y_category = cat_encoder.fit_transform(df['category'])
    
    prio_encoder = LabelEncoder()
    y_priority = prio_encoder.fit_transform(df['priority'])
    
    # Split data
    X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(X, y_category, test_size=0.2, random_state=42)
    X_train_prio, X_test_prio, y_train_prio, y_test_prio = train_test_split(X, y_priority, test_size=0.2, random_state=42)
    
    # Train category model
    cat_model = LogisticRegression(max_iter=1000)
    cat_model.fit(X_train_cat, y_train_cat)
    y_cat_pred = cat_model.predict(X_test_cat)
    print("=== Category Model ===")
    print("Accuracy:", accuracy_score(y_test_cat, y_cat_pred))
    print(classification_report(y_test_cat, y_cat_pred))

    # Confusion Matrix for Category
    cm_cat = confusion_matrix(y_test_cat, y_cat_pred)
    sns.heatmap(cm_cat, annot=True, fmt='d', cmap='Blues')
    plt.title("Category Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # Train priority model
    prio_model = LogisticRegression(max_iter=1000)
    prio_model.fit(X_train_prio, y_train_prio)
    y_prio_pred = prio_model.predict(X_test_prio)
    print("=== Priority Model ===")
    print("Accuracy:", accuracy_score(y_test_prio, y_prio_pred))
    print(classification_report(y_test_prio, y_prio_pred))

    # Confusion Matrix for Priority
    cm_prio = confusion_matrix(y_test_prio, y_prio_pred)
    sns.heatmap(cm_prio, annot=True, fmt='d', cmap='Greens')
    plt.title("Priority Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()
    
    # Ensure models folder exists
    os.makedirs('models', exist_ok=True)
    
    # Save models and vectorizer
    joblib.dump(cat_model, 'models/ticket_category_model.pkl')
    joblib.dump(prio_model, 'models/ticket_priority_model.pkl')
    joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
    
    # Save encoders
    joblib.dump(cat_encoder, 'models/cat_label_encoder.pkl')
    joblib.dump(prio_encoder, 'models/prio_label_encoder.pkl')
    
    return cat_model, prio_model, tfidf, cat_encoder, prio_encoder

if __name__ == "__main__":
    df = load_and_preprocess('data/customer_support_tickets.csv')
    train_models(df)
