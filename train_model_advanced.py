import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sentence_transformers import SentenceTransformer
import os

def main():
    data_path = 'customer_support_tickets.csv'
    print(f"Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Clean missing values
    df = df.dropna(subset=['Ticket Description', 'Ticket Type'])
    
    if 'Ticket Subject' in df.columns:
        df['Text'] = df['Ticket Subject'].fillna('') + ". " + df['Ticket Description']
    else:
        df['Text'] = df['Ticket Description']
        
    X_text = df['Text'].tolist()
    y = df['Ticket Type'].tolist()
    
    print("Loading Deep Learning Transformer (all-MiniLM-L6-v2)...")
    # Load the fast and powerful sentence transformer
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Generating sentence embeddings... (This may take a few minutes on CPU)")
    # Convert text to 384-dimensional dense vectors
    X_embeddings = embedder.encode(X_text, show_progress_bar=True)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_embeddings, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training Logistic Regression on Transformer Embeddings...")
    clf = LogisticRegression(max_iter=2000, class_weight='balanced')
    clf.fit(X_train, y_train)
    
    print("Evaluating the model...")
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save the classifier (we don't save the embedder since we can just load it)
    model_filename = 'advanced_classifier.pkl'
    joblib.dump(clf, model_filename)
    print(f"\nAdvanced Model successfully saved to {model_filename}")

if __name__ == "__main__":
    main()
