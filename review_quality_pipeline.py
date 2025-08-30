"""
ML-Based Google Location Review Quality Evaluation System

This system implements a complete pipeline to detect spam, advertisements, 
irrelevant content, and rants in Google location reviews using scikit-learn.
"""

import pandas as pd
import numpy as np
import re
import string
from typing import List, Tuple, Dict, Any

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

class ReviewQualityEvaluator:
    """
    A comprehensive system for evaluating the quality and relevancy of Google location reviews.
    
    This class implements a complete ML pipeline using scikit-learn to detect:
    - Spam reviews
    - Advertisement content
    - Irrelevant content
    - Rants from non-visitors
    """
    
    def __init__(self, use_embeddings: bool = False, model_type: str = "logreg"):
        """
        Initialize the ReviewQualityEvaluator.
        
        Args:
            use_embeddings: Whether to use sentence embeddings instead of TF-IDF
            model_type: 'logreg' for Logistic Regression, 'rf' for Random Forest
        """
        self.use_embeddings = use_embeddings
        self.model_type = model_type
        self.vectorizer = None
        self.embedding_model = None
        self.model = None
        self.label_encoder = LabelEncoder()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Initialize feature extractor
        if self.use_embeddings:
            if SentenceTransformer is None:
                raise ImportError("sentence-transformers is not installed; set use_embeddings=False or install it.")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    def _build_model(self, input_dim: int):
        if self.model_type == "rf":
            self.model = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
        else:
            # Logistic Regression with liblinear/saga depending on classes and size
            self.model = LogisticRegression(max_iter=2000, solver='saga', n_jobs=-1)

    def prepare_sample_data(self) -> pd.DataFrame:
        print("Step 1: Preparing sample data...")
        sample_reviews = [
            ("Great food and excellent service! The pasta was delicious and the staff was very friendly.", "legitimate"),
            ("Nice atmosphere, good coffee. Will definitely come back again.", "legitimate"),
            ("The location is convenient and parking is easy. Food quality is decent.", "legitimate"),
            ("Had dinner here last night. The steak was perfectly cooked and the wine selection was impressive.", "legitimate"),
            ("Clean restaurant with reasonable prices. The pizza was tasty.", "legitimate"),
            ("Best restaurant ever!!!! 5 stars amazing wow incredible must visit now!", "spam"),
            ("Perfect perfect perfect! Everything is perfect! 10/10 would recommend to everyone!", "spam"),
            ("This place changed my life! I've never experienced anything like this before!", "spam"),
            ("Absolutely phenomenal in every way possible! Beyond amazing!", "spam"),
            ("Visit our website at www.example.com for 50% off your next meal! Call 555-1234 now!", "advertisement"),
            ("Check out our new location opening soon! Follow us on social media @restaurant", "advertisement"),
            ("Special promotion this week only! Buy one get one free! Limited time offer!", "advertisement"),
            ("Download our app and get free delivery! Use promo code SAVE20 for discount!", "advertisement"),
            ("I never actually went here but my friend said it was okay I guess.", "irrelevant"),
            ("This review is about a completely different restaurant in another city.", "irrelevant"),
            ("I'm just writing this to increase my review count on Google.", "irrelevant"),
            ("Not sure why I'm reviewing this place since I've never been there.", "irrelevant"),
            ("This place is absolutely terrible and I hate everything about it! Worst experience ever!", "rant"),
            ("The owner is rude and the staff doesn't care about customers at all! Avoid at all costs!", "rant"),
            ("I'm so angry about my experience here! Everything was wrong and I demand a refund!", "rant"),
            ("Completely unacceptable service! I will never come back and will tell everyone to stay away!", "rant"),
        ]
        df = pd.DataFrame(sample_reviews, columns=['review_text', 'category'])
        df = pd.concat([df, df.iloc[:2]], ignore_index=True)
        df.loc[len(df)] = ["", "legitimate"]
        df.loc[len(df)] = [None, "spam"]
        print(f"Created sample dataset with {len(df)} reviews")
        print(f"Categories: {df['category'].value_counts().to_dict()}")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        print("Cleaning data...")
        initial_count = len(df)
        df = df.dropna(subset=['review_text', 'category'])
        df = df[df['review_text'].str.strip() != '']
        df = df.drop_duplicates(subset=['review_text'])
        df['review_text'] = df['review_text'].astype(str)
        print(f"Removed {initial_count - len(df)} invalid/duplicate reviews")
        print(f"Final dataset size: {len(df)} reviews")
        return df.reset_index(drop=True)
    
    def preprocess_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = ' '.join(text.split())
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words and len(word) > 2]
        return ' '.join(words)
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        print("Step 2: Preprocessing text data...")
        df['processed_text'] = df['review_text'].apply(self.preprocess_text)
        df = df[df['processed_text'].str.strip() != '']
        print(f"Preprocessed {len(df)} reviews")
        return df.reset_index(drop=True)
    
    def extract_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        print("Step 3: Extracting features...")
        if self.use_embeddings:
            print("Using sentence embeddings...")
            X = self.embedding_model.encode(df['processed_text'].tolist())
        else:
            print("Using TF-IDF vectorization...")
            X = self.vectorizer.fit_transform(df['processed_text']).toarray()
        y = self.label_encoder.fit_transform(df['category'])
        print(f"Feature matrix shape: {X.shape}")
        print(f"Label classes: {self.label_encoder.classes_}")
        return X, y
    
    def train_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        print("Step 4: Training classifier...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        input_dim = X.shape[1]
        self._build_model(input_dim)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        if hasattr(self.model, "predict_proba"):
            y_pred_proba = self.model.predict_proba(X_test)
        else:
            # Fallback probabilities: one-hot of predictions
            num_classes = len(np.unique(y))
            y_pred_proba = np.eye(num_classes)[y_pred]
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        print("Model trained successfully!")
        print(f"Test Accuracy: {accuracy:.3f}")
        print(f"Weighted F1-Score: {f1:.3f}")
        return {
            'model': self.model,
            'accuracy': accuracy,
            'f1_score': f1,
            'y_test': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'X_test': X_test
        }
    
    def predict_review_quality(self, review_text: str) -> Dict[str, Any]:
        processed_text = self.preprocess_text(review_text)
        if not processed_text.strip():
            return {
                'predicted_category': 'irrelevant',
                'confidence': 1.0,
                'probabilities': {'irrelevant': 1.0}
            }
        if self.use_embeddings:
            features = self.embedding_model.encode([processed_text])
        else:
            features = self.vectorizer.transform([processed_text]).toarray()
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(features)[0]
        else:
            pred = self.model.predict(features)[0]
            num_classes = len(self.label_encoder.classes_)
            probabilities = np.eye(num_classes)[pred]
        prediction = int(np.argmax(probabilities))
        confidence = float(probabilities[prediction])
        predicted_category = self.label_encoder.inverse_transform([prediction])[0]
        prob_dict = {
            self.label_encoder.inverse_transform([i])[0]: float(prob)
            for i, prob in enumerate(probabilities)
        }
        return {
            'predicted_category': predicted_category,
            'confidence': confidence,
            'probabilities': prob_dict
        }
    
    def evaluate_model(self, results: Dict[str, Any]) -> None:
        print("\nStep 6: Model Evaluation")
        print("=" * 50)
        print("Classification Report:")
        print(classification_report(
            results['y_test'], 
            results['y_pred'],
            target_names=self.label_encoder.classes_
        ))
        print("\nConfusion Matrix:")
        cm = confusion_matrix(results['y_test'], results['y_pred'])
        print(cm)
    
    def run_complete_pipeline(self) -> Dict[str, Any]:
        print("Starting Complete Review Quality Evaluation Pipeline")
        print("=" * 60)
        df = self.prepare_sample_data()
        df = self.clean_data(df)
        df = self.preprocess_data(df)
        X, y = self.extract_features(df)
        results = self.train_model(X, y)
        self.evaluate_model(results)
        return {
            'data': df,
            'features': X,
            'labels': y,
            'results': results,
            'evaluator': self
        }


def demonstrate_system():
    print("DEMONSTRATION: scikit-learn-based Review Quality Evaluation System")
    print("=" * 70)
    configurations = [
        {"use_embeddings": False, "model_type": "logreg", "name": "Baseline (TF-IDF + Logistic Regression)"},
        {"use_embeddings": False, "model_type": "rf", "name": "TF-IDF + Random Forest"},
    ]
    # Include embeddings demo only if sentence-transformers is available
    if SentenceTransformer is not None:
        configurations.extend([
            {"use_embeddings": True, "model_type": "logreg", "name": "Embeddings + Logistic Regression"},
            {"use_embeddings": True, "model_type": "rf", "name": "Embeddings + Random Forest"},
        ])
    results = {}
    for config in configurations:
        print(f"\n{'='*20} {config['name']} {'='*20}")
        evaluator = ReviewQualityEvaluator(
            use_embeddings=config["use_embeddings"],
            model_type=config["model_type"]
        )
        pipeline_results = evaluator.run_complete_pipeline()
        results[config["name"]] = pipeline_results
        print(f"\nTesting individual predictions with {config['name']}:")
        test_reviews = [
            "Great food and service! Highly recommend this place.",
            "Visit our website for amazing deals! Call now!",
            "I never went here but heard it's okay.",
            "This place is terrible and I hate everything about it!"
        ]
        for review in test_reviews:
            prediction = evaluator.predict_review_quality(review)
            print(f"Review: '{review[:50]}...'")
            print(f"Predicted: {prediction['predicted_category']} (confidence: {prediction['confidence']:.3f})")
            print()
    print("\n" + "="*70)
    print("COMPARISON OF DIFFERENT APPROACHES:")
    print("="*70)
    for name, result in results.items():
        accuracy = result['results']['accuracy']
        f1 = result['results']['f1_score']
        print(f"{name}:")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  F1-Score: {f1:.3f}")
        print()

if __name__ == "__main__":
    demonstrate_system()
