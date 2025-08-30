"""
ML-Based Google Location Review Quality Evaluation System

This system implements a complete pipeline to detect spam, advertisements, 
irrelevant content, and rants in Google location reviews using scikit-learn.
"""

# Core imports with flexible package manager support
try:
    import pandas as pd
    import numpy as np
    print("✓ pandas and numpy imported successfully")
except ImportError as e:
    print(f"❌ Error importing pandas/numpy: {e}")
    print("Please install using one of these methods:")
    print("  pip install pandas numpy")
    print("  conda install pandas numpy")
    print("  conda install -c conda-forge pandas numpy")
    exit(1)

try:
    import re
    import string
    from typing import List, Tuple, Dict, Any
    import os
    from collections import Counter
    print("✓ Standard library modules imported successfully")
except ImportError as e:
    print(f"❌ Error importing standard library: {e}")
    exit(1)

# ML imports with flexible package manager support
try:
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
    from sklearn.preprocessing import LabelEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    print("✓ scikit-learn imported successfully")
except ImportError as e:
    print(f"❌ Error importing scikit-learn: {e}")
    print("Please install using one of these methods:")
    print("  pip install scikit-learn")
    print("  conda install scikit-learn")
    print("  conda install -c conda-forge scikit-learn")
    exit(1)

# NLP imports with flexible package manager support
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    print("✓ NLTK imported successfully")
except ImportError as e:
    print(f"❌ Error importing NLTK: {e}")
    print("Please install using one of these methods:")
    print("  pip install nltk")
    print("  conda install nltk")
    print("  conda install -c conda-forge nltk")
    exit(1)

# Optional imports with graceful fallbacks
try:
    from textblob import TextBlob
    print("✓ TextBlob imported successfully")
    TEXTBLOB_AVAILABLE = True
except ImportError:
    print("⚠️  TextBlob not available - sentiment analysis will be disabled")
    print("To enable, use one of these methods:")
    print("  pip install textblob")
    print("  conda install -c conda-forge textblob")
    TEXTBLOB_AVAILABLE = False

try:
    import kagglehub
    print("✓ kagglehub imported successfully")
    KAGGLEHUB_AVAILABLE = True
except ImportError:
    print("⚠️  kagglehub not available - will use built-in sample data only")
    print("To enable, use one of these methods:")
    print("  pip install kagglehub")
    print("  conda install -c conda-forge kagglehub")
    KAGGLEHUB_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    print("✓ sentence-transformers imported successfully")
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("⚠️  sentence-transformers not available - embeddings will be disabled")
    print("To enable, use one of these methods:")
    print("  pip install sentence-transformers")
    print("  conda install -c conda-forge sentence-transformers")
    SENTENCE_TRANSFORMERS_AVAILABLE = False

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
        
        if self.use_embeddings:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ImportError("sentence-transformers is not installed; set use_embeddings=False or install it.")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    def _build_model(self, input_dim: int):
        if self.model_type == "rf":
            self.model = RandomForestClassifier(n_estimators=300, max_depth=None, random_state=42, n_jobs=-1)
        else:
            self.model = LogisticRegression(max_iter=2000, solver='saga', n_jobs=-1)

    def prepare_sample_data(self):
        """Prepare sample data for review evaluation"""
        print("Preparing sample data...")
        
        # Try to download dataset from Kaggle, with fallback to sample data
        try:
            print("Attempting to download dataset from Kaggle...")
            path = kagglehub.dataset_download("denizbilginn/google-maps-restaurant-reviews")
            df = pd.read_csv(os.path.join(path, 'reviews.csv'))
            print(f"Successfully downloaded dataset with {len(df)} reviews")
            
            # Process the downloaded data
            def has_url(text):
                return int(bool(re.search(r'http[s]?://|www\.', str(text))))

            def has_email(text):
                return int(bool(re.search(r'\b[\w\.-]+@[\w\.-]+\.\w{2,4}\b', str(text))))

            def has_phone_number(text):
                return int(
                    bool(re.search(r'\b(?:\+?\d{1,3})?[-.\s]?(?:\(?\d{3}\)?|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b', str(text))))

            def contains_spam_keywords(text):
                spam_keywords = ["buy now", "call now", "visit us", "free", "limited offer", "click here", "guaranteed"]
                return int(any(keyword.lower() in str(text).lower() for keyword in spam_keywords))

            def contains_irrelevant_content(text):
                text = text.lower()
                irrelevant_keywords = [
                    "government", "politics", "covid", "election", "prime minister", "president",
                    "stock market", "bitcoin", "vaccines", "religion", "conspiracy"
                ]
                return int(any(kw in text for kw in irrelevant_keywords))

            def contains_rant_keywords(text):
                text = text.lower()
                rant_keywords = ['worst', 'never again', 'disgusting', 'horrible', 'awful', 'pathetic', 'terrible']
                return int(any(kw in text for kw in rant_keywords))

            def is_low_effort(text):
                words = text.lower().split()
                low_effort_phrases = ['ok', 'good', 'bad', 'nice', 'cool', 'fine', 'meh']
                return int(len(words) <= 2 or any(text == p for p in low_effort_phrases))

            def assign_label(row):
                if row['is_promotional'] == 1:
                    return "advertisement"
                elif row['is_rant_or_fake'] == 1:
                    return "rant"
                elif row['is_low_effort'] == 1:
                    return "spam"
                elif row['is_irrelevant'] == 1:
                    return "irrelevant"
                else:
                    return "legitimate"

            df['has_url'] = df['text'].apply(has_url)
            df['has_email'] = df['text'].apply(has_email)
            df['has_phone'] = df['text'].apply(has_phone_number)
            df['has_spam_keywords'] = df['text'].apply(contains_spam_keywords)
            df['is_promotional'] = df[['has_url', 'has_email', 'has_phone', 'has_spam_keywords']].sum(axis=1).apply(
                lambda x: 1 if x > 0 else 0
            )

            #irrelevant
            df['is_irrelevant'] = df['text'].apply(contains_irrelevant_content)

            #rant
            df['all_caps_words'] = df['text'].apply(lambda x: sum(1 for word in str(x).split() if word.isupper()))
            df['num_exclamations'] = df['text'].apply(lambda x: str(x).count('!') if pd.notna(x) else 0)
            df['contains_rant'] = df['text'].apply(contains_rant_keywords)
            df['sentiment_score'] = df['text'].apply(lambda x: TextBlob(x).sentiment.polarity)
            df['very_negative_sentiment'] = df['sentiment_score'].apply(lambda x: 1 if x < -0.5 else 0)
            df['is_rant_or_fake'] = df[
                ['all_caps_words', 'num_exclamations', 'contains_rant', 'very_negative_sentiment']].sum(axis=1).apply(
                lambda x: 1 if x > 1 else 0)

            #low effort
            df['review_length'] = df['text'].apply(len)
            df['is_low_effort'] = df['text'].apply(is_low_effort)

            #assigning labels
            df['labels'] = df.apply(assign_label, axis=1)
            df = df[['text', 'labels']].dropna()
            sample_reviews = list(zip(df['text'], df['labels']))
            
            # Convert to DataFrame with consistent column names
            df = pd.DataFrame(sample_reviews, columns=['review_text', 'category'])
            
        except Exception as e:
            print(f"Failed to download dataset from Kaggle: {e}")
            print("Using built-in sample data instead...")
            
            # Fallback to built-in sample data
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
        
        # Add some edge cases for testing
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

        # start of code added
        class_counts = Counter(y)
        valid_classes = {label for label, count in class_counts.items() if count >= 2}
        mask = np.isin(y, list(valid_classes))
        X_filtered = X[mask]
        y_filtered = y[mask]
        # end of code added

        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, test_size=0.2, random_state=42, stratify=y_filtered
        )
        input_dim = X.shape[1]
        self._build_model(input_dim)
        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        if hasattr(self.model, "predict_proba"):
            y_pred_proba = self.model.predict_proba(X_test)
        else:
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
            labels=range(len(self.label_encoder.classes_)),  # e.g. [0, 1, 2, 3]
            target_names=self.label_encoder.classes_,
            zero_division=0  # Optional: avoids warnings for missing classes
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
    if SENTENCE_TRANSFORMERS_AVAILABLE:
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
