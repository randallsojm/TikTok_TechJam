# 🍽️ ML-Based Google Location Review Quality Evaluation System

A comprehensive machine learning system that automatically detects and classifies Google location reviews into different categories:
- **Legitimate** reviews from actual visitors
- **Spam** reviews with excessive praise or generic content
- **Advertisement** content with promotional links/contact info
- **Irrelevant** content unrelated to the location
- **Rant** reviews with excessive negativity

## 🚀 Features

- **Automatic Review Classification** using machine learning
- **Multiple ML Approaches**: TF-IDF + Logistic Regression, TF-IDF + Random Forest, Sentence Embeddings
- **Real-time Prediction** for new reviews
- **Built-in Sample Data** with fallback options
- **Kaggle Dataset Integration** for real restaurant reviews
- **Comprehensive Evaluation** with accuracy and F1-score metrics

## 📋 Prerequisites

- **Python 3.9+** (recommended: Python 3.9)
- **Conda** or **Miniconda** (for environment management)
- **Git** (for cloning the repository)

## 🛠️ Installation

### Step 1: Clone the Repository
```bash
git clone <your-repository-url>
cd "Tiktok techjam 2/Tiktok techjam"
```

### Step 2: Create and Activate Conda Environment
```bash
# Create a new conda environment
conda create -n tiktok python=3.9 -y

# Activate the environment
conda activate tiktok
```

### Step 3: Install Required Packages
```bash
# Install all required packages
pip install pandas numpy scikit-learn nltk textblob requests kagglehub sentence-transformers
```

**Alternative installation methods:**
```bash
# Using conda (some packages may not be available)
conda install pandas numpy scikit-learn nltk -y
conda install -c conda-forge textblob requests kagglehub sentence-transformers -y

# Or install from requirements.txt
pip install -r requirements.txt
```

## 🎯 Quick Start

### Basic Usage
```python
from run_review_evaluation import ReviewQualityEvaluator

# Create evaluator with default settings (TF-IDF + Logistic Regression)
evaluator = ReviewQualityEvaluator()

# Run complete pipeline
results = evaluator.run_complete_pipeline()

# Predict quality of a new review
prediction = evaluator.predict_review_quality("Great food and service!")
print(f"Category: {prediction['predicted_category']}")
print(f"Confidence: {prediction['confidence']:.3f}")
```

### Run the Demo
```bash
# Make sure you're in the tiktok environment
conda activate tiktok

# Run the demonstration
python run_review_evaluation.py
```

## 🔧 Configuration Options

### Model Types
```python
# Logistic Regression (default)
evaluator = ReviewQualityEvaluator(model_type="logreg")

# Random Forest
evaluator = ReviewQualityEvaluator(model_type="rf")

# With Sentence Embeddings (requires sentence-transformers)
evaluator = ReviewQualityEvaluator(use_embeddings=True, model_type="logreg")
```

### Feature Extraction
- **TF-IDF Vectorization** (default): Fast, interpretable, good baseline
- **Sentence Embeddings**: More semantic understanding, higher accuracy

## 📊 Understanding the Output

### Model Performance
- **Accuracy**: Overall percentage of correct predictions
- **F1-Score**: Balanced measure of precision and recall
- **Classification Report**: Detailed metrics for each category
- **Confusion Matrix**: Shows prediction vs. actual distribution

### Prediction Results
```python
{
    'predicted_category': 'spam',
    'confidence': 0.85,
    'probabilities': {
        'legitimate': 0.05,
        'spam': 0.85,
        'advertisement': 0.08,
        'irrelevant': 0.01,
        'rant': 0.01
    }
}
```

## 🗂️ Project Structure

```
Tiktok techjam/
├── run_review_evaluation.py      # Main ML pipeline
├── dataset_download_helper.py    # Utility for data downloads
├── requirements.txt              # Package dependencies
├── README.md                     # This file
└── .venv/                       # Virtual environment (if using venv)
```

## 🔍 How It Works

### 1. Data Preparation
- Attempts to download real restaurant reviews from Kaggle
- Falls back to built-in sample data if download fails
- Automatically labels reviews using rule-based logic

### 2. Text Preprocessing
- Converts to lowercase
- Removes URLs, emails, phone numbers
- Eliminates punctuation and stopwords
- Applies lemmatization

### 3. Feature Extraction
- **TF-IDF**: Converts text to numerical vectors
- **Embeddings**: Uses pre-trained neural networks

### 4. Model Training
- Splits data into training (80%) and testing (20%)
- Trains selected ML model
- Evaluates performance metrics

### 5. Prediction
- Processes new review text
- Extracts features using trained model
- Returns prediction with confidence scores

## 🚨 Troubleshooting

### Common Issues and Solutions

#### Issue: "No module named 'sklearn'"
**Solution:**
```bash
# Make sure you're in the right environment
conda activate tiktok

# Install scikit-learn
pip install scikit-learn
```

#### Issue: "No module named 'kagglehub'"
**Solution:**
```bash
pip install kagglehub
```

#### Issue: Debugger using wrong Python interpreter
**Solution:**
1. Find your conda Python path:
   ```bash
   conda info --envs
   # Look for the path to your tiktok environment
   ```

2. In VS Code/Cursor:
   - Press `Ctrl+Shift+P`
   - Type "Python: Select Interpreter"
   - Choose the Python from your conda environment:
     ```
     C:\Users\randall\miniconda3\envs\tiktok\python.exe
     ```

#### Issue: NLTK data not found
**Solution:**
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Environment Issues

#### If conda environment is corrupted:
```bash
# Remove and recreate the environment
conda env remove -n tiktok
conda create -n tiktok python=3.9 -y
conda activate tiktok
pip install pandas numpy scikit-learn nltk textblob requests kagglehub sentence-transformers
```

#### If packages conflict:
```bash
# Clean install
conda clean --all
pip install --upgrade pip
pip install pandas numpy scikit-learn nltk textblob requests kagglehub sentence-transformers
```

## 📈 Performance Tips

### For Better Accuracy
1. **Use more training data**: The system works better with larger datasets
2. **Try different models**: Random Forest often performs better than Logistic Regression
3. **Enable embeddings**: Sentence embeddings provide better semantic understanding
4. **Tune hyperparameters**: Adjust model parameters for your specific use case

### For Faster Processing
1. **Use TF-IDF**: Faster than sentence embeddings
2. **Reduce features**: Lower `max_features` in TfidfVectorizer
3. **Use smaller models**: Logistic Regression is faster than Random Forest

## 🔒 Security and Privacy

- **No data is sent to external servers** (except Kaggle for dataset download)
- **All processing is done locally** on your machine
- **No personal information is collected** or stored
- **Built-in sample data** ensures privacy when external sources fail

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

If you encounter issues:

1. **Check this README** for troubleshooting steps
2. **Verify your environment** is set up correctly
3. **Check package versions** are compatible
4. **Open an issue** with detailed error information

## 🎉 Success Indicators

Your setup is working correctly when you see:
- ✅ All import messages show success
- ✅ NLTK data downloads automatically
- ✅ Kaggle dataset downloads (or falls back gracefully)
- ✅ Models train successfully
- ✅ Accuracy scores above 80%
- ✅ Individual predictions work correctly

---

**Happy Review Classification! 🚀**
