"""
Dataset Download Helper
Provides robust dataset downloading with fallback options and error handling
"""

import os
import pandas as pd
import requests
from pathlib import Path
import time
import hashlib

def download_with_retry(url, filepath, max_retries=3, chunk_size=8192):
    """
    Download a file with retry logic and progress tracking
    """
    for attempt in range(max_retries):
        try:
            print(f"Download attempt {attempt + 1}/{max_retries}")
            
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            print(f"\rDownload progress: {percent:.1f}%", end='', flush=True)
            
            print(f"\nDownload completed: {filepath}")
            return True
            
        except Exception as e:
            print(f"Download attempt {attempt + 1} failed: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print("All download attempts failed")
                return False
    
    return False

def verify_file_integrity(filepath, expected_md5=None):
    """
    Verify file integrity using MD5 checksum
    """
    if not os.path.exists(filepath):
        return False
    
    if expected_md5:
        with open(filepath, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
            return file_hash == expected_md5
    
    # If no expected MD5, just check if file is readable
    try:
        pd.read_csv(filepath, nrows=5)
        return True
    except:
        return False

def get_alternative_datasets():
    """
    Return alternative dataset sources if Kaggle download fails
    """
    return {
        "sample_restaurant_reviews": [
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
    }

def create_sample_dataset():
    """
    Create a comprehensive sample dataset for testing
    """
    sample_data = get_alternative_datasets()["sample_restaurant_reviews"]
    df = pd.DataFrame(sample_data, columns=['review_text', 'category'])
    
    # Add some edge cases for testing
    df = pd.concat([df, df.iloc[:2]], ignore_index=True)
    df.loc[len(df)] = ["", "legitimate"]
    df.loc[len(df)] = [None, "spam"]
    
    return df

def clear_kaggle_cache():
    """
    Clear Kaggle cache to resolve corruption issues
    """
    cache_paths = [
        os.path.expanduser("~/.cache/kagglehub"),
        os.path.expanduser("~/.kaggle"),
        os.path.expanduser("~/AppData/Local/kaggle"),
    ]
    
    for cache_path in cache_paths:
        if os.path.exists(cache_path):
            try:
                import shutil
                shutil.rmtree(cache_path)
                print(f"Cleared cache: {cache_path}")
            except Exception as e:
                print(f"Failed to clear cache {cache_path}: {e}")

if __name__ == "__main__":
    # Test the helper functions
    print("Dataset Download Helper")
    print("=" * 50)
    
    # Test sample dataset creation
    df = create_sample_dataset()
    print(f"Created sample dataset with {len(df)} reviews")
    print(f"Categories: {df['category'].value_counts().to_dict()}")
    
    # Show cache clearing options
    print("\nTo clear Kaggle cache, run:")
    print("python -c \"from dataset_download_helper import clear_kaggle_cache; clear_kaggle_cache()\"")
