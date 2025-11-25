import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
import os
import glob

nltk.download('stopwords', quiet=True)

# Load dataset(s) - supports single or multiple CSV files
def load_data(dataset_paths=None):
    """
    Load one or more datasets from CSV files.
    
    Parameters:
    -----------
    dataset_paths : str, list, or None
        - If None: loads default 'dataset/fake_job_postings.csv'
        - If str: loads single CSV file
        - If list: loads and merges multiple CSV files
    
    Returns:
    --------
    DataFrame with combined data from all sources
    """
    if dataset_paths is None:
        # Default dataset
        dataset_paths = ["dataset/fake_job_postings.csv"]
    elif isinstance(dataset_paths, str):
        # Single dataset path
        dataset_paths = [dataset_paths]
    
    dataframes = []
    
    for path in dataset_paths:
        if os.path.exists(path):
            print(f"📂 Loading dataset: {path}")
            df = pd.read_csv(path)
            dataframes.append(df)
            print(f"   ✓ Loaded {len(df)} records")
        else:
            print(f"⚠️  Warning: Dataset not found: {path}")
    
    if not dataframes:
        raise FileNotFoundError("No valid datasets found!")
    
    # Merge all datasets
    if len(dataframes) > 1:
        print(f"\n🔗 Merging {len(dataframes)} datasets...")
        data = pd.concat(dataframes, ignore_index=True)
        print(f"✓ Total records: {len(data)}")
    else:
        data = dataframes[0]
    
    # Remove duplicates if any
    initial_count = len(data)
    data = data.drop_duplicates(subset=['title', 'description'], keep='first')
    if len(data) < initial_count:
        print(f"🗑️  Removed {initial_count - len(data)} duplicate records")
    
    return data


def load_all_datasets_from_folder(folder_path="dataset"):
    """
    Automatically load all CSV files from a folder.
    
    Parameters:
    -----------
    folder_path : str
        Path to folder containing CSV files
    
    Returns:
    --------
    List of CSV file paths
    """
    csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
    return csv_files if csv_files else None

# Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Remove stopwords
def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return " ".join(filtered_words)

# Full preprocessing pipeline
def preprocess_data(dataset_paths=None, use_all_datasets=False):
    """
    Preprocess job posting data.
    
    Parameters:
    -----------
    dataset_paths : str, list, or None
        Path(s) to dataset CSV file(s)
    use_all_datasets : bool
        If True, automatically loads all CSV files from dataset folder
    
    Returns:
    --------
    Preprocessed DataFrame
    """
    if use_all_datasets:
        dataset_paths = load_all_datasets_from_folder()
        print(f"\n📚 Auto-loading all datasets from 'dataset/' folder")
    
    data = load_data(dataset_paths)
    
    # Ensure required columns exist
    required_columns = ['title', 'description', 'fraudulent']
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    print(f"\n🔍 Dataset Info:")
    print(f"   Total records: {len(data)}")
    if 'fraudulent' in data.columns:
        print(f"   Real jobs: {len(data[data['fraudulent'] == 0])}")
        print(f"   Fake jobs: {len(data[data['fraudulent'] == 1])}")
        print(f"   Fake ratio: {(data['fraudulent'].sum() / len(data) * 100):.2f}%")
    
    # Use important text columns
    data['title'] = data['title'].fillna('')
    data['description'] = data['description'].fillna('')
    data['requirements'] = data['requirements'].fillna('') if 'requirements' in data.columns else ''
    data['benefits'] = data['benefits'].fillna('') if 'benefits' in data.columns else ''

    # Combine all relevant text fields for better feature representation
    data['combined_text'] = (
        data['title'] + " " +
        data['description'] + " " +
        (data['requirements'] if isinstance(data['requirements'], pd.Series) else '') + " " +
        (data['benefits'] if isinstance(data['benefits'], pd.Series) else '') + " " +
        (data['company_profile'].fillna('') if 'company_profile' in data.columns else '') + " " +
        (data['employment_type'].fillna('') if 'employment_type' in data.columns else '')
    )

    # Apply cleaning to combined text
    print("\n🧹 Cleaning text data...")
    data['clean_text'] = data['combined_text'].apply(clean_text)
    data['clean_text'] = data['clean_text'].apply(remove_stopwords)

    print("\n✅ Preprocessing Complete")
    print("\nSample processed data:")
    print(data[['title', 'clean_text']].head(3))
    
    return data


if __name__ == "__main__":
    preprocess_data()
