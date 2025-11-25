"""
Dataset Validator and Converter
Helps prepare new datasets for training
"""

import pandas as pd
import sys
import os

def validate_dataset(file_path):
    """
    Validate that a dataset has the required format.
    
    Parameters:
    -----------
    file_path : str
        Path to CSV file to validate
    
    Returns:
    --------
    tuple: (is_valid, issues_list)
    """
    issues = []
    
    if not os.path.exists(file_path):
        return False, [f"File not found: {file_path}"]
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        return False, [f"Error reading CSV: {e}"]
    
    # Check required columns
    required = ['title', 'description', 'fraudulent']
    missing = [col for col in required if col not in df.columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")
    
    # Check fraudulent column values
    if 'fraudulent' in df.columns:
        unique_vals = df['fraudulent'].unique()
        if not all(val in [0, 1, '0', '1'] for val in unique_vals if pd.notna(val)):
            issues.append(f"'fraudulent' column should contain only 0 or 1. Found: {unique_vals}")
    
    # Check for empty dataset
    if len(df) == 0:
        issues.append("Dataset is empty!")
    
    # Check for too many missing values
    if 'description' in df.columns:
        missing_desc = df['description'].isna().sum()
        if missing_desc > len(df) * 0.5:
            issues.append(f"Too many missing descriptions: {missing_desc}/{len(df)}")
    
    return len(issues) == 0, issues


def show_dataset_info(file_path):
    """Display information about a dataset."""
    df = pd.read_csv(file_path)
    
    print(f"\n{'='*60}")
    print(f"Dataset: {file_path}")
    print(f"{'='*60}")
    print(f"Total records: {len(df)}")
    print(f"\nColumns: {list(df.columns)}")
    
    if 'fraudulent' in df.columns:
        print(f"\nLabel Distribution:")
        print(f"  Real jobs (0): {len(df[df['fraudulent'] == 0])}")
        print(f"  Fake jobs (1): {len(df[df['fraudulent'] == 1])}")
        fake_ratio = (df['fraudulent'].sum() / len(df)) * 100
        print(f"  Fake ratio: {fake_ratio:.2f}%")
    
    print(f"\nMissing values:")
    for col in df.columns:
        missing = df[col].isna().sum()
        if missing > 0:
            print(f"  {col}: {missing} ({missing/len(df)*100:.1f}%)")
    
    print(f"\nSample data:")
    print(df.head(2)[['title', 'fraudulent']].to_string())
    print(f"{'='*60}\n")


def convert_dataset(input_file, output_file, column_mapping=None, label_mapping=None):
    """
    Convert a dataset to the required format.
    
    Parameters:
    -----------
    input_file : str
        Path to input CSV
    output_file : str
        Path to save converted CSV
    column_mapping : dict
        Map of {original_column: new_column_name}
        Example: {'job_title': 'title', 'job_desc': 'description'}
    label_mapping : dict
        Map label values to 0/1
        Example: {'real': 0, 'fake': 1}
    """
    df = pd.read_csv(input_file)
    
    # Rename columns if mapping provided
    if column_mapping:
        df = df.rename(columns=column_mapping)
        print(f"✓ Renamed columns: {column_mapping}")
    
    # Convert labels if mapping provided
    if label_mapping and 'fraudulent' in df.columns:
        df['fraudulent'] = df['fraudulent'].map(label_mapping)
        print(f"✓ Converted labels: {label_mapping}")
    
    # Ensure fraudulent column is numeric
    if 'fraudulent' in df.columns:
        df['fraudulent'] = pd.to_numeric(df['fraudulent'], errors='coerce')
    
    # Save
    df.to_csv(output_file, index=False)
    print(f"✓ Saved converted dataset to: {output_file}")
    
    # Validate
    is_valid, issues = validate_dataset(output_file)
    if is_valid:
        print("✓ Dataset is valid and ready to use!")
    else:
        print("⚠ Warning: Issues found:")
        for issue in issues:
            print(f"  - {issue}")


def merge_datasets(dataset_paths, output_file):
    """
    Merge multiple datasets into one.
    
    Parameters:
    -----------
    dataset_paths : list
        List of CSV file paths
    output_file : str
        Path to save merged dataset
    """
    dataframes = []
    
    for path in dataset_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            dataframes.append(df)
            print(f"✓ Loaded: {path} ({len(df)} records)")
        else:
            print(f"✗ Not found: {path}")
    
    if not dataframes:
        print("No datasets to merge!")
        return
    
    # Merge
    merged = pd.concat(dataframes, ignore_index=True)
    print(f"\n✓ Merged {len(dataframes)} datasets: {len(merged)} total records")
    
    # Remove duplicates
    initial = len(merged)
    merged = merged.drop_duplicates(subset=['title', 'description'], keep='first')
    if len(merged) < initial:
        print(f"✓ Removed {initial - len(merged)} duplicates")
    
    # Save
    merged.to_csv(output_file, index=False)
    print(f"✓ Saved to: {output_file}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Dataset Validator and Converter Tool")
    print("="*60)
    
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python src/dataset_tools.py validate <file.csv>")
        print("  python src/dataset_tools.py info <file.csv>")
        print("  python src/dataset_tools.py convert <input.csv> <output.csv>")
        print("  python src/dataset_tools.py merge <file1.csv> <file2.csv> ... <output.csv>")
        print("\nExamples:")
        print("  python src/dataset_tools.py info dataset/fake_job_postings.csv")
        print("  python src/dataset_tools.py validate dataset/new_data.csv")
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "validate":
        if len(sys.argv) < 3:
            print("Error: Please provide a file path")
            sys.exit(1)
        
        file_path = sys.argv[2]
        is_valid, issues = validate_dataset(file_path)
        
        if is_valid:
            print(f"\n✓ {file_path} is valid!")
            show_dataset_info(file_path)
        else:
            print(f"\n✗ {file_path} has issues:")
            for issue in issues:
                print(f"  - {issue}")
    
    elif command == "info":
        if len(sys.argv) < 3:
            print("Error: Please provide a file path")
            sys.exit(1)
        
        show_dataset_info(sys.argv[2])
    
    elif command == "convert":
        if len(sys.argv) < 4:
            print("Error: Please provide input and output file paths")
            sys.exit(1)
        
        # Example conversion - modify as needed
        convert_dataset(
            sys.argv[2], 
            sys.argv[3],
            column_mapping={'job_title': 'title', 'job_description': 'description'},
            label_mapping={'fake': 1, 'real': 0}
        )
    
    elif command == "merge":
        if len(sys.argv) < 4:
            print("Error: Please provide at least 2 files to merge and an output file")
            sys.exit(1)
        
        input_files = sys.argv[2:-1]
        output_file = sys.argv[-1]
        merge_datasets(input_files, output_file)
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)
