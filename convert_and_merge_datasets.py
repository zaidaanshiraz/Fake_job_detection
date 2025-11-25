"""
Convert and merge all your datasets into a single unified format
"""

import pandas as pd
import os

print("="*70)
print("Converting and Merging All Datasets")
print("="*70)

# ============================================================================
# DATASET 1: fake_job_postings.csv (Original - already correct format)
# ============================================================================
print("\n📂 Loading Dataset 1: fake_job_postings.csv")
df1 = pd.read_csv('dataset/fake_job_postings.csv')
print(f"   ✓ Loaded: {len(df1)} records")

# Keep only necessary columns and standardize
df1_clean = pd.DataFrame({
    'title': df1['title'],
    'description': df1['description'].fillna('') + ' ' + df1['requirements'].fillna('') + ' ' + df1['benefits'].fillna(''),
    'company_profile': df1['company_profile'].fillna(''),
    'requirements': df1['requirements'].fillna(''),
    'benefits': df1['benefits'].fillna(''),
    'employment_type': df1['employment_type'].fillna(''),
    'fraudulent': df1['fraudulent']
})
print(f"   ✓ Standardized: {len(df1_clean)} records")


# ============================================================================
# DATASET 2: CompiledjobListNigeria.csv
# ============================================================================
print("\n📂 Loading Dataset 2: CompiledjobListNigeria.csv")
df2 = pd.read_csv('dataset/CompiledjobListNigeria.csv')
print(f"   ✓ Loaded: {len(df2)} records")

# Convert column names to match our format
df2_clean = pd.DataFrame({
    'title': df2['job_title'],
    'description': df2['job_desc'].fillna('') + ' ' + df2['job_requirement'].fillna(''),
    'company_profile': df2['company_desc'].fillna(''),
    'requirements': df2['job_requirement'].fillna(''),
    'benefits': '',  # Not available in this dataset
    'employment_type': df2['employment_type'].fillna(''),
    'fraudulent': df2['label']  # 0 = real, 1 = fake
})
print(f"   ✓ Converted: {len(df2_clean)} records")
print(f"   ✓ Real jobs: {len(df2_clean[df2_clean['fraudulent'] == 0])}")
print(f"   ✓ Fake jobs: {len(df2_clean[df2_clean['fraudulent'] == 1])}")


# ============================================================================
# DATASET 3: processed_labeled_dataset_without_encoding.csv
# ============================================================================
print("\n📂 Loading Dataset 3: processed_labeled_dataset_without_encoding.csv")
df3 = pd.read_csv('dataset/processed_labeled_dataset_without_encoding.csv')
print(f"   ✓ Loaded: {len(df3)} records")

# Convert to our format
df3_clean = pd.DataFrame({
    'title': df3['job_title'],
    'description': df3['job_desc'].fillna('') + ' ' + df3['skills_desc'].fillna(''),
    'company_profile': df3['company_profile'].fillna(''),
    'requirements': df3['skills_desc'].fillna(''),
    'benefits': '',  # Not available
    'employment_type': df3['employment_type'].fillna(''),
    'fraudulent': df3['fraudulent']
})
print(f"   ✓ Converted: {len(df3_clean)} records")
print(f"   ✓ Real jobs: {len(df3_clean[df3_clean['fraudulent'] == 0])}")
print(f"   ✓ Fake jobs: {len(df3_clean[df3_clean['fraudulent'] == 1])}")


# ============================================================================
# DATASET 4: sample_data.csv (skip - only 10 records, likely for testing)
# ============================================================================
print("\n📂 Skipping: sample_data.csv (only 10 records - test data)")


# ============================================================================
# MERGE ALL DATASETS
# ============================================================================
print("\n" + "="*70)
print("Merging All Datasets")
print("="*70)

# Combine all dataframes
all_data = pd.concat([df1_clean, df2_clean, df3_clean], ignore_index=True)
print(f"\n✓ Total records before deduplication: {len(all_data)}")

# Remove rows with missing labels (NaN in fraudulent column)
initial_with_nan = len(all_data)
all_data = all_data.dropna(subset=['fraudulent'])
if len(all_data) < initial_with_nan:
    print(f"✓ Removed {initial_with_nan - len(all_data)} records with missing labels")

# Ensure fraudulent column is integer (0 or 1)
all_data['fraudulent'] = all_data['fraudulent'].astype(int)

# Remove duplicates based on title and description
initial_count = len(all_data)
all_data = all_data.drop_duplicates(subset=['title', 'description'], keep='first')
duplicates_removed = initial_count - len(all_data)
if duplicates_removed > 0:
    print(f"✓ Removed {duplicates_removed} duplicate records")

print(f"✓ Final total records: {len(all_data)}")

# Show distribution
real_count = len(all_data[all_data['fraudulent'] == 0])
fake_count = len(all_data[all_data['fraudulent'] == 1])
fake_ratio = (fake_count / len(all_data)) * 100

print(f"\n📊 Final Dataset Distribution:")
print(f"   Real jobs: {real_count} ({100-fake_ratio:.2f}%)")
print(f"   Fake jobs: {fake_count} ({fake_ratio:.2f}%)")


# ============================================================================
# SAVE MERGED DATASET
# ============================================================================
output_file = 'dataset/merged_all_datasets.csv'
all_data.to_csv(output_file, index=False)

print(f"\n✅ Saved merged dataset to: {output_file}")
print(f"\n{'='*70}")
print("Next Steps:")
print("="*70)
print("""
1. Your datasets have been merged into: dataset/merged_all_datasets.csv

2. Edit src/train_model.py line 24 to:
   data = preprocess_data('dataset/merged_all_datasets.csv')

3. Run training:
   python src\\train_model.py

4. The model will now train on ALL your datasets combined!
""")
print("="*70)
