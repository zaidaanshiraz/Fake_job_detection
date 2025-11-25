"""
Example: Training with Multiple Datasets
This script shows different ways to train your model with multiple datasets
"""

from src.preprocess import preprocess_data
import pandas as pd

print("\n" + "="*70)
print("EXAMPLE: Training with Multiple Datasets")
print("="*70)

# ============================================================================
# METHOD 1: Use all datasets in the folder automatically
# ============================================================================
print("\n📚 METHOD 1: Auto-load all datasets from 'dataset/' folder")
print("-" * 70)

# This will load and merge ALL .csv files in the dataset folder
# Uncomment to use:
# data = preprocess_data(use_all_datasets=True)

print("✓ To use: data = preprocess_data(use_all_datasets=True)")
print("  This loads every CSV in dataset/ folder automatically")


# ============================================================================
# METHOD 2: Load specific datasets
# ============================================================================
print("\n📁 METHOD 2: Load specific datasets")
print("-" * 70)

# Specify exactly which datasets to use
# Uncomment to use:
# data = preprocess_data([
#     'dataset/fake_job_postings.csv',
#     'dataset/kaggle_jobs_2024.csv',
#     'dataset/my_custom_data.csv'
# ])

print("✓ To use: data = preprocess_data(['file1.csv', 'file2.csv', ...])")
print("  Good when you want control over which datasets to include")


# ============================================================================
# METHOD 3: Load single dataset (default)
# ============================================================================
print("\n📄 METHOD 3: Single dataset (default behavior)")
print("-" * 70)

# Uses only the default dataset
data = preprocess_data()

print("✓ To use: data = preprocess_data()")
print("  Uses default 'dataset/fake_job_postings.csv'")


# ============================================================================
# EXAMPLE: Creating a custom combined dataset
# ============================================================================
print("\n\n🔧 BONUS: Creating a Combined Dataset Manually")
print("="*70)

# If you want to combine datasets with custom logic:
"""
# Load multiple datasets
df1 = pd.read_csv('dataset/fake_job_postings.csv')
df2 = pd.read_csv('dataset/another_dataset.csv')

# Combine them
combined = pd.concat([df1, df2], ignore_index=True)

# Remove duplicates
combined = combined.drop_duplicates(subset=['title', 'description'])

# Balance if needed
real_jobs = combined[combined['fraudulent'] == 0]
fake_jobs = combined[combined['fraudulent'] == 1]

print(f"Real jobs: {len(real_jobs)}")
print(f"Fake jobs: {len(fake_jobs)}")

# Save combined dataset
combined.to_csv('dataset/combined_dataset.csv', index=False)

# Then train on it
data = preprocess_data('dataset/combined_dataset.csv')
"""

print("✓ See commented code above for manual dataset combination")
print("  Useful for advanced data preprocessing")


# ============================================================================
# USAGE IN train_model.py
# ============================================================================
print("\n\n🚀 HOW TO USE IN train_model.py")
print("="*70)

print("""
Just replace line 24 in src/train_model.py with one of these:

# Option 1: All datasets in folder
data = preprocess_data(use_all_datasets=True)

# Option 2: Specific datasets
data = preprocess_data([
    'dataset/fake_job_postings.csv',
    'dataset/my_new_data.csv'
])

# Option 3: Single dataset (current)
data = preprocess_data()

Then run: python src\\train_model.py
""")


# ============================================================================
# DATASET VALIDATION EXAMPLE
# ============================================================================
print("\n📋 VALIDATING DATASETS")
print("="*70)

print("""
Before training with a new dataset, validate it:

python src\\dataset_tools.py info dataset\\your_file.csv
python src\\dataset_tools.py validate dataset\\your_file.csv

This checks:
- Required columns exist (title, description, fraudulent)
- Labels are correct format (0/1)
- No critical missing data
- Shows dataset statistics
""")


# ============================================================================
# EXPECTED IMPROVEMENTS
# ============================================================================
print("\n💪 EXPECTED IMPROVEMENTS WITH MORE DATA")
print("="*70)

print("""
Training with multiple datasets can:

✓ Increase accuracy by 2-5%
✓ Better generalization to new job postings
✓ Reduce false positives on legitimate jobs
✓ Handle diverse job posting styles
✓ More robust to variations in formatting

Example:
- Current: 97.83% accuracy on single dataset
- Potential: 98-99%+ accuracy with diverse datasets
""")


# ============================================================================
# RECOMMENDATIONS
# ============================================================================
print("\n🎯 RECOMMENDATIONS")
print("="*70)

print("""
1. Start with use_all_datasets=True for simplicity
2. Validate each new dataset before adding
3. Check model performance after retraining
4. Keep datasets diverse (different sources)
5. Aim for 10,000+ total job postings
6. Balance real vs fake ratio (should be 80-90% real)
7. Test on real jobs from Glassdoor/LinkedIn after training

Happy training! 🚀
""")

print("="*70 + "\n")
