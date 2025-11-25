# Training with Multiple Datasets - Complete Guide

## Why Use Multiple Datasets?

Training on multiple datasets can significantly improve your model:

1. **Better Generalization** - Learns from diverse sources
2. **Reduced Bias** - Not limited to single data source patterns
3. **More Training Data** - Larger dataset = better learning
4. **Real-world Robustness** - Handles various job posting styles

## Where to Find Additional Datasets

### Free Job Posting Datasets:

1. **Kaggle Datasets**
   - Search for: "fake job postings", "job scam detection", "employment fraud"
   - Popular: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
   
2. **University Research Datasets**
   - EMSCAD (Employment Scam Aegean Dataset)
   - Academic repositories
   
3. **GitHub Datasets**
   - Search: "fake job dataset", "job fraud detection"
   
4. **Create Your Own**
   - Scrape legitimate jobs from LinkedIn, Indeed, Glassdoor
   - Label suspicious postings you find online
   - Ensure proper consent and follow terms of service

## Dataset Requirements

Your CSV file must have these columns:
- `title` - Job title (required)
- `description` - Job description (required)
- `fraudulent` - 0 for real, 1 for fake (required)

Optional (but helpful) columns:
- `requirements`
- `benefits`
- `company_profile`
- `employment_type`
- `location`
- `salary_range`

## How to Add New Datasets

### Method 1: Single Additional Dataset

```python
# In train_model.py, modify line 24:
data = preprocess_data('dataset/new_dataset.csv')
```

### Method 2: Multiple Specific Datasets

```python
# In train_model.py, modify line 24:
data = preprocess_data([
    'dataset/fake_job_postings.csv',
    'dataset/kaggle_jobs.csv',
    'dataset/my_custom_data.csv'
])
```

### Method 3: Load All Datasets from Folder

```python
# In train_model.py, modify line 24:
data = preprocess_data(use_all_datasets=True)
```

This will automatically load and merge ALL CSV files in the `dataset/` folder.

## Step-by-Step: Adding a New Dataset

### 1. Download/Prepare Your Dataset

Make sure it has the required columns: `title`, `description`, `fraudulent`

### 2. Place in Dataset Folder

```
dataset/
├── fake_job_postings.csv      # Original
├── kaggle_jobs_2024.csv        # New dataset
└── linkedin_scrape.csv         # Another new dataset
```

### 3. Verify Column Names

Open the CSV and ensure columns match:
- `fraudulent` column should be 0 or 1 (not "real"/"fake")
- Rename columns if needed to match requirements

### 4. Train with Multiple Datasets

**Option A: Edit train_model.py**
```python
data = preprocess_data(use_all_datasets=True)
```

**Option B: Create custom training script**
```python
from preprocess import preprocess_data

# Load specific datasets
data = preprocess_data([
    'dataset/fake_job_postings.csv',
    'dataset/my_new_dataset.csv'
])
```

### 5. Run Training

```bash
python src\train_model.py
```

## Example: Converting Dataset Format

If your dataset has different column names:

```python
import pandas as pd

# Load your dataset
df = pd.read_csv('dataset/other_format.csv')

# Rename columns to match expected format
df = df.rename(columns={
    'job_title': 'title',
    'job_desc': 'description',
    'is_scam': 'fraudulent'
})

# Convert labels if needed (e.g., "fake"/"real" to 1/0)
df['fraudulent'] = df['fraudulent'].map({'fake': 1, 'real': 0})

# Save in correct format
df.to_csv('dataset/converted_dataset.csv', index=False)
```

## Data Augmentation Tips

### Balance Your Dataset

If you have too many real jobs vs fake jobs (or vice versa):

1. The code already uses **SMOTE** to balance classes automatically
2. You can also manually balance:

```python
from sklearn.utils import resample

# Separate majority and minority classes
df_majority = df[df.fraudulent==0]
df_minority = df[df.fraudulent==1]

# Upsample minority class
df_minority_upsampled = resample(df_minority, 
                                 replace=True,
                                 n_samples=len(df_majority),
                                 random_state=42)

# Combine
df_balanced = pd.concat([df_majority, df_minority_upsampled])
```

### Clean Your Data

Before training, ensure:
- No missing values in critical fields
- Remove exact duplicates
- Remove entries with very short descriptions
- Verify labels are correct

## Testing After Retraining

After training with new datasets:

1. Check model metrics in console output
2. Test in Streamlit app with real jobs from:
   - Glassdoor
   - LinkedIn
   - Indeed
   - Company websites

3. Test with known fake/suspicious postings

4. Compare performance with previous model

## Advanced: Creating a Diverse Dataset

Mix different sources:

```python
datasets = [
    'dataset/fake_job_postings.csv',     # Original Kaggle dataset
    'dataset/scraped_real_jobs.csv',      # Legitimate scraped jobs
    'dataset/reported_scams.csv',         # Known scam postings
    'dataset/academic_research.csv'       # University research data
]

data = preprocess_data(datasets)
```

## Monitoring Performance

After training with multiple datasets, check:

```
Accuracy  : Should be > 95%
Precision : Should be > 95% (few false positives)
Recall    : Should be > 90% (catches most fake jobs)
F1 Score  : Should be > 95% (balanced performance)
```

If performance drops:
- Check data quality
- Verify label accuracy
- Ensure consistent formatting
- Try adjusting model parameters

## Example Complete Workflow

```bash
# 1. Download new dataset
# 2. Place in dataset/ folder
# 3. Verify format

# 4. Edit train_model.py
data = preprocess_data(use_all_datasets=True)

# 5. Train
python src\train_model.py

# 6. Test in Streamlit
streamlit run app/app.py

# 7. Evaluate performance
# Check metrics.json and test with real job postings
```

## Common Issues & Solutions

### Issue: Column Not Found Error
**Solution**: Rename columns or add missing columns with empty values

### Issue: Wrong Data Type for 'fraudulent'
**Solution**: Convert to 0/1 integers

### Issue: Performance Decreased
**Solution**: Check new data quality, may have incorrect labels

### Issue: Out of Memory
**Solution**: Reduce max_features in TF-IDF or sample larger datasets

## Best Practices

1. ✅ Always keep a backup of working model
2. ✅ Test new datasets on small sample first
3. ✅ Document data sources and licenses
4. ✅ Regularly update with fresh data
5. ✅ Validate model on held-out test set
6. ✅ Check for data leakage between train/test
7. ✅ Monitor real-world performance after deployment

## Need Help?

If you have questions about:
- Finding datasets
- Formatting data
- Merging datasets
- Improving performance

Let me know and I can help!
