# Quick Start: Training with Multiple Datasets

## ✅ YES - You can train on multiple datasets!

Your code now supports:
- ✅ Single dataset (current default)
- ✅ Multiple specific datasets
- ✅ All datasets in a folder automatically
- ✅ Dataset validation and conversion tools

## 🚀 Quick Setup (3 Steps)

### Step 1: Add Your New Dataset

Place any new CSV file in the `dataset/` folder:
```
dataset/
├── fake_job_postings.csv        # Original
└── your_new_dataset.csv         # Your new data
```

### Step 2: Validate Your Dataset

```bash
python src\dataset_tools.py validate dataset\your_new_dataset.csv
```

### Step 3: Train with All Datasets

Edit `src\train_model.py` line 24:
```python
# Change this:
data = preprocess_data(use_all_datasets=False)

# To this:
data = preprocess_data(use_all_datasets=True)
```

Then run:
```bash
python src\train_model.py
```

Done! 🎉

## 📊 Dataset Requirements

Your CSV must have these columns:
- `title` (job title)
- `description` (job description)  
- `fraudulent` (0 = real, 1 = fake)

Optional but helpful:
- `requirements`
- `benefits`
- `company_profile`
- `employment_type`

## 🔧 Useful Commands

**View dataset info:**
```bash
python src\dataset_tools.py info dataset\your_file.csv
```

**Validate dataset:**
```bash
python src\dataset_tools.py validate dataset\your_file.csv
```

**Train with specific datasets:**
```python
# In train_model.py:
data = preprocess_data([
    'dataset/fake_job_postings.csv',
    'dataset/my_other_data.csv'
])
```

**Merge datasets:**
```bash
python src\dataset_tools.py merge dataset\file1.csv dataset\file2.csv dataset\merged.csv
```

## 📚 Where to Find Datasets

1. **Kaggle** - Search "fake job detection"
2. **GitHub** - Search "job scam dataset"
3. **University Research** - Look for EMSCAD dataset
4. **Create Your Own** - Scrape and label (respect ToS)

## 🎯 Benefits of Multiple Datasets

- Better generalization to different job posting styles
- More training data = better accuracy
- Reduced overfitting to single data source
- Handles real-world variety better

## 📖 Full Documentation

See `MULTI_DATASET_GUIDE.md` for complete details on:
- Finding datasets
- Converting formats
- Data augmentation
- Troubleshooting
- Best practices

## 💡 Pro Tips

1. Always validate new datasets first
2. Check label distribution (real vs fake ratio)
3. Keep a backup of your working model
4. Test performance after retraining
5. Start with use_all_datasets=True for simplicity

## ⚠️ Common Issues

**"Column not found"** → Use dataset_tools.py to convert column names

**Performance decreased** → Check data quality and labels

**Out of memory** → Reduce max_features in train_model.py

**Wrong format** → Ensure fraudulent column is 0/1, not text

## 🤝 Need Help?

Your current setup:
- ✅ Multi-dataset support enabled
- ✅ Validation tools created
- ✅ Auto-merging capability ready
- ✅ Duplicate removal automatic

Just add your datasets to the `dataset/` folder and train!
