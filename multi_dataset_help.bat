@echo off
echo ========================================
echo   Multiple Dataset Training Guide
echo ========================================
echo.
echo QUICK START:
echo.
echo 1. Validate your new dataset:
echo    python src\dataset_tools.py validate dataset\your_new_data.csv
echo.
echo 2. View dataset info:
echo    python src\dataset_tools.py info dataset\your_new_data.csv
echo.
echo 3. Train with all datasets in folder:
echo    Edit src\train_model.py line 24 to:
echo    data = preprocess_data(use_all_datasets=True)
echo.
echo 4. Run training:
echo    python src\train_model.py
echo.
echo ========================================
echo.
echo DATASET REQUIREMENTS:
echo   - Must have columns: title, description, fraudulent
echo   - fraudulent should be 0 (real) or 1 (fake)
echo   - CSV format
echo.
echo DATASET SOURCES:
echo   - Kaggle: kaggle.com/datasets
echo   - GitHub: github.com search "fake job dataset"
echo   - Your own data (with proper labeling)
echo.
echo See MULTI_DATASET_GUIDE.md for full documentation
echo.
pause
