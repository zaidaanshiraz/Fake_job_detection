@echo off
echo ========================================
echo   Retraining Intelligent Fraud Job Classification Model
echo ========================================
echo.
echo This will retrain your model with improved parameters
echo for better accuracy in detecting real vs fake jobs.
echo.
pause

cd /d "%~dp0"
python src\train_model.py

echo.
echo ========================================
echo   Training Complete!
echo ========================================
echo.
echo Your model has been retrained with:
echo - Better feature extraction (combined text fields)
echo - Optimized TF-IDF parameters
echo - Balanced class weights
echo - Higher confidence threshold (60%% instead of 40%%)
echo.
echo You can now run your Streamlit app to test it!
echo.
pause
