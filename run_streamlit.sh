#!/bin/bash
echo "Starting AI-Powered Task Management System on Streamlit"
echo "================================="
echo ""

echo "Installing required packages..."
pip install -r requirements.txt

echo ""
echo "Installing optional packages - these might fail but that's okay..."
pip install streamlit-lottie streamlit-option-menu streamlit-elements

echo ""
echo "Downloading NLTK data..."
python -c "import nltk; try: nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); except Exception as e: print(f'NLTK warning: {e}. Will use fallback methods.')"

echo ""
echo "Launching Streamlit application..."
streamlit run src/streamlit_app.py

echo ""
echo "If the application doesn't open automatically, visit http://localhost:8501 in your browser."
