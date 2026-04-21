# FraudShield Analytics Dashboard

This project is a complete Fraud Detection system containing a FastAPI backend and a Streamlit frontend built on top of a Scikit-Learn Decision Tree model.

## Features
- **FastAPI Backend**: Efficiently handles ML inference, mitigating known Scikit-Learn version mismatch issues.
- **Streamlit Frontend**: Features a beautiful dark-mode UI with macro analytics and real-time transaction forms.
- **Real-time Engine**: Input multiple categorical and continuous variables, then receive real-time fraud probability scores powered by neural trees.

## Video Demonstration
The following video demonstrates the application navigation and features:

![Dashboard Demo Video](assets/demo.webp)

![Dashboard Screenshot](assets/screenshot.png)

## Installation

We've provided a standard Python virtual environment setup for you.

1. Ensure you have Python installed.
2. The virtual environment (`venv`) is already created and dependencies are installed. If you need to recreate it:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Running the Application

To run both the backend (FastAPI) and the frontend (Streamlit) services simultaneously, simply execute the included launcher script:

```powershell
.\venv\Scripts\python run_app.py
```

- The API will start on `http://localhost:8000`
- The Streamlit Dashboard will automatically run in the background and become available at `http://localhost:8501`

**Note**: To terminate the applications, press `Ctrl+C` in your terminal.
