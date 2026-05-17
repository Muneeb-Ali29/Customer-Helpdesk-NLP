# Customer Help Desk Ticket Classifier (NLP)

This project is an advanced AI-powered helpdesk system that automatically classifies customer support tickets using Machine Learning and Natural Language Processing (NLP). It features a professional, interactive, multi-page web dashboard built with Streamlit.

## Features
- **Automated Ticket Classification**: Uses advanced ML/NLP models to categorize incoming customer support tickets.
- **NLP Analysis**: Incorporates natural language processing techniques for better accuracy and text understanding.
- **Interactive Dashboard**: A multi-page Streamlit application serving as the frontend for the helpdesk.
- **Data Analytics**: Provides insights into customer support operations.

## Project Structure
- `app.py`: Main Streamlit application and web dashboard.
- `train_model.py` / `train_model_advanced.py`: Scripts used to train the machine learning classification models.
- `customer_support_tickets.csv`: Dataset used for training and evaluating the models.
- `ticket_classifier.pkl`: The trained and serialized machine learning model.

## How to Run Locally
1. Ensure you have Python installed.
2. Install the necessary dependencies (e.g., Streamlit, Scikit-learn, Pandas, etc.):
   ```bash
   pip install streamlit scikit-learn pandas numpy
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
