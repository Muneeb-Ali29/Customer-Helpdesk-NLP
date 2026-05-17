import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from train_model import preprocess_text
import time
import re
import datetime

# Download Vader lexicon if not present
nltk.download('vader_lexicon', quiet=True)

# Set page configuration for a professional feel
st.set_page_config(
    page_title="Neural Desk",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Corporate Aesthetics
st.markdown("""
    <style>
    .stApp {
        background-color: #f4f6f9;
        color: #333333;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    .main-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1a365d;
        margin-bottom: 0px;
        padding-bottom: 10px;
    }
    .sub-text {
        color: #718096;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }
    .result-card {
        background: #ffffff;
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
        margin-top: 15px;
        color: #2d3748;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.05);
    }
    .urgent-card {
        border-left: 6px solid #e53e3e;
    }
    .normal-card {
        border-left: 6px solid #38a169;
    }
    .info-card {
        border-left: 6px solid #3182ce;
    }
    
    /* Style for metrics */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 15px 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    </style>
""", unsafe_allow_html=True)

# Cache heavy models to avoid reloading on every interaction
@st.cache_resource
def load_models():
    try:
        clf = joblib.load('ticket_classifier.pkl')
        sia = SentimentIntensityAnalyzer()
        return clf, sia
    except Exception as e:
        return None, None

clf, sia = load_models()

def extract_entities(text):
    entities = []
    emails = re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    for e in emails: entities.append((e, "EMAIL"))
    dates = re.findall(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2}(?:st|nd|rd|th)?,? \d{4}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b(?:today|yesterday|tomorrow)\b', text, re.IGNORECASE)
    for d in dates: entities.append((d, "DATE"))
    money = re.findall(r'\$\d+(?:\.\d{2})?', text)
    for m in money: entities.append((m, "MONEY"))
    orders = re.findall(r'(?:Order|#)\s*(\d{4,})', text, re.IGNORECASE)
    for o in orders: entities.append((o, "ORDER_ID"))
    return entities

# Sidebar Navigation
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2040/2040946.png", width=60)
st.sidebar.title("Neural Desk")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["Ticket Assistant", "Analytics Dashboard", "System Settings"])
st.sidebar.markdown("---")
st.sidebar.info("Logged in as: **Muneeb Ali**\n\nVersion: **1.0.0**")

if page == "Ticket Assistant":
    st.markdown("<h1 class='main-title'>Sort Bot Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-text'>Real-time routing, sentiment scoring, and entity extraction.</p>", unsafe_allow_html=True)
    
    if not clf:
        st.error("Model not found! Please run the training script (`python train_model.py`) first.")
        st.stop()
        
    if 'processed_count' not in st.session_state:
        st.session_state.processed_count = 0

    # Create a placeholder so we can render the card after checking for new inputs
    metric_placeholder = st.empty()
    
    st.write("---")
    
    # We use chat_input so pressing 'Enter' submits the text automatically
    user_input = st.chat_input("Paste customer message here and press Enter to analyze...")
    
    if user_input:
        st.session_state.processed_count += 1

    # Render the dynamic metric card
    metric_placeholder.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #00c6ff 0%, #0072ff 100%);
            padding: 20px 30px;
            border-radius: 12px;
            box-shadow: 0 10px 20px rgba(0, 114, 255, 0.2);
            color: white;
            display: inline-block;
            margin-bottom: 20px;
            min-width: 250px;
        ">
            <p style="margin: 0; font-size: 1.1rem; opacity: 0.9; font-weight: 500;">Tickets Processed (Session)</p>
            <h2 style="margin: 5px 0 0 0; font-size: 2.8rem; font-weight: 800; color: white;">{st.session_state.processed_count}</h2>
            <p style="margin: 5px 0 0 0; font-size: 1rem; color: #a8ff78; font-weight: 600;">Live Counter Tracker</p>
        </div>
    """, unsafe_allow_html=True)
    
    if user_input:
        st.write(f"**Analyzing Message:** *\"{user_input}\"*")
        with st.spinner("Processing..."):
            time.sleep(0.5) # UX Simulation
            
            # Classification
            clean_text = preprocess_text(user_input)
            prediction = clf.predict([clean_text])[0]
            probabilities = clf.predict_proba([clean_text])[0]
            conf = max(probabilities) * 100
            
            # Sentiment
            sentiment_scores = sia.polarity_scores(user_input)
            compound_score = sentiment_scores['compound']
            
            if compound_score <= -0.05:
                sentiment = "Negative / Angry"
                is_urgent = True
            elif compound_score >= 0.05:
                sentiment = "Positive"
                is_urgent = False
            else:
                sentiment = "Neutral"
                is_urgent = False
            
            # NER
            entities = extract_entities(user_input)
            
            # UI
            col1, col2 = st.columns(2)
            
            with col1:
                card_class = "result-card urgent-card" if is_urgent else "result-card normal-card"
                urgent_badge = "🚨 **URGENT**" if is_urgent else "✅ Normal Priority"
                st.markdown(f"""
                    <div class="{card_class}">
                        <h3 style="color:#1a365d; margin-top:0; font-size:1.3rem;">Routing Designation</h3>
                        <div style="font-size:2rem; font-weight:bold; color:#2b6cb0; margin-bottom:10px;">{prediction}</div>
                        <p style="margin:5px 0;"><b>Confidence Score:</b> {conf:.1f}%</p>
                        <p style="margin:5px 0;"><b>Customer Sentiment:</b> {sentiment}</p>
                        <p style="margin:5px 0;"><b>Action Required:</b> {urgent_badge}</p>
                    </div>
                """, unsafe_allow_html=True)
                
            with col2:
                st.markdown("""
                    <div class="result-card info-card" style="height: 100%;">
                        <h3 style="color:#1a365d; margin-top:0; font-size:1.3rem;">Extracted Entities (NER)</h3>
                """, unsafe_allow_html=True)
                if entities:
                    st.markdown("<ul style='padding-left: 20px;'>", unsafe_allow_html=True)
                    for text, label in set(entities):
                        st.markdown(f"<li style='margin-bottom: 8px;'><span style='background:#e2e8f0; padding:2px 8px; border-radius:12px; font-size:0.8rem; font-weight:bold; color:#4a5568;'>{label}</span> {text}</li>", unsafe_allow_html=True)
                    st.markdown("</ul></div>", unsafe_allow_html=True)
                else:
                    st.markdown("<p style='color:#718096;'>No specific entities detected in this message.</p></div>", unsafe_allow_html=True)
                    
            # Auto-Reply
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("📝 Smart Draft Response")
            
            greeting = "Hello,"
            emails = [e[0] for e in entities if e[1] == 'EMAIL']
            if emails:
                greeting = f"Hello {emails[0]},"
                    
            apology = ""
            if is_urgent:
                apology = " We sincerely apologize for the frustration this has caused you."
                
            draft = f"{greeting}\n\nThank you for reaching out to us.{apology} We have routed your ticket to our {prediction} team for immediate assistance. They will be in touch with you shortly to resolve your issue.\n\nBest regards,\nNeural Desk Support Team"
            
            st.text_area("Edit Draft Before Sending:", value=draft, height=180)
            
            col_b1, col_b2, col_b3 = st.columns([1,1,4])
            col_b1.button("Send Email 📤", type="primary")
            col_b2.button("Discard 🗑️")
            
    else:
        # Empty State Placeholder when no text is entered
        st.markdown("""
            <div class="result-card info-card" style="text-align:center; padding: 40px; margin-top: 40px;">
                <h2 style="color:#a0aec0;">Waiting for input...</h2>
                <p style="color:#718096; font-size: 1.1rem;">Paste a customer message in the chat box below and press <b>Enter</b> to instantly route it.</p>
            </div>
        """, unsafe_allow_html=True)

elif page == "Analytics Dashboard":
    st.markdown("<h1 class='main-title'>Analytics Hub</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-text'>Macro-level overview of historical tickets.</p>", unsafe_allow_html=True)
    
    try:
        df = pd.read_csv('customer_support_tickets.csv')
        df = df.dropna(subset=['Ticket Type'])
        
        # Dashboard metrics
        st.write("### Executive Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Historical Tickets", f"{len(df):,}")
        m2.metric("Most Active Dept", str(df['Ticket Type'].mode()[0]))
        if 'Ticket Priority' in df.columns:
            m3.metric("High Priority Ratio", f"{(len(df[df['Ticket Priority'] == 'High']) / len(df) * 100):.1f}%")
        st.write("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            dept_counts = df['Ticket Type'].value_counts().reset_index()
            dept_counts.columns = ['Department', 'Count']
            fig_dept = px.bar(dept_counts, x='Department', y='Count', title="Ticket Volume by Department", color='Department', template='plotly_white')
            st.plotly_chart(fig_dept, use_container_width=True)
            
        with col2:
            if 'Ticket Channel' in df.columns:
                channel_counts = df['Ticket Channel'].value_counts().reset_index()
                channel_counts.columns = ['Channel', 'Count']
                fig_chan = px.pie(channel_counts, names='Channel', values='Count', title="Tickets by Channel", template='plotly_white')
                st.plotly_chart(fig_chan, use_container_width=True)
                
        if 'Ticket Priority' in df.columns:
            priority_counts = df['Ticket Priority'].value_counts().reset_index()
            priority_counts.columns = ['Priority', 'Count']
            fig_prio = px.bar(priority_counts, x='Priority', y='Count', title="Ticket Priority Distribution", color='Priority', template='plotly_white')
            st.plotly_chart(fig_prio, use_container_width=True)
            
    except Exception as e:
        st.error("Could not load analytics data.")
        st.write(e)
        
elif page == "System Settings":
    st.markdown("<h1 class='main-title'>System Settings</h1>", unsafe_allow_html=True)
    st.write("Configure Neural Desk routing rules and model parameters.")
    st.info("Settings are locked by administrator.")
    st.toggle("Enable Auto-Replies", value=True, disabled=True)
    st.toggle("Strict Urgency Threshold", value=False, disabled=True)
    st.slider("Minimum Confidence Threshold (%)", min_value=0, max_value=100, value=65, disabled=True)
