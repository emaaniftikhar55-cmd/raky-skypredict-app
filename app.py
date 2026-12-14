import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Flight Prediction", page_icon="✈️")
st.title("✈️ Flight Price Prediction App")
st.write("Apni flight details dalo, price pata karo!")

# --- Fake Data for Training (taake pkl ki zaroorat na ho) ---
@st.cache_resource
def train_model():
    np.random.seed(42)
    airlines = ['PIA', 'AirBlue', 'SereneAir', 'Emirates', 'Qatar Airways']
    sources = ['Islamabad', 'Lahore', 'Karachi']
    dests = ['Dubai', 'London', 'New York', 'Jeddah', 'Toronto']
    data = []
    for _ in range(500):
        airline = np.random.choice(airlines)
        src = np.random.choice(sources)
        dst = np.random.choice(dests)
        days_left = np.random.randint(1, 60)
        stops = np.random.randint(0, 2)
        duration = np.random.randint(2, 16)
        # Simple Price Logic
        base = 40000
        if dst in ['London', 'New York', 'Toronto']:
            base = 150000
        if dst == 'Dubai':
            base = 70000
        price = base + (60 - days_left) * 800 + stops * 15000 + duration * 2000 + np.random.randint(-5000, 5000)
        data.append([airline, src, dst, days_left, stops, duration, price])
    
    df = pd.DataFrame(data, columns=['Airline','Source','Destination','Days_Left','Stops','Duration','Price'])
    # Convert text to numbers
    df_encoded = pd.get_dummies(df, columns=['Airline','Source','Destination'])
    X = df_encoded.drop('Price', axis=1)
    y = df_encoded['Price']
    model = RandomForestRegressor(n_estimators=100)
    model.fit(X, y)
    return model, X.columns

model, columns = train_model()

# --- User Input ---
col1, col2 = st.columns(2)
with col1:
    airline = st.selectbox("Airline", ['PIA', 'AirBlue', 'SereneAir', 'Emirates', 'Qatar Airways'])
    source = st.selectbox("From", ['Islamabad', 'Lahore', 'Karachi'])
with col2:
    destination = st.selectbox("To", ['Dubai', 'London', 'New York', 'Jeddah', 'Toronto'])
    travel_class = st.selectbox("Class", ['Economy', 'Business'])

days_left = st.slider("Kitne din baad flight hai?", 1, 60, 15)
stops = st.selectbox("Stops", [0, 1])
duration = st.slider("Duration (hours)", 2, 16, 5)

if st.button("Predict Price 🔍"):
    # Make input same as training
    input_data = pd.DataFrame([[airline, source, destination, days_left, stops, duration]], 
                              columns=['Airline','Source','Destination','Days_Left','Stops','Duration'])
    input_encoded = pd.get_dummies(input_data)
    # Missing columns ko 0 kar do
    for col in columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0
    input_encoded = input_encoded[columns]

    price = model.predict(input_encoded)[0]
    if travel_class == 'Business':
        price = price * 2.5
    
    st.success(f"### Estimated Ticket Price: Rs. {int(price):,}")
    st.info(f"Tip: Agar {days_left} din pehle book karo to sasta mile ga!")

    if price > 150000:
        st.warning("⚠️ Ye flight mehengi hai, thora wait kar lo!")
    else:
        st.balloons()
        st.write("✅ Good Deal hai! Book kar lo.")
