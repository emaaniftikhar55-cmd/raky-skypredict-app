
   import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="SkyPredict - Flight Price Prediction", page_icon="✈️")

# Generate sample flight data
np.random.seed(42)
n = 500

airlines = ["PIA", "AirBlue", "SereneAir", "Emirates", "Qatar Airways"]
sources = ["Islamabad", "Lahore", "Karachi"]
destinations = ["Dubai", "London", "New York", "Jeddah", "Toronto"]
classes = ["Economy", "Business"]

airline_map = {name: i for i, name in enumerate(airlines)}
source_map = {name: i for i, name in enumerate(sources)}
destination_map = {name: i for i, name in enumerate(destinations)}
class_map = {name: i for i, name in enumerate(classes)}

data = pd.DataFrame({
    "airline": np.random.choice(airlines, n),
    "source": np.random.choice(sources, n),
    "destination": np.random.choice(destinations, n),
    "travel_class": np.random.choice(classes, n),
    "days_left": np.random.randint(1, 61, n),
    "stops": np.random.randint(0, 3, n),
    "duration": np.random.randint(2, 21, n),
})

# Create ticket prices based on flight features
data["price"] = (
    30000
    + data["destination"].map(destination_map) * 25000
    + data["travel_class"].map(class_map) * 60000
    + data["duration"] * 3000
    + data["stops"] * 8000
    - data["days_left"] * 400
    + np.random.randint(-5000, 5000, n)
)
data["price"] = data["price"].clip(lower=20000)

# Convert text columns to numbers
X = pd.DataFrame({
    "airline": data["airline"].map(airline_map),
    "source": data["source"].map(source_map),
    "destination": data["destination"].map(destination_map),
    "travel_class": data["travel_class"].map(class_map),
    "days_left": data["days_left"],
    "stops": data["stops"],
    "duration": data["duration"],
})
y = data["price"]

# Train KNN model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(n_neighbors=5))
])
model.fit(X, y)

# App interface
st.title("✈️ SkyPredict")
st.subheader("Flight Price Prediction App")
st.write("Select your flight details and predict the estimated ticket price.")

airline = st.selectbox("Select Airline", airlines)
source = st.selectbox("From", sources)
destination = st.selectbox("To", destinations)
travel_class = st.selectbox("Select Class", classes)
days_left = st.slider("Days Left Before Flight", 1, 60, 15)
stops = st.slider("Number of Stops", 0, 2, 0)
duration = st.slider("Flight Duration (Hours)", 2, 20, 5)

if st.button("Predict Price"):
    input_data = pd.DataFrame([{
        "airline": airline_map[airline],
        "source": source_map[source],
        "destination": destination_map[destination],
        "travel_class": class_map[travel_class],
        "days_left": days_left,
        "stops": stops,
        "duration": duration,
    }])

    predicted_price = model.predict(input_data)[0]

    st.success(f"Estimated Ticket Price: Rs. {predicted_price:,.0f}")

    if predicted_price < 80000:
        st.info("Good Deal! This ticket price is reasonable.")
    else:
        st.warning("This ticket is expensive. Try booking earlier or choose Economy class.")

    st.write("Tip: Booking your ticket early can help you get a lower price.")
