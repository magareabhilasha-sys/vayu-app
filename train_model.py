import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os
from datetime import datetime, timedelta

def generate_synthetic_data():
    print("Generating synthetic historical AQI data for Indian cities...")
    np.random.seed(42)
    
    cities = {
        'Delhi': {'base_aqi': 180, 'seasonal_amplitude': 120, 'temp_mean': 25, 'hum_mean': 55},
        'Mumbai': {'base_aqi': 80, 'seasonal_amplitude': 30, 'temp_mean': 27, 'hum_mean': 75},
        'Pune': {'base_aqi': 75, 'seasonal_amplitude': 25, 'temp_mean': 24, 'hum_mean': 60},
        'Bengaluru': {'base_aqi': 60, 'seasonal_amplitude': 20, 'temp_mean': 22, 'hum_mean': 65},
        'Chennai': {'base_aqi': 70, 'seasonal_amplitude': 25, 'temp_mean': 29, 'hum_mean': 70},
        'Kolkata': {'base_aqi': 110, 'seasonal_amplitude': 50, 'temp_mean': 26, 'hum_mean': 70}
    }
    
    start_date = datetime(2023, 1, 1)
    days = 1000
    
    data = []
    
    for city, params in cities.items():
        base = params['base_aqi']
        amp = params['seasonal_amplitude']
        t_mean = params['temp_mean']
        h_mean = params['hum_mean']
        
        for d in range(days):
            current_date = start_date + timedelta(days=d)
            # Day of year [0, 365]
            day_of_year = current_date.timetuple().tm_yday
            
            # Seasonal factor: high in winter (Nov, Dec, Jan -> day 300 to 30), low in monsoon (Jul, Aug -> day 180 to 240)
            # Cosine wave peak at mid-December (day 350)
            cos_factor = np.cos(2 * np.pi * (day_of_year - 350) / 365.25)
            
            # Temp: higher in May/June, lower in Jan
            temp = t_mean + 8 * np.sin(2 * np.pi * (day_of_year - 120) / 365.25) + np.random.normal(0, 1.5)
            # Humidity: highest in July/August
            humidity = h_mean + 15 * np.sin(2 * np.pi * (day_of_year - 200) / 365.25) + np.random.normal(0, 5)
            humidity = np.clip(humidity, 10, 100)
            
            # AQI: high in winter (positive cos_factor), lower with humidity (monsoon wash) and high temp (convection)
            aqi_noise = np.random.normal(0, 15)
            aqi = base + amp * cos_factor - 0.5 * (temp - t_mean) - 0.3 * (humidity - h_mean) + aqi_noise
            aqi = max(5, int(aqi))
            
            data.append({
                'date': current_date,
                'city': city,
                'aqi': aqi,
                'temp': temp,
                'humidity': humidity
            })
            
    df = pd.DataFrame(data)
    return df

def train_predictor():
    df = generate_synthetic_data()
    
    # Feature engineering: create lags for AQI (t-1, t-2, t-3)
    df_list = []
    for city in df['city'].unique():
        city_df = df[df['city'] == city].copy().sort_values('date')
        city_df['aqi_lag1'] = city_df['aqi'].shift(1)
        city_df['aqi_lag2'] = city_df['aqi'].shift(2)
        city_df['aqi_lag3'] = city_df['aqi'].shift(3)
        df_list.append(city_df)
        
    df_features = pd.concat(df_list).dropna()
    
    # Prepare X and y
    features = ['aqi_lag1', 'aqi_lag2', 'aqi_lag3', 'temp', 'humidity']
    X = df_features[features]
    y = df_features['aqi']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training ML Model with {len(X_train)} samples...")
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"Model trained. Train R^2: {train_score:.4f}, Test R^2: {test_score:.4f}")
    
    # Save the model
    os.makedirs('backend', exist_ok=True)
    model_path = os.path.join('backend', 'aqi_model.joblib')
    joblib.dump(model, model_path)
    print(f"Saved model successfully to: {model_path}")
    
if __name__ == '__main__':
    train_predictor()
