import os
import uvicorn
import random
import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
try:
    import joblib
    import pandas as pd
    import numpy as np
    HAS_ML = True
except ImportError:
    HAS_ML = False
    print("Warning: ML dependencies (scikit-learn, pandas, numpy, joblib) are not installed. Predictions will use heuristic fallback.")
from database import (
    create_user,
    verify_user,
    get_user_settings,
    update_user_settings,
    save_search_history,
    get_search_history,
    clear_search_history
)
try:
    import google.generativeai as genai  # type: ignore
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    print("Warning: google-generativeai package not installed. AI chatbot will use the local rule-based fallback system.")


# Load environment variables
load_dotenv()

# Get WAQI Token (backend fallback to 'demo' if not specified)
TOKEN = os.getenv("VITE_WAQI_TOKEN", "demo")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = FastAPI(title="Vayu API — AI Air Pollution & Health Assistant")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development, allow all. In production, restrict to app origin.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Validation Models for MongoDB Integration ---

class RegisterRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class SettingsRequest(BaseModel):
    email: str
    presetId: str
    background: str

class HistorySaveRequest(BaseModel):
    email: str
    city: str
    aqi: int


# --- User Authentication & Customization Endpoints ---

@app.post("/api/auth/register")
async def register(req: RegisterRequest):
    if not req.email.strip() or not req.password.strip():
        raise HTTPException(status_code=400, detail="Email and password cannot be empty")
    user = create_user(req.email, req.password)
    if not user:
        raise HTTPException(status_code=400, detail="An account with this email already exists")
    return user

@app.post("/api/auth/login")
async def login(req: LoginRequest):
    if not req.email.strip() or not req.password.strip():
        raise HTTPException(status_code=400, detail="Email and password cannot be empty")
    user = verify_user(req.email, req.password)
    if not user:
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    return user

@app.get("/api/user/settings")
async def get_settings(email: str = Query(..., description="User email")):
    return get_user_settings(email)

@app.post("/api/user/settings")
async def save_settings(req: SettingsRequest):
    if not req.email.strip():
        raise HTTPException(status_code=400, detail="Email is required")
    return update_user_settings(req.email, req.presetId, req.background)

@app.get("/api/user/history")
async def get_history(email: str = Query(..., description="User email")):
    return get_search_history(email)

@app.post("/api/user/history")
async def save_history(req: HistorySaveRequest):
    if not req.email.strip() or not req.city.strip():
        raise HTTPException(status_code=400, detail="Email and city name are required")
    success = save_search_history(req.email, req.city, req.aqi)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to record search log")
    return {"status": "success"}

@app.delete("/api/user/history")
async def clear_history(email: str = Query(..., description="User email")):
    clear_search_history(email)
    return {"status": "success"}


# Load the trained machine learning model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "aqi_model.joblib")
model = None
if HAS_ML and os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("Successfully loaded AQI Prediction ML model.")
    except Exception as e:
        print(f"Error loading ML model: {e}")
else:
    print("Warning: ML model not loaded (missing dependencies or file). Predictions will use a smart heuristic.")


class ChatRequest(BaseModel):
    message: str
    city: str = None
    aqi: int = None


# Helper to get AQI category and details
def get_aqi_details(aqi: int):
    if aqi <= 50:
        return {"label": "Good", "color": "#3FA34D", "level": "good"}
    elif aqi <= 100:
        return {"label": "Satisfactory", "color": "#8FBF3F", "level": "satisfactory"}
    elif aqi <= 200:
        return {"label": "Moderate", "color": "#F2B705", "level": "moderate"}
    elif aqi <= 300:
        return {"label": "Poor", "color": "#F2710C", "level": "poor"}
    elif aqi <= 400:
        return {"label": "Very Poor", "color": "#D9302A", "level": "verypoor"}
    else:
        return {"label": "Severe", "color": "#7A1E2B", "level": "severe"}


@app.get("/api/aqi")
async def get_aqi(city: str = Query(..., description="The name of the Indian city")):
    if not city.strip():
        raise HTTPException(status_code=400, detail="City name cannot be empty")
    
    url = f"https://api.waqi.info/feed/{requests.utils.quote(city.strip())}/?token={TOKEN}"
    try:
        res = requests.get(url, timeout=10)
        data = res.json()
        if data.get("status") != "ok":
            raise HTTPException(status_code=404, detail="City not found or data unavailable")
        return data["data"]
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Failed to query WAQI API: {e}")


@app.get("/api/predict")
async def get_prediction(city: str = Query(..., description="City name")):
    if not city.strip():
        raise HTTPException(status_code=400, detail="City name cannot be empty")
    
    # 1. Fetch current live AQI details from WAQI
    url = f"https://api.waqi.info/feed/{requests.utils.quote(city.strip())}/?token={TOKEN}"
    try:
        res = requests.get(url, timeout=10)
        waqi_data = res.json()
        if waqi_data.get("status") != "ok":
            raise HTTPException(status_code=404, detail="City not found or data unavailable")
        
        feed_data = waqi_data["data"]
        current_aqi = feed_data.get("aqi", 100)
        
        # Grab temp and humidity from WAQI if present, else fallback to average
        iaqi = feed_data.get("iaqi", {})
        temp = iaqi.get("t", {}).get("v", 25.0)
        humidity = iaqi.get("h", {}).get("v", 60.0)
        
    except Exception:
        # fallback if API fails
        current_aqi = 100
        temp = 25.0
        humidity = 60.0

    forecast = []
    
    # 2. Predict next 3 days using the ML model if loaded
    if HAS_ML and model:
        # Autoregressive inputs: we simulate next 3 days
        # We start with lags: aqi(t-1) = current_aqi, aqi(t-2) = current_aqi * 0.96, aqi(t-3) = current_aqi * 0.93
        lag1 = current_aqi
        lag2 = current_aqi * 0.96
        lag3 = current_aqi * 0.93
        
        sim_temp = temp
        sim_humidity = humidity
        
        for i in range(1, 4):
            # simulate weather drift
            sim_temp += random.uniform(-1.0, 1.0)
            sim_humidity = np.clip(sim_humidity + random.uniform(-3.0, 3.0), 10, 100)
            
            # Predict
            features_df = pd.DataFrame([{
                'aqi_lag1': lag1,
                'aqi_lag2': lag2,
                'aqi_lag3': lag3,
                'temp': sim_temp,
                'humidity': sim_humidity
            }])
            
            predicted_aqi = model.predict(features_df)[0]
            predicted_aqi = max(5, int(round(predicted_aqi)))
            
            # Slide lags
            lag3 = lag2
            lag2 = lag1
            lag1 = predicted_aqi
            
            # Add to forecast list
            details = get_aqi_details(predicted_aqi)
            forecast.append({
                "day": f"Day {i}",
                "aqi": predicted_aqi,
                "label": details["label"],
                "color": details["color"]
            })
    else:
        # Smart Heuristic Predictor (Fallback)
        # Combines random drift, temperature impact, and humidity wash
        prev_aqi = current_aqi
        for i in range(1, 4):
            drift = random.randint(-15, 15)
            # simulate humidity impact: rain reduces AQI
            rain_factor = -5 if humidity > 75 else 0
            predicted_aqi = max(5, prev_aqi + drift + rain_factor)
            prev_aqi = predicted_aqi
            
            details = get_aqi_details(predicted_aqi)
            forecast.append({
                "day": f"Day {i}",
                "aqi": predicted_aqi,
                "label": details["label"],
                "color": details["color"]
            })
            
    # Calculate a simple trend text
    first_day_aqi = forecast[0]["aqi"]
    last_day_aqi = forecast[-1]["aqi"]
    diff = last_day_aqi - current_aqi
    
    if diff > 15:
        summary_en = "Air quality is expected to decline over the next few days. Consider planning outdoor activities accordingly."
        summary_hi = "अगले कुछ दिनों में हवा की गुणवत्ता खराब होने की आशंका है। उसके अनुसार बाहरी गतिविधियों की योजना बनाएं।"
        summary_mr = "पुढील काही दिवसांत हवेची गुणवत्ता खालावण्याची शक्यता आहे. त्यानुसार बाहेरील कामांचे नियोजन करा."
    elif diff < -15:
        summary_en = "Expect air quality to improve gradually over the next few days due to shifting wind patterns."
        summary_hi = "हवा के बदलते रुख के कारण अगले कुछ दिनों में हवा की गुणवत्ता में धीरे-धीरे सुधार होने की उम्मीद है।"
        summary_mr = "पुढील काही दिवसांत हवेच्या बदलत्या प्रवाहामुळे हवेची गुणवत्ता हळूहळू सुधारण्याची अपेक्षा आहे."
    else:
        summary_en = "Air quality is projected to remain stable within the current range for the short-term forecast."
        summary_hi = "लघु अवधि के पूर्वानुमान में हवा की गुणवत्ता वर्तमान सीमा के भीतर स्थिर रहने की उम्मीद है।"
        summary_mr = "पुढील काही दिवसांत हवेची गुणवत्ता सध्याच्या पातळीवर स्थिर राहण्याचा अंदाज आहे."

    return {
        "current_aqi": current_aqi,
        "forecast": forecast,
        "summaries": {
            "en": summary_en,
            "hi": summary_hi,
            "mr": summary_mr
        }
    }


@app.get("/api/alerts")
async def get_health_alerts(aqi: int = Query(..., description="AQI value")):
    details = get_aqi_details(aqi)
    category = details["label"]
    
    # Comprehensive health advice dictionary for all groups
    alerts = {
        "Good": {
            "general": "Air quality is satisfactory. Safe for normal outdoor activities.",
            "children": "Completely safe to play outdoors. No restrictions.",
            "elderly": "Enjoy fresh air. Safe to go out for morning/evening walks.",
            "asthma": "Safe for physical activities. No additional precautions required."
        },
        "Satisfactory": {
            "general": "Air quality is acceptable. Only minor concern for extremely sensitive people.",
            "children": "Safe for outdoor activities, but watch if they show unusual coughing.",
            "elderly": "Generally safe. If you have chronic heart/lung issues, monitor symptoms.",
            "asthma": "Watch for minor discomfort. Keep quick-relief inhalers nearby just in case."
        },
        "Moderate": {
            "general": "AQI is Moderate. Sensitive individuals should reduce prolonged outdoor exertion.",
            "children": "Limit very intense outdoor play. Take frequent breaks during games.",
            "elderly": "Reduce strenuous outdoor walks. Shift activities indoors if breathing becomes heavy.",
            "asthma": "Avoid intense outdoor workouts. Keep inhalers handy as coughing or wheezing may start."
        },
        "Poor": {
            "general": "Air quality is Poor. Most people will experience breathing discomfort on prolonged exposure.",
            "children": "Avoid running outdoors. Keep play activities light or move them indoors.",
            "elderly": "Avoid morning walks. Stay in well-ventilated indoor spaces.",
            "asthma": "Avoid outdoor activities. Keep inhalers ready. Consult your doctor if symptoms worsen."
        },
        "Very Poor": {
            "general": "Air quality is Very Poor. Respiratory illness risk increases on prolonged exposure.",
            "children": "Do not allow outdoor games. Keep children indoors with doors/windows closed.",
            "elderly": "Stay strictly indoors. Avoid any outdoor physical exertion.",
            "asthma": "Health risk alert. Do not step out. Run air purifiers indoors if possible. Keep inhalers close."
        },
        "Severe": {
            "general": "Air Quality is Severe. Healthy people will experience respiratory issues. Stay indoors.",
            "children": "Do not step outside. Health emergency risk.",
            "elderly": "Severe health risk. Stay indoors and avoid physical activities entirely.",
            "asthma": "Health emergency. High threat of severe attack. Remain inside, close all windows, use air purifiers, and keep emergency contacts ready."
        }
    }
    
    selected_alerts = alerts.get(category, alerts["Moderate"])
    
    return {
        "aqi": aqi,
        "category": category,
        "color": details["color"],
        "alerts": selected_alerts
    }


@app.post("/api/chat")
async def chat_assistant(req: ChatRequest):
    message_lower = req.message.lower()
    city_str = req.city or "your city"
    aqi_str = str(req.aqi) if req.aqi is not None else "unknown"
    
    # Format details of current city
    city_context = ""
    aqi_details = None
    if req.aqi is not None:
        aqi_details = get_aqi_details(req.aqi)
        city_context = f"The user is in {city_str} where the current AQI is {req.aqi} ({aqi_details['label']})."
    
    # 1. Use Google Gemini API if configured
    if GEMINI_API_KEY and HAS_GEMINI:
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            # Create the model configuration
            model_instance = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                system_instruction=(
                    "You are Vayu, a friendly, concise, and helpful AI Health Assistant specializing in air quality and health tips for Indian cities. "
                    "Use simple, non-technical language (no medical jargon). "
                    "Keep answers brief (around 2-3 sentences or bullet points) and practical. "
                    "Always prioritize user safety and warn them when AQI levels are high."
                )
            )
            
            prompt = f"{city_context}\nUser's question: {req.message}"
            response = model_instance.generate_content(prompt)
            return {"reply": response.text.strip()}
        except Exception as e:
            print(f"Gemini API Error: {e}. Falling back to rule-based system.")

    # 2. Rule-Based Fallback System (Engaging, specific responses)
    reply = ""
    
    # Get AQI status
    status = "moderate"
    if aqi_details:
        status = aqi_details["level"]
        
    # Analyze query keywords
    if "asthma" in message_lower or "breathing" in message_lower:
        if status in ["poor", "verypoor", "severe"]:
            reply = f"Since the AQI in {city_str} is {aqi_str} ({aqi_details['label']}), anyone with asthma should stay strictly indoors, run an air purifier, and keep quick-relief inhalers close at hand. Avoid all outdoor exertion."
        else:
            reply = f"With a {aqi_details['label'] if aqi_details else ''} AQI of {aqi_str} in {city_str}, conditions are relatively safe. However, keep your inhaler nearby during activities and monitor for any coughing or wheezing."
            
    elif "child" in message_lower or "baby" in message_lower or "kid" in message_lower:
        if status in ["poor", "verypoor", "severe"]:
            reply = f"Air pollution levels in {city_str} are currently unhealthy for children (AQI {aqi_str}). Please keep kids indoors, skip outdoor play sessions, and make sure windows are closed to avoid dust particles."
        else:
            reply = f"The air in {city_str} is currently {aqi_details['label'] if aqi_details else ''} (AQI {aqi_str}). It is safe for children to play outside, but watch out for sensitive kids if the AQI rises above 100."
            
    elif "mask" in message_lower or "protection" in message_lower:
        if status in ["poor", "verypoor", "severe"]:
            reply = f"Yes, wearing a mask is highly recommended in {city_str} right now (AQI {aqi_str}). Use an N95 or N99 respirator, as standard cloth or surgical masks do not filter out fine PM2.5 dust particles."
        else:
            reply = f"The AQI is currently {aqi_str} in {city_str}, which is quite clean. Masks aren't necessary for the general public, but sensitive individuals or those in heavy traffic areas may still use them."
            
    elif "exercise" in message_lower or "jog" in message_lower or "run" in message_lower or "walk" in message_lower:
        if status in ["poor", "verypoor", "severe"]:
            reply = f"It is not safe to exercise outdoors in {city_str} today. With an AQI of {aqi_str}, high breathing rates during workouts will pull deep pollutants into your lungs. Shift your workout indoors."
        else:
            reply = f"The current AQI is {aqi_str} in {city_str}, which is fine for outdoor exercise. Enjoy your walk or run, but try to avoid high-traffic roads where local exhausts might be dense."
            
    elif "elderly" in message_lower or "parent" in message_lower or "old" in message_lower:
        if status in ["poor", "verypoor", "severe"]:
            reply = f"For elderly citizens in {city_str}, the air quality of {aqi_str} is hazardous. They should stay indoors in a closed environment, avoid physical strain, and seek medical attention if breathing issues arise."
        else:
            reply = f"The AQI is {aqi_str} (Acceptable) in {city_str}. Elderly citizens can go for gentle walks, but those with heart or lung conditions should avoid early morning walks when air is denser."
            
    else:
        # Generic helpful AQI-based advice
        if status == "good":
            reply = f"The air quality in {city_str} is currently Good (AQI {aqi_str}). It's a perfect day to spend time outdoors, open your windows, and enjoy some clean air!"
        elif status == "satisfactory":
            reply = f"The AQI in {city_str} is Satisfactory ({aqi_str}). The air is safe for almost everyone, with no special precautions needed for normal routines."
        elif status == "moderate":
            reply = f"The AQI is Moderate ({aqi_str}) in {city_str}. Air quality is acceptable, but people with severe respiratory issues may experience slight discomfort and should be cautious."
        elif status == "poor":
            reply = f"The air in {city_str} is currently Poor (AQI {aqi_str}). Healthy individuals might experience minor breathing discomfort, while sensitive groups should significantly limit outdoor time."
        elif status == "verypoor":
            reply = f"Warning: The AQI is Very Poor ({aqi_str}) in {city_str}. Prolonged exposure can cause respiratory illnesses. We advise keeping doors/windows shut and staying indoors."
        else:
            reply = f"Critical Alert: The air quality in {city_str} is Severe (AQI {aqi_str}). This is a health emergency. Everyone should remain indoors, avoid all outdoor exposure, and run air purifiers."

    return {"reply": reply}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
