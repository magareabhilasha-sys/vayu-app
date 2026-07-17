import os
import hashlib
from datetime import datetime
from pymongo import MongoClient

# MongoDB Client Setup
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(MONGO_URI)
db = client["vayu_db"]

# Collections
users_col = db["users"]
history_col = db["history"]

def hash_password(password: str) -> str:
    """Hash password using PBKDF2 with SHA-256."""
    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
    return salt.hex() + ":" + key.hex()

def verify_password(password: str, hashed: str) -> bool:
    """Verify password against PBKDF2-SHA-256 hash."""
    try:
        salt_hex, key_hex = hashed.split(":")
        salt = bytes.fromhex(salt_hex)
        key = bytes.fromhex(key_hex)
        new_key = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
        return key == new_key
    except Exception:
        return False

# --- User Account Operations ---

def get_user_by_email(email: str):
    return users_col.find_one({"email": email.strip().lower()})

def create_user(email: str, password: str):
    email = email.strip().lower()
    if get_user_by_email(email):
        return None
    
    hashed = hash_password(password)
    user_doc = {
        "email": email,
        "password": hashed,
        "settings": {
            "presetId": "mist",
            "background": "gradient-mist"
        },
        "created_at": datetime.utcnow()
    }
    users_col.insert_one(user_doc)
    return {
        "email": email,
        "settings": user_doc["settings"]
    }

def verify_user(email: str, password: str):
    user = get_user_by_email(email)
    if not user:
        return None
    if verify_password(password, user["password"]):
        return {
            "email": user["email"],
            "settings": user.get("settings", {"presetId": "mist", "background": "gradient-mist"})
        }
    return None

# --- User Customization Settings ---

def get_user_settings(email: str):
    user = get_user_by_email(email)
    if user:
        return user.get("settings", {"presetId": "mist", "background": "gradient-mist"})
    return {"presetId": "mist", "background": "gradient-mist"}

def update_user_settings(email: str, preset_id: str, background: str):
    email = email.strip().lower()
    users_col.update_one(
        {"email": email},
        {"$set": {"settings": {"presetId": preset_id, "background": background}}}
    )
    return {"presetId": preset_id, "background": background}

# --- Search History Logs ---

def save_search_history(email: str, city: str, aqi: int):
    email = email.strip().lower()
    log_doc = {
        "email": email,
        "city": city.strip(),
        "aqi": aqi,
        "timestamp": datetime.utcnow()
    }
    history_col.insert_one(log_doc)
    return True

def get_search_history(email: str, limit: int = 15):
    email = email.strip().lower()
    cursor = history_col.find({"email": email}).sort("timestamp", -1).limit(limit)
    history = []
    for doc in cursor:
        history.append({
            "city": doc["city"],
            "aqi": doc["aqi"],
            "timestamp": doc["timestamp"].isoformat()
        })
    return history

def clear_search_history(email: str):
    email = email.strip().lower()
    history_col.delete_many({"email": email})
    return True
