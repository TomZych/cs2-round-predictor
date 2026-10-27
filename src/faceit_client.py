import os
from dotenv import load_dotenv
import requests
import time

# CONFIG
load_dotenv()
API_KEY = os.getenv("FACEIT_API_KEY")


BASE_URL = "https://open.faceit.com/data/v4"
HEADERS = {
    "Authorization" : f"Bearer {API_KEY}"
}

# BASIC SAFETY CHECK TO IMPLEMENT FURTHER
if not API_KEY:
    raise SystemExit("KEY MISSING")

# CREATE OWN GET FUNC
def get(path, params=None, attempts=5):
    #Attempt 5 times to grab path
    for attempt in range(attempts):
        try:
            r = requests.get(
            f"{BASE_URL}{path}",
            params=params,
            headers=HEADERS,
            timeout=10
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            time.sleep(2 ** attempt) #Common practice per attempt increase time as a power of 2
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status() #Covers rest like 400,401,403
    
    raise RuntimeError(f"Gave up on {path} after {attempts} attempts")

