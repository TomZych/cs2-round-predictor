import json
import faceit_client
import requests

url = "https://demos-europe-central.backblaze.faceit-cdn.net/cs2/1-0a8d453a-4895-4668-a0d2-bf35f9707a11-1-1.dem.zst"
r = requests.get(url, timeout=30)
print(r.status_code, len(r.content), "bytes")