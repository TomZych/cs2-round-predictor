import json
import faceit_client

pid = "e5e8e2a6-d716-4493-b949-e16965f41654"   # donk666
print(json.dumps(faceit_client.get(f"/players/{pid}/history", {"game": "cs2", "limit": 3}), indent=2))