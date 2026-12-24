import os
import json
import hashlib
import requests

def publish_latest_to_store(latest_payload: dict, state_path: str = "docs/data/state.json") -> None:
    store_url = os.environ.get("WIRP_STORE_URL", "").strip()
    write_token = os.environ.get("WIRP_WRITE_TOKEN", "").strip()
    if not store_url or not write_token:
        return

    serialized = json.dumps(latest_payload, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    prev_digest = None
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                prev_state = json.load(f)
                prev_digest = prev_state.get("last_payload_sha256")
        except Exception:
            prev_digest = None

    if digest == prev_digest:
        return

    resp = requests.post(
        store_url,
        data=serialized.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {write_token}",
        },
        timeout=15,
    )
    resp.raise_for_status()

    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    state_data = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state_data = json.load(f)
        except Exception:
            state_data = {}
    state_data["last_payload_sha256"] = digest
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state_data, f, ensure_ascii=False, indent=2)
