import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import threading
import time
from flask import Flask

# ------------------------------------------------------------
# ✅ Flask Web App (for Render)
# ------------------------------------------------------------
app = Flask(__name__)

@app.route('/')
def home():
    return "🚍 Bus Kalman Filter is running ✅"

# ------------------------------------------------------------
# Kalman Filter Class
# ------------------------------------------------------------
class KalmanFilter:
    def __init__(self, process_noise=0.2, measurement_noise=1.0, estimation_error=1.0, initial_estimate=10.0):
        self.Q = process_noise
        self.R = measurement_noise
        self.P = estimation_error
        self.x = initial_estimate
        self.measurement_count = 0

    def update(self, measurement, outlier_threshold=60):
        if abs(measurement - self.x) > outlier_threshold:
            print(f"  ⚠️  Ignoring outlier: {measurement:.1f} min (estimate: {self.x:.1f})")
            return self.x

        self.P += self.Q
        K = self.P / (self.P + self.R)
        self.x += K * (measurement - self.x)
        self.P *= (1 - K)
        self.measurement_count += 1
        return self.x

# ------------------------------------------------------------
# Firebase Initialization
# ------------------------------------------------------------
try:
    cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(cred, {
        "databaseURL": "https://buswisee-default-rtdb.asia-southeast1.firebasedatabase.app/"
    })
    print("✅ Firebase connected\n")
except Exception as e:
    print(f"❌ Firebase init error: {e}")
    exit(1)

# ------------------------------------------------------------
# Global States
# ------------------------------------------------------------
bus_states = {}
last_seen_timestamp = {}
state_lock = threading.Lock()

BUS_NAMES = ["BUS_A", "BUS_B", "BUS_C"]
POLL_INTERVAL = 3  # seconds

ROUTE_CONFIG = {
    "Davao→Gensan": {"outlier_threshold": 60, "initial_estimate": 180},
    "Gensan→Davao": {"outlier_threshold": 60, "initial_estimate": 180},
    "Davao→Kidapawan": {"outlier_threshold": 45, "initial_estimate": 120},
    "Kidapawan→Davao": {"outlier_threshold": 45, "initial_estimate": 120},
    "Davao→Cotabato": {"outlier_threshold": 90, "initial_estimate": 240},
    "Cotabato→Davao": {"outlier_threshold": 90, "initial_estimate": 240}
}

# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------
def parse_time(ts_str):
    if not ts_str or not isinstance(ts_str, str):
        return None
    for fmt in ["%Y-%m-%d %I:%M:%S.%f %p", "%Y-%m-%d %I:%M:%S %p"]:
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return None

def get_route_key(departure, arrival):
    return f"{departure}→{arrival}"

def load_kalman_state(bus_name, route_key):
    try:
        saved = db.reference(f"/buses/{bus_name}/kalman_state/{route_key}").get()
        config = ROUTE_CONFIG.get(route_key, {"outlier_threshold": 60, "initial_estimate": 10})
        
        if saved and isinstance(saved, dict) and "x" in saved:
            x_val = float(saved["x"])
            kalman = KalmanFilter(initial_estimate=x_val)
            kalman.P = float(saved.get("P", 10.0))
            kalman.measurement_count = int(saved.get("measurement_count", 0))
            print(f"  📂 [{bus_name}] {route_key}: Loaded est={kalman.x:.1f}min, trips={kalman.measurement_count}")
            return kalman
        else:
            initial_est = config["initial_estimate"]
            print(f"  🆕 [{bus_name}] {route_key}: Starting fresh at {initial_est} min")
            return KalmanFilter(initial_estimate=initial_est)
    except Exception as e:
        print(f"  ⚠️  [{bus_name}] {route_key} Load error: {e}")
        return KalmanFilter(initial_estimate=10)

def save_kalman_state(bus_name, route_key, kalman):
    try:
        db.reference(f"/buses/{bus_name}/kalman_state/{route_key}").update({
            "x": kalman.x,
            "P": kalman.P,
            "est_time": kalman.x,
            "measurement_count": kalman.measurement_count,
            "last_updated": datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
        })
    except Exception as e:
        print(f"  ⚠️  [{bus_name}] {route_key} Save error: {e}")

def process_status(bus_name, status, timestamp):
    ts = parse_time(timestamp)
    if not ts:
        print(f"  ⚠️  [{bus_name}] Invalid timestamp: {timestamp}")
        return

    with state_lock:
        if bus_name not in bus_states:
            bus_states[bus_name] = {"last_departure": None, "departure_time": None, "kalman_filters": {}}
            print(f"  📝 [{bus_name}] Initialized state")

        state = bus_states[bus_name]

        # Handle departures
        for city in ["Davao", "Gensan", "Kidapawan", "Cotabato"]:
            if f"Departed from {city}" in status:
                state["last_departure"] = city
                state["departure_time"] = ts
                print(f"[{bus_name}] 🚌 Departed {city} at {ts.strftime('%H:%M:%S')}")
                return

        # Handle arrivals
        arrivals = {
            "Arrived at Gensan": ("Davao", "Gensan"),
            "Arrived at Davao": ("Gensan", "Davao"),
            "Arrived at Kidapawan": ("Davao", "Kidapawan"),
            "Arrived at Cotabato": ("Davao", "Cotabato")
        }
        for key, (dep, arr) in arrivals.items():
            if key in status and state["last_departure"] == dep:
                update_kalman_for_arrival(bus_name, state, dep, arr, ts)
                return

def update_kalman_for_arrival(bus_name, state, departure, arrival, arrival_time):
    if state["departure_time"] is None:
        print(f"  ⚠️  [{bus_name}] No departure time recorded for {departure}→{arrival}")
        return
    
    route_key = get_route_key(departure, arrival)
    travel = (arrival_time - state["departure_time"]).total_seconds() / 60
    
    if route_key not in state["kalman_filters"]:
        state["kalman_filters"][route_key] = load_kalman_state(bus_name, route_key)
    
    kalman = state["kalman_filters"][route_key]
    config = ROUTE_CONFIG.get(route_key, {"outlier_threshold": 60})
    
    new_est = kalman.update(travel, outlier_threshold=config["outlier_threshold"])
    print(f"[{bus_name}] ✅ {route_key}: {travel:.1f}min | Est: {new_est:.1f}min | Trips: {kalman.measurement_count}")
    
    save_kalman_state(bus_name, route_key, kalman)
    state["last_departure"] = None
    state["departure_time"] = None

# ------------------------------------------------------------
# Poll Firebase
# ------------------------------------------------------------
def poll_firebase():
    print(f"📡 Starting polling mode (every {POLL_INTERVAL}s)\n")
    first_run = True
    while True:
        try:
            for bus_name in BUS_NAMES:
                bus_data = db.reference(f"/buses/{bus_name}/current_status").get()
                if first_run and bus_data:
                    status = bus_data.get("status", "Unknown")
                    ts = bus_data.get("received_timestamp", "Unknown")
                    print(f"[{bus_name}] Current Status: {status} | Timestamp: {ts}")
                
                if bus_data and isinstance(bus_data, dict):
                    status = bus_data.get("status")
                    ts = bus_data.get("received_timestamp") or bus_data.get("scan_timestamp")
                    if ts and status:
                        with state_lock:
                            if ts != last_seen_timestamp.get(bus_name):
                                last_seen_timestamp[bus_name] = ts
                                process_status(bus_name, status, ts)
            first_run = False
            time.sleep(POLL_INTERVAL)
        except Exception as e:
            print(f"❌ Polling error: {e}")
            time.sleep(5)

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("🚍 BUS KALMAN FILTER PREDICTOR (Render Ready)")
    print("=" * 60 + "\n")
    
    # Run Firebase polling in background thread
    polling_thread = threading.Thread(target=poll_firebase, daemon=True)
    polling_thread.start()
    
    # Start Flask app (keeps Render alive)
    app.run(host="0.0.0.0", port=10000)
