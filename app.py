import firebase_admin
from firebase_admin import credentials, db
from datetime import datetime
import threading
import time

# ---- Kalman Filter Class ----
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

# ---- Firebase Initialization ----
try:
    cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(cred, {
        "databaseURL": "https://buswisee-default-rtdb.asia-southeast1.firebasedatabase.app/"
    })
    print("✅ Firebase connected\n")
except Exception as e:
    print(f"❌ Firebase init error: {e}")
    exit(1)

# ---- Global bus states with thread lock ----
bus_states = {}
last_seen_timestamp = {}
state_lock = threading.Lock()

# ---- Configuration ----
BUS_NAMES = ["BUS_A", "BUS_B", "BUS_C"]
POLL_INTERVAL = 3  # seconds

# Route configurations with different outlier thresholds
ROUTE_CONFIG = {
    "Davao→Gensan": {"outlier_threshold": 60, "initial_estimate": 180},
    "Gensan→Davao": {"outlier_threshold": 60, "initial_estimate": 180},
    "Davao→Kidapawan": {"outlier_threshold": 45, "initial_estimate": 120},
    "Kidapawan→Davao": {"outlier_threshold": 45, "initial_estimate": 120},
    "Davao→Cotabato": {"outlier_threshold": 90, "initial_estimate": 240},
    "Cotabato→Davao": {"outlier_threshold": 90, "initial_estimate": 240}
}

# ---- Helper Functions ----
def parse_time(ts_str):
    """Parse timestamp string into datetime object"""
    if not ts_str or not isinstance(ts_str, str):
        return None
    
    for fmt in ["%Y-%m-%d %I:%M:%S.%f %p", "%Y-%m-%d %I:%M:%S %p"]:
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            continue
    return None

def get_route_key(departure, arrival):
    """Generate route key for Kalman filter storage"""
    return f"{departure}→{arrival}"

def load_kalman_state(bus_name, route_key):
    """Load Kalman filter state from Firebase for specific route"""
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
    """Save Kalman filter state to Firebase"""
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
    """Process bus status update and update Kalman filters"""
    ts = parse_time(timestamp)
    if not ts:
        print(f"  ⚠️  [{bus_name}] Invalid timestamp: {timestamp}")
        return

    with state_lock:
        # Initialize bus state if first time seeing this bus
        if bus_name not in bus_states:
            bus_states[bus_name] = {
                "last_departure": None,
                "departure_time": None,
                "kalman_filters": {}  # Separate filter per route
            }
            print(f"  📝 [{bus_name}] Initialized state")

        state = bus_states[bus_name]

        # ---- Handle departures ----
        if "Departed from Davao" in status:
            state["last_departure"] = "Davao"
            state["departure_time"] = ts
            print(f"[{bus_name}] 🚌 Departed Davao at {ts.strftime('%H:%M:%S')}")

        elif "Departed from Gensan" in status:
            state["last_departure"] = "Gensan"
            state["departure_time"] = ts
            print(f"[{bus_name}] 🚌 Departed Gensan at {ts.strftime('%H:%M:%S')}")

        elif "Departed from Kidapawan" in status:
            state["last_departure"] = "Kidapawan"
            state["departure_time"] = ts
            print(f"[{bus_name}] 🚌 Departed Kidapawan at {ts.strftime('%H:%M:%S')}")

        elif "Departed from Cotabato" in status:
            state["last_departure"] = "Cotabato"
            state["departure_time"] = ts
            print(f"[{bus_name}] 🚌 Departed Cotabato at {ts.strftime('%H:%M:%S')}")

        # ---- Handle arrivals and update Kalman filter ----
        elif "Arrived at Gensan" in status and state["last_departure"] == "Davao":
            update_kalman_for_arrival(bus_name, state, "Davao", "Gensan", ts)

        elif "Arrived at Davao" in status and state["last_departure"] in ["Gensan", "Kidapawan", "Cotabato"]:
            update_kalman_for_arrival(bus_name, state, state["last_departure"], "Davao", ts)

        elif "Arrived at Kidapawan" in status and state["last_departure"] == "Davao":
            update_kalman_for_arrival(bus_name, state, "Davao", "Kidapawan", ts)

        elif "Arrived at Cotabato" in status and state["last_departure"] == "Davao":
            update_kalman_for_arrival(bus_name, state, "Davao", "Cotabato", ts)

def update_kalman_for_arrival(bus_name, state, departure, arrival, arrival_time):
    """Update Kalman filter when bus arrives at destination"""
    if state["departure_time"] is None:
        print(f"  ⚠️  [{bus_name}] No departure time recorded for {departure}→{arrival}")
        return
    
    route_key = get_route_key(departure, arrival)
    travel = (arrival_time - state["departure_time"]).total_seconds() / 60
    
    # Get or create Kalman filter for this route
    if route_key not in state["kalman_filters"]:
        state["kalman_filters"][route_key] = load_kalman_state(bus_name, route_key)
    
    kalman = state["kalman_filters"][route_key]
    config = ROUTE_CONFIG.get(route_key, {"outlier_threshold": 60})
    
    # Update filter
    new_est = kalman.update(travel, outlier_threshold=config["outlier_threshold"])
    print(f"[{bus_name}] ✅ {route_key}: {travel:.1f}min | Est: {new_est:.1f}min | Trips: {kalman.measurement_count}")
    
    # Save to Firebase
    save_kalman_state(bus_name, route_key, kalman)
    
    # Reset departure state
    state["last_departure"] = None
    state["departure_time"] = None

# ---- Polling function ----
def poll_firebase():
    """Poll Firebase for updates every POLL_INTERVAL seconds"""
    print(f"📡 Starting polling mode (checking every {POLL_INTERVAL} seconds)\n")
    first_run = True
    
    while True:
        try:
            for bus_name in BUS_NAMES:
                bus_data = db.reference(f"/buses/{bus_name}/current_status").get()
                
                # On first run, just display current status
                if first_run and bus_data:
                    status = bus_data.get("status", "Unknown")
                    ts = bus_data.get("received_timestamp", "Unknown")
                    print(f"[{bus_name}] Current Status: {status} | Timestamp: {ts}")
                
                if bus_data and isinstance(bus_data, dict):
                    status = bus_data.get("status")
                    ts = bus_data.get("received_timestamp") or bus_data.get("scan_timestamp")
                    
                    # Only process if timestamp is NEW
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

# ---- Main execution ----
if __name__ == "__main__":
    print("=" * 60)
    print("🚍 BUS KALMAN FILTER PREDICTOR")
    print("=" * 60 + "\n")
    
    print("💾 Press Ctrl+C to stop.\n")
    
    # Start polling in background thread
    polling_thread = threading.Thread(target=poll_firebase, daemon=True)
    polling_thread.start()
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 Stopping...")
        exit(0)