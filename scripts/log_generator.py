import os
import time
import random
import requests
import pandas as pd

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:5000")
API_URL = f"{BASE_URL}/predict"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Use only the dataset with known attack classes (those the model was trained on)
CSV_PATH = os.path.join(BASE_DIR, "ml", "data", "test_known_only.csv")

# Fall back to full test.csv if filtered version doesn't exist
if not os.path.exists(CSV_PATH):
    CSV_PATH = os.path.join(BASE_DIR, "ml", "data", "test.csv")

df = pd.read_csv(CSV_PATH)

# Separate features and label
label_col = df.columns[-1]
features_df = df.iloc[:, :-1]
labels = df[label_col]

# Group by attack type for balanced sampling
grouped = df.groupby(label_col)

print(f"[+] Loaded dataset with {len(df)} rows and {len(grouped)} attack types")

def generate_realistic_log():
    """
    Generate a single log with realistic attack ratio (~25% attacks, 75% normal)
    and minimal noise to simulate real-world traffic patterns.
    
    Noise strategy:
    - Normal logs: mostly tiny noise (95%) with occasional small perturbations (5%)
    - Attack logs: small noise (85%) with occasional moderate noise (15%)
      This creates realistic variance while preserving attack signatures
    """

    # 75% chance of normal traffic, 25% attack (realistic security scenario)
    if random.random() < 0.75:
        # Normal traffic - use "normal" class only
        attack_type = "normal"
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]
    else:
        # Attack traffic - random attack type (exclude "normal")
        attack_types = [t for t in grouped.groups.keys() if t != "normal"]
        attack_type = random.choice(attack_types)
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]

    features = []

    for val in row[:-1]:  # exclude label
        try:
            val = float(val)

            # 🔥 MINIMAL NOISE for realistic traffic
            if attack_type == "normal":
                # Normal traffic: very minimal noise (95% tiny, 5% small)
                # This simulates legitimate traffic with minor measurement variance
                if random.random() < 0.95:
                    noise = random.uniform(-0.04, 0.04)
                else:
                    noise = random.uniform(-0.12, 0.12)
            else:
                # Attack traffic: small noise (85% mild, 15% moderate)
                # Attacks have more variance due to different attack intensities
                if random.random() < 0.85:
                    noise = random.uniform(-0.08, 0.08)
                else:
                    noise = random.uniform(-0.25, 0.25)

            features.append(val + noise)

        except:
            features.append(val)

    return features

def generate_attack_burst(size=8):
    """
    Simulate attack bursts (real-world scenario where attackers repeat similar actions).
    
    Strategy:
    - Pick a random attack type
    - Generate 'size' logs of that attack type with consistent small noise
    - This simulates coordinated attack attempts (e.g., port scanning, DoS flood)
    """
    attack_types = [t for t in grouped.groups.keys() if t != "normal"]
    attack_type = random.choice(attack_types)
    burst = []

    for _ in range(size):
        row = grouped.get_group(attack_type).sample(n=1).iloc[0]

        features = []
        for val in row[:-1]:
            try:
                val = float(val)
                # Small consistent noise for burst (simulates repeated similar actions)
                noise = random.uniform(-0.15, 0.15)
                features.append(val + noise)
            except:
                features.append(val)

        burst.append(features)

    return burst

def start_log_generator(interval=1):
    """
    Main log generator loop. Runs continuously, generating logs and sending them to the backend.
    
    Corrected counter logic:
    - A normal event: total_generated+1, normal_generated+1
    - A burst of 8: total_generated+8, attack_generated+8, burst_count+1
    - Anomaly rate = attack_generated / total_generated (never >100%)
    
    Behavior:
    - Generates logs at configurable interval (default: 1 second per log)
    - 75% normal traffic, 25% attacks
    - Occasional attack bursts (10% chance every 5-10 logs)
    - Prints statistics every 50 generated events
    
    Usage:
    - standalone: python scripts/log_generator.py
    - import: from scripts.log_generator import start_log_generator; start_log_generator()
    """
    print(f"[*] Starting log generator (interval={interval}s)")
    print(f"[*] Target API: {API_URL}")
    print(f"[*] Dataset: test_known_only.csv (22 known attack types)")
    print(f"[*] Traffic ratio: 75% normal, 25% attacks")
    print(f"[*] Burst probability: 10% (8 consecutive attacks)")
    print()

    total_generated = 0
    normal_generated = 0
    attack_generated = 0
    burst_count = 0
    successful_requests = 0
    failed_requests = 0
    timed_out_requests = 0
    total_request_time = 0
    rf_inference_time = 0
    dnn_inference_time = 0

    while True:
        total_generated += 1  # Increment for each event (one event = one API request)

        try:
            # 🔥 Occasionally trigger burst attack (10% chance)
            if random.random() < 0.10:
                burst_logs = generate_attack_burst(size=8)
                burst_count += 1  # Count burst episode once

                for features in burst_logs:
                    try:
                        req_start = time.time()
                        response = requests.post(API_URL, json={"features": features}, timeout=10)
                        req_time = time.time() - req_start

                        total_request_time += req_time

                        if response.status_code == 200:
                            successful_requests += 1  # Only count truly successful requests
                            resp_data = response.json()

                            # Extract timing from response (API returns timing.*_ms fields)
                            timing = resp_data.get("timing", {})
                            if "rf_inference_ms" in timing:
                                # Convert from ms to seconds for internal tracking
                                rf_inference_time += timing["rf_inference_ms"] / 1000.0
                            if "dnn_inference_ms" in timing:
                                dnn_inference_time += timing["dnn_inference_ms"] / 1000.0

                            # Count generated events based on the attack source label, not RF prediction
                            attack_generated += 1  # Each burst event is an attack event
                        else:
                            failed_requests += 1  # Non-200 response is a failure

                    except requests.exceptions.Timeout:
                        timed_out_requests += 1
                        failed_requests += 1  # Timeout counts as a failed request
                        print(f"[!] API timeout - backend may be slow or down")
                    except requests.exceptions.ConnectionError:
                        timed_out_requests += 1
                        failed_requests += 1  # Connection error counts as a failed request
                        print(f"[!] API connection error - backend may be down")

                # Add 7 more to total_generated (1 was already counted at loop start)
                total_generated += 7  # FIX: Total is loop iterations + 7 more for burst events

                print(f"[!] Burst #{burst_count} triggered (8 attacks)")

            else:
                # Normal log (75% normal traffic in long run)
                try:
                    features = generate_realistic_log()
                    req_start = time.time()
                    response = requests.post(API_URL, json={"features": features}, timeout=10)
                    req_time = time.time() - req_start

                    total_request_time += req_time

                    if response.status_code == 200:
                        successful_requests += 1  # Only count truly successful requests
                        resp_data = response.json()

                        # Extract timing from response (API returns timing.*_ms fields)
                        timing = resp_data.get("timing", {})
                        if "rf_inference_ms" in timing:
                            rf_inference_time += timing["rf_inference_ms"] / 1000.0
                        if "dnn_inference_ms" in timing:
                            dnn_inference_time += timing["dnn_inference_ms"] / 1000.0

                        # Count based on the attack source label (not RF prediction)
                        # This ensures total_generated = normal_generated + attack_generated
                        normal_generated += 1
                    else:
                        failed_requests += 1  # Non-200 response is a failure

                except requests.exceptions.Timeout:
                    timed_out_requests += 1
                    failed_requests += 1  # Timeout counts as a failed request
                    print(f"[!] API timeout - backend may be slow or down")
                except requests.exceptions.ConnectionError:
                    timed_out_requests += 1
                    failed_requests += 1  # Connection error counts as a failed request
                    print(f"[!] API connection error - backend may be down")

            # Print statistics every 50 generated events
            if total_generated % 50 == 0:
                avg_request_time = total_request_time / successful_requests if successful_requests > 0 else 0
                avg_rf_time = rf_inference_time / successful_requests if successful_requests > 0 else 0
                avg_dnn_time = dnn_inference_time / successful_requests if successful_requests > 0 else 0

                # Anomaly rate based on generated events (attack / total, never >100%)
                anomaly_rate = (attack_generated / total_generated * 100) if total_generated > 0 else 0

                # Ensure rate doesn't exceed 100% due to any edge cases
                anomaly_rate = min(anomaly_rate, 100.0)

                print(f"[*] Total: {total_generated} | Normal: {normal_generated} | Attacks: {attack_generated} | "
                      f"Bursts: {burst_count} | Success: {successful_requests} | Failed: {failed_requests} | "
                      f"Timeouts: {timed_out_requests} | Rate: {anomaly_rate:.1f}% | "
                      f"Req: {avg_request_time*1000:.0f}ms | RF: {avg_rf_time*1000:.0f}ms | DNN: {avg_dnn_time*1000:.0f}ms")

        except requests.exceptions.Timeout:
            timed_out_requests += 1
            failed_requests += 1  # Timeout counts as a failed request
            print(f"[!] API timeout - backend may be slow or down")
        except requests.exceptions.ConnectionError:
            timed_out_requests += 1
            failed_requests += 1  # Connection error counts as a failed request
            print(f"[!] API connection error - backend may be down")
        except Exception as e:
            print(f"[!] Generator Error: {e}")

        time.sleep(interval)

if __name__ == "__main__":
    start_log_generator(interval=1)
