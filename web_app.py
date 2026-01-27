"""
Web Dashboard for Resource Allocation Engine

Provides visual interface with:
1. Truck Simulation - click-to-place trucks and deliveries, run Greedy vs Hungarian
2. Algorithm Comparison - edge-case scenarios where Greedy loses to Hungarian
"""

import time
from flask import Flask, render_template, jsonify, request as flask_request

from resource_allocator import Resource, Request, Location, TimeSlot
from hungarian_allocator import HungarianAllocator, GreedyAllocator

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def location_to_dict(loc):
    return {"name": loc.name, "lat": loc.latitude, "lng": loc.longitude}


def batch_to_dict(batch_result, resources, requests):
    """Convert BatchAssignment to JSON-serializable dict."""
    res_map = {r.resource_id: r for r in resources}
    req_map = {r.request_id: r for r in requests}
    assignments = []
    for req_id, res_id, cost in batch_result.assignments:
        req = req_map.get(req_id)
        res = res_map.get(res_id) if res_id else None
        assignments.append({
            "request_id": req_id,
            "resource_id": res_id,
            "cost": round(cost, 2) if cost < 1e8 else None,
            "resource_location": location_to_dict(res.current_location) if res else None,
            "request_location": location_to_dict(req.location) if req else None,
        })
    return {
        "assignments": assignments,
        "total_cost": round(batch_result.total_cost, 2) if batch_result.total_cost < 1e8 else None,
        "method": batch_result.method,
    }


# ---------------------------------------------------------------------------
# Edge case scenarios where Greedy loses to Hungarian
# ---------------------------------------------------------------------------
EDGE_CASES = {}


def _build_edge_cases():
    # Pattern: Delivery-1 is moderately close to Truck-A (closer than B),
    # so Greedy grabs Truck-A.  But Delivery-2 is VERY close to Truck-A.
    # Hungarian saves Truck-A for Delivery-2 and sends B to Delivery-1.

    # --- Edge 1: Northeast Corridor ---
    EDGE_CASES["northeast_corridor"] = {
        "name": "Northeast Corridor",
        "setup": "Trucks: Truck-A in Trenton NJ, Truck-B in Syracuse NY.\nDeliver to: Scranton PA and Princeton NJ.\nGoal: Minimize total miles driven across both deliveries.",
        "description": "Greedy grabs Truck-A for Scranton (~95 mi) because that request comes first. But Princeton is only ~10 mi from Trenton! Hungarian saves Truck-A for nearby Princeton and sends Syracuse to Scranton instead.",
        "resources": [
            Resource("Truck-A", Location("Trenton NJ", 40.22, -74.76), [], {}),
            Resource("Truck-B", Location("Syracuse NY", 43.05, -76.15), [], {}),
        ],
        "requests": [
            Request("Delivery-1", Location("Scranton PA", 41.41, -75.66), TimeSlot.MONDAY_AM, {}),
            Request("Delivery-2", Location("Princeton NJ", 40.35, -74.66), TimeSlot.MONDAY_PM, {}),
        ],
    }

    # --- Edge 2: Midwest Mismatch ---
    EDGE_CASES["midwest_mismatch"] = {
        "name": "Midwest Mismatch",
        "setup": "Trucks: Truck-A in Chicago IL, Truck-B in Minneapolis MN.\nDeliver to: Madison WI and Evanston IL.\nGoal: Minimize total miles driven across both deliveries.",
        "description": "Greedy sends Chicago's truck to Madison (~147 mi) because it processes first. But Evanston is a Chicago suburb only ~12 mi away! Hungarian keeps Truck-A local and sends Minneapolis to Madison.",
        "resources": [
            Resource("Truck-A", Location("Chicago IL", 41.88, -87.63), [], {}),
            Resource("Truck-B", Location("Minneapolis MN", 44.98, -93.27), [], {}),
        ],
        "requests": [
            Request("Delivery-1", Location("Madison WI", 43.07, -89.40), TimeSlot.MONDAY_AM, {}),
            Request("Delivery-2", Location("Evanston IL", 42.05, -87.68), TimeSlot.MONDAY_PM, {}),
        ],
    }

    # --- Edge 3: Texas Triangle (3 trucks) ---
    EDGE_CASES["texas_triangle"] = {
        "name": "Texas Triangle",
        "setup": "Trucks: Truck-A in Dallas TX, Truck-B in Houston TX, Truck-C in El Paso TX.\nDeliver to: Waco TX, Fort Worth TX, and Midland TX.\nGoal: Minimize total miles driven across all three deliveries.",
        "description": "Greedy sends Dallas to Waco (~95 mi) first, leaving Fort Worth (only ~30 mi from Dallas!) to be served by Houston (~265 mi). Hungarian keeps Dallas for nearby Fort Worth and sends Houston to Waco.",
        "resources": [
            Resource("Truck-A", Location("Dallas TX", 32.78, -96.80), [], {}),
            Resource("Truck-B", Location("Houston TX", 29.76, -95.37), [], {}),
            Resource("Truck-C", Location("El Paso TX", 31.76, -106.44), [], {}),
        ],
        "requests": [
            Request("Delivery-1", Location("Waco TX", 31.55, -97.15), TimeSlot.MONDAY_AM, {}),
            Request("Delivery-2", Location("Fort Worth TX", 32.76, -97.33), TimeSlot.MONDAY_PM, {}),
            Request("Delivery-3", Location("Midland TX", 31.99, -102.08), TimeSlot.TUESDAY_AM, {}),
        ],
    }

    # --- Edge 4: Pacific Northwest ---
    EDGE_CASES["pacific_northwest"] = {
        "name": "Pacific Northwest",
        "setup": "Trucks: Truck-A in Portland OR, Truck-B in Boise ID.\nDeliver to: Bend OR and Beaverton OR.\nGoal: Minimize total miles driven across both deliveries.",
        "description": "Greedy sends Portland's truck to Bend (~130 mi) because that request comes first. But Beaverton is a Portland suburb just ~7 mi away! Hungarian keeps Truck-A local and sends Boise to Bend.",
        "resources": [
            Resource("Truck-A", Location("Portland OR", 45.52, -122.68), [], {}),
            Resource("Truck-B", Location("Boise ID", 43.62, -116.20), [], {}),
        ],
        "requests": [
            Request("Delivery-1", Location("Bend OR", 44.06, -121.31), TimeSlot.MONDAY_AM, {}),
            Request("Delivery-2", Location("Beaverton OR", 45.49, -122.80), TimeSlot.MONDAY_PM, {}),
        ],
    }

    # --- Edge 5: Southeast Cascade (4 trucks) ---
    EDGE_CASES["southeast_cascade"] = {
        "name": "Southeast Cascade",
        "setup": "Trucks: Truck-A in Atlanta GA, Truck-B in Nashville TN, Truck-C in Charlotte NC, Truck-D in Jacksonville FL.\nDeliver to: Chattanooga TN, Marietta GA, Knoxville TN, and Savannah GA.\nGoal: Minimize total miles driven across all four deliveries.",
        "description": "Greedy grabs Atlanta for Chattanooga (~110 mi), but Marietta is a suburb only ~15 mi from Atlanta! The cascade forces Nashville to cover Marietta (~200 mi) instead of the closer Chattanooga (~130 mi).",
        "resources": [
            Resource("Truck-A", Location("Atlanta GA", 33.75, -84.39), [], {}),
            Resource("Truck-B", Location("Nashville TN", 36.16, -86.78), [], {}),
            Resource("Truck-C", Location("Charlotte NC", 35.23, -80.84), [], {}),
            Resource("Truck-D", Location("Jacksonville FL", 30.33, -81.66), [], {}),
        ],
        "requests": [
            Request("Delivery-1", Location("Chattanooga TN", 35.05, -85.31), TimeSlot.MONDAY_AM, {}),
            Request("Delivery-2", Location("Marietta GA", 33.95, -84.55), TimeSlot.MONDAY_PM, {}),
            Request("Delivery-3", Location("Knoxville TN", 35.96, -83.92), TimeSlot.TUESDAY_AM, {}),
            Request("Delivery-4", Location("Savannah GA", 32.08, -81.09), TimeSlot.TUESDAY_PM, {}),
        ],
    }


_build_edge_cases()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/api/edge-cases")
def list_edge_cases():
    out = {}
    for key, sc in EDGE_CASES.items():
        out[key] = {
            "name": sc["name"],
            "setup": sc["setup"],
            "description": sc["description"],
            "resources": [
                {"id": r.resource_id, "location": location_to_dict(r.current_location)}
                for r in sc["resources"]
            ],
            "requests": [
                {"id": r.request_id, "location": location_to_dict(r.location)}
                for r in sc["requests"]
            ],
        }
    return jsonify(out)


@app.route("/api/compare-edge", methods=["POST"])
def compare_edge():
    data = flask_request.json
    key = data.get("edge_case")
    if key not in EDGE_CASES:
        return jsonify({"error": "Unknown edge case"}), 400

    sc = EDGE_CASES[key]
    resources = sc["resources"]
    requests = sc["requests"]
    res_map = {r.resource_id: r for r in resources}
    req_map = {r.request_id: r for r in requests}

    g = GreedyAllocator()
    t0 = time.perf_counter()
    greedy_result = g.batch_assign(requests, resources)
    greedy_ms = (time.perf_counter() - t0) * 1000

    h = HungarianAllocator()
    t0 = time.perf_counter()
    hungarian_result = h.batch_assign(requests, resources)
    hungarian_ms = (time.perf_counter() - t0) * 1000

    # Per-assignment distances
    def get_distances(batch_result):
        dists = []
        for req_id, res_id, cost in batch_result.assignments:
            req = req_map.get(req_id)
            res = res_map.get(res_id) if res_id else None
            d = res.current_location.distance_to(req.location) if res else None
            dists.append(round(d, 1) if d is not None else None)
        return dists

    savings = greedy_result.total_cost - hungarian_result.total_cost
    pct = (savings / greedy_result.total_cost * 100) if greedy_result.total_cost > 0 else 0

    return jsonify({
        "name": sc["name"],
        "description": sc["description"],
        "greedy": {**batch_to_dict(greedy_result, resources, requests),
                   "elapsed_ms": round(greedy_ms, 2),
                   "distances": get_distances(greedy_result)},
        "hungarian": {**batch_to_dict(hungarian_result, resources, requests),
                      "elapsed_ms": round(hungarian_ms, 2),
                      "distances": get_distances(hungarian_result)},
        "savings": round(savings, 2),
        "savings_pct": round(pct, 1),
        "resources": _resources_json(resources),
        "requests": _requests_json(requests),
    })


@app.route("/api/compare", methods=["POST"])
def compare():
    data = flask_request.json

    if "resources" in data and "requests" in data:
        resources, requests = _parse_custom(data)
    else:
        return jsonify({"error": "Provide resources and requests"}), 400

    res_map = {r.resource_id: r for r in resources}
    req_map = {r.request_id: r for r in requests}

    # Greedy
    g = GreedyAllocator()
    t0 = time.perf_counter()
    greedy_result = g.batch_assign(requests, resources)
    greedy_ms = (time.perf_counter() - t0) * 1000

    # Hungarian
    h = HungarianAllocator()
    t0 = time.perf_counter()
    hungarian_result = h.batch_assign(requests, resources)
    hungarian_ms = (time.perf_counter() - t0) * 1000

    # Per-assignment distance breakdown
    greedy_distances = []
    hungarian_distances = []
    for req_id, res_id, cost in greedy_result.assignments:
        req = req_map.get(req_id)
        res = res_map.get(res_id) if res_id else None
        dist = res.current_location.distance_to(req.location) if res else None
        greedy_distances.append(round(dist, 1) if dist is not None else None)
    for req_id, res_id, cost in hungarian_result.assignments:
        req = req_map.get(req_id)
        res = res_map.get(res_id) if res_id else None
        dist = res.current_location.distance_to(req.location) if res else None
        hungarian_distances.append(round(dist, 1) if dist is not None else None)

    savings = greedy_result.total_cost - hungarian_result.total_cost
    pct = (savings / greedy_result.total_cost * 100) if greedy_result.total_cost > 0 else 0

    return jsonify({
        "greedy": {**batch_to_dict(greedy_result, resources, requests),
                   "elapsed_ms": round(greedy_ms, 2),
                   "distances": greedy_distances},
        "hungarian": {**batch_to_dict(hungarian_result, resources, requests),
                      "elapsed_ms": round(hungarian_ms, 2),
                      "distances": hungarian_distances},
        "savings": round(savings, 2),
        "savings_pct": round(pct, 1),
        "resources": _resources_json(resources),
        "requests": _requests_json(requests),
    })


# ---------------------------------------------------------------------------
# Custom scenario parsing
# ---------------------------------------------------------------------------

def _parse_custom(data):
    resources = []
    for r in data["resources"]:
        resources.append(Resource(
            resource_id=r["id"],
            current_location=Location(r["name"], r["lat"], r["lng"]),
            capabilities=r.get("capabilities", {}),
        ))
    requests = []
    ts_map = {ts.value: ts for ts in TimeSlot}
    for rq in data["requests"]:
        ts = ts_map.get(rq.get("time_slot", "MON_AM"), TimeSlot.MONDAY_AM)
        requests.append(Request(
            request_id=rq["id"],
            location=Location(rq["name"], rq["lat"], rq["lng"]),
            time_slot=ts,
            requirements=rq.get("requirements", {}),
        ))
    return resources, requests


def _resources_json(resources):
    return [{"id": r.resource_id, "location": location_to_dict(r.current_location),
             "capabilities": r.capabilities, "schedule_count": len(r.schedule)}
            for r in resources]


def _requests_json(requests):
    return [{"id": r.request_id, "location": location_to_dict(r.location),
             "time_slot": r.time_slot.value, "requirements": r.requirements}
            for r in requests]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import socket

    def find_open_port(start=5000):
        for port in range(start, start + 100):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        return start

    port = find_open_port()
    print(f"\n  Resource Allocation Engine - Visual Dashboard")
    print(f"  Open http://localhost:{port} in your browser\n")
    app.run(debug=True, port=port)
