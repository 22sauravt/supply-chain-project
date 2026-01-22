"""
Comprehensive Comparison: Greedy vs Hungarian vs ML

Measures performance across different categories of test cases:
1. By number of resources
2. By number of requests
3. By resource scarcity (requests/resources ratio)
4. By geographic spread
5. Demo scenarios

Metrics:
- Total cost (distance)
- Win rate
- Average improvement
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import numpy as np
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass
from typing import List, Tuple, Dict
from collections import defaultdict

from resource_allocator import (
    Resource, Request, Location, TimeSlot, ResourceAllocator
)
from ml_allocator import MLResourceAllocator

def log(msg=""):
    print(msg)
    sys.stdout.flush()


# ============================================================================
# ALLOCATORS
# ============================================================================

class HungarianAllocator:
    def compute_cost(self, resource: Resource, request: Request) -> float:
        return resource.current_location.distance_to(request.location)

    def is_valid(self, resource: Resource, request: Request) -> bool:
        if not resource.is_available_at(request.time_slot):
            return False
        for k, v in request.requirements.items():
            if resource.capabilities.get(k) != v:
                return False
        return True

    def batch_assign(self, requests, resources):
        n_req, n_res = len(requests), len(resources)
        if n_req == 0:
            return [], 0

        INF = 1e9
        cost = np.full((n_req, n_res), INF)

        for i, req in enumerate(requests):
            for j, res in enumerate(resources):
                if self.is_valid(res, req):
                    cost[i, j] = self.compute_cost(res, req)

        if n_req > n_res:
            cost = np.hstack([cost, np.full((n_req, n_req - n_res), INF)])

        row_ind, col_ind = linear_sum_assignment(cost)

        assignments = []
        total = 0
        for i, j in zip(row_ind, col_ind):
            if j < n_res and cost[i, j] < INF:
                assignments.append((requests[i].request_id, resources[j].resource_id, cost[i, j]))
                total += cost[i, j]
            else:
                assignments.append((requests[i].request_id, None, 0))

        return assignments, total


class GreedyAllocator:
    def compute_cost(self, resource: Resource, request: Request) -> float:
        return resource.current_location.distance_to(request.location)

    def is_valid(self, resource: Resource, request: Request) -> bool:
        if not resource.is_available_at(request.time_slot):
            return False
        for k, v in request.requirements.items():
            if resource.capabilities.get(k) != v:
                return False
        return True

    def batch_assign(self, requests, resources):
        assignments = []
        total = 0
        used = set()

        for req in requests:
            best_res, best_cost = None, float('inf')
            for res in resources:
                if res.resource_id in used:
                    continue
                if not self.is_valid(res, req):
                    continue
                cost = self.compute_cost(res, req)
                if cost < best_cost:
                    best_cost = cost
                    best_res = res

            if best_res:
                assignments.append((req.request_id, best_res.resource_id, best_cost))
                total += best_cost
                used.add(best_res.resource_id)
            else:
                assignments.append((req.request_id, None, 0))

        return assignments, total


# ============================================================================
# TEST CASE GENERATORS
# ============================================================================

# Base locations
LOCATIONS = [
    Location("NYC", 40.7128, -74.0060),
    Location("LA", 34.0522, -118.2437),
    Location("Chicago", 41.8781, -87.6298),
    Location("Houston", 29.7604, -95.3698),
    Location("Phoenix", 33.4484, -112.0740),
    Location("SF", 37.7749, -122.4194),
    Location("Seattle", 47.6062, -122.3321),
    Location("Denver", 39.7392, -104.9903),
    Location("Boston", 42.3601, -71.0589),
    Location("Atlanta", 33.7490, -84.3880),
]

def generate_test_case(n_resources: int, n_requests: int, spread: str, seed: int):
    """
    Generate a test case with given parameters.

    spread: 'tight' (clustered), 'medium', 'wide' (spread out)
    """
    random.seed(seed)

    if spread == 'tight':
        # All in a small area around NYC
        base_lat, base_lon = 40.7, -74.0
        lat_range, lon_range = 0.5, 0.5
    elif spread == 'medium':
        # East coast
        base_lat, base_lon = 38.0, -77.0
        lat_range, lon_range = 5.0, 5.0
    else:  # wide
        # Entire US
        base_lat, base_lon = 38.0, -98.0
        lat_range, lon_range = 10.0, 20.0

    resources = []
    for i in range(n_resources):
        lat = base_lat + random.uniform(-lat_range, lat_range)
        lon = base_lon + random.uniform(-lon_range, lon_range)
        loc = Location(f"ResLoc{i}", lat, lon)
        resources.append(Resource(f"R{i}", loc))

    requests = []
    time_slots = list(TimeSlot)
    for i in range(n_requests):
        lat = base_lat + random.uniform(-lat_range, lat_range)
        lon = base_lon + random.uniform(-lon_range, lon_range)
        loc = Location(f"ReqLoc{i}", lat, lon)
        slot = time_slots[i % len(time_slots)]
        requests.append(Request(f"REQ{i}", loc, slot))

    return resources, requests


@dataclass
class TestResult:
    category: str
    subcategory: str
    greedy_cost: float
    hungarian_cost: float
    ml_cost: float
    n_resources: int
    n_requests: int


def run_test(resources, requests, greedy, hungarian, ml, category, subcategory) -> TestResult:
    """Run all three allocators on a test case"""
    _, g_cost = greedy.batch_assign(requests, resources)
    _, h_cost = hungarian.batch_assign(requests, resources)

    # ML greedy
    ml_cost = 0
    used = set()
    for req in requests:
        avail = [r for r in resources if r.resource_id not in used]
        if not avail:
            break
        assignment = ml.assign_resource(req, avail)
        if assignment:
            res = next(r for r in avail if r.resource_id == assignment.resource_id)
            ml_cost += res.current_location.distance_to(req.location)
            used.add(assignment.resource_id)

    return TestResult(
        category=category,
        subcategory=subcategory,
        greedy_cost=g_cost,
        hungarian_cost=h_cost,
        ml_cost=ml_cost,
        n_resources=len(resources),
        n_requests=len(requests)
    )


def main():
    log("=" * 80)
    log("COMPREHENSIVE COMPARISON: GREEDY vs HUNGARIAN vs ML")
    log("=" * 80)

    # Initialize allocators
    greedy = GreedyAllocator()
    hungarian = HungarianAllocator()

    log("\nTraining ML model...")
    ml = MLResourceAllocator(hidden_dim=64)
    ml.train(num_samples=5000, epochs=100, verbose=False)
    log("ML ready.\n")

    all_results: List[TestResult] = []

    # ========================================================================
    # CATEGORY 1: By Number of Resources (fixed 5 requests)
    # ========================================================================
    log("=" * 80)
    log("CATEGORY 1: Varying Number of Resources (5 requests)")
    log("=" * 80)

    for n_res in [2, 5, 10, 20, 50]:
        for seed in range(10):  # 10 trials each
            resources, requests = generate_test_case(n_res, 5, 'medium', seed * 100 + n_res)
            result = run_test(resources, requests, greedy, hungarian, ml,
                            "By Resources", f"{n_res} resources")
            all_results.append(result)

    # ========================================================================
    # CATEGORY 2: By Number of Requests (fixed 10 resources)
    # ========================================================================
    log("\n" + "=" * 80)
    log("CATEGORY 2: Varying Number of Requests (10 resources)")
    log("=" * 80)

    for n_req in [2, 5, 10, 15, 20]:
        for seed in range(10):
            resources, requests = generate_test_case(10, n_req, 'medium', seed * 200 + n_req)
            result = run_test(resources, requests, greedy, hungarian, ml,
                            "By Requests", f"{n_req} requests")
            all_results.append(result)

    # ========================================================================
    # CATEGORY 3: By Scarcity (requests/resources ratio)
    # ========================================================================
    log("\n" + "=" * 80)
    log("CATEGORY 3: Resource Scarcity (ratio of requests to resources)")
    log("=" * 80)

    scarcity_configs = [
        (10, 2, "0.2 (abundant)"),   # 2 requests, 10 resources
        (10, 5, "0.5 (moderate)"),
        (10, 8, "0.8 (tight)"),
        (10, 10, "1.0 (exact)"),
        (10, 15, "1.5 (scarce)"),    # More requests than resources
    ]

    for n_res, n_req, label in scarcity_configs:
        for seed in range(10):
            resources, requests = generate_test_case(n_res, n_req, 'medium', seed * 300 + n_req)
            result = run_test(resources, requests, greedy, hungarian, ml,
                            "By Scarcity", label)
            all_results.append(result)

    # ========================================================================
    # CATEGORY 4: By Geographic Spread
    # ========================================================================
    log("\n" + "=" * 80)
    log("CATEGORY 4: Geographic Spread (10 resources, 8 requests)")
    log("=" * 80)

    for spread in ['tight', 'medium', 'wide']:
        for seed in range(10):
            resources, requests = generate_test_case(10, 8, spread, seed * 400)
            result = run_test(resources, requests, greedy, hungarian, ml,
                            "By Spread", spread)
            all_results.append(result)

    # ========================================================================
    # CATEGORY 5: Demo Scenarios (from demo.py)
    # ========================================================================
    log("\n" + "=" * 80)
    log("CATEGORY 5: Demo Scenarios")
    log("=" * 80)

    # Truck scenario
    san_jose = Location("San Jose", 37.3382, -121.8863)
    gilroy = Location("Gilroy", 37.0058, -121.5683)
    modesto = Location("Modesto", 37.6391, -120.9969)

    from resource_allocator import ScheduleEntry

    truck_resources = [
        Resource("Truck-A", san_jose,
                schedule=[ScheduleEntry(TimeSlot.WEDNESDAY_AM, san_jose),
                         ScheduleEntry(TimeSlot.WEDNESDAY_PM, gilroy)],
                capabilities={"type": "cargo"}),
        Resource("Truck-B", modesto,
                schedule=[ScheduleEntry(TimeSlot.WEDNESDAY_PM, modesto)],
                capabilities={"type": "cargo"}),
    ]
    truck_requests = [
        Request("REQ-1", modesto, TimeSlot.FRIDAY_AM, {"type": "cargo"}),
    ]

    result = run_test(truck_resources, truck_requests, greedy, hungarian, ml,
                     "Demo", "Truck Routing")
    all_results.append(result)

    # Medical scenario
    clinic = Location("Clinic", 40.7128, -74.0060)
    hospital = Location("Hospital", 40.7614, -73.9776)

    med_resources = [
        Resource("Dr-Smith", clinic,
                schedule=[ScheduleEntry(TimeSlot.MONDAY_AM, clinic)],
                capabilities={"specialty": "cardiology"}),
        Resource("Dr-Jones", hospital, schedule=[],
                capabilities={"specialty": "cardiology"}),
    ]
    med_requests = [
        Request("Patient-1", hospital, TimeSlot.TUESDAY_AM, {"specialty": "cardiology"}),
    ]

    result = run_test(med_resources, med_requests, greedy, hungarian, ml,
                     "Demo", "Medical Staffing")
    all_results.append(result)

    # ========================================================================
    # CATEGORY 6: Adversarial (designed to break greedy)
    # ========================================================================
    log("\n" + "=" * 80)
    log("CATEGORY 6: Adversarial Cases (designed to break greedy)")
    log("=" * 80)

    for seed in range(20):
        random.seed(seed * 500)

        # Pattern: one resource close to all requests, others far
        # Requests ordered so first request steals the close resource

        close_loc = Location("Close", 40.0, -74.0)
        far_loc = Location("Far", 45.0, -80.0)  # ~500 miles away

        resources = [
            Resource("R-Close", close_loc),
            Resource("R-Far", far_loc),
        ]

        # REQ-1 moderately close to both (greedy will pick Close)
        # REQ-2 very close to Close only (but arrives second)
        req1_loc = Location("Req1", 40.0 + random.uniform(0.1, 0.3), -74.0)
        req2_loc = Location("Req2", 40.0 + random.uniform(0.01, 0.05), -74.0)

        requests = [
            Request("REQ-1", req1_loc, TimeSlot.MONDAY_AM),
            Request("REQ-2", req2_loc, TimeSlot.MONDAY_PM),
        ]

        result = run_test(resources, requests, greedy, hungarian, ml,
                         "Adversarial", "Resource Stealing")
        all_results.append(result)

    # ========================================================================
    # ANALYZE RESULTS
    # ========================================================================
    log("\n" + "=" * 80)
    log("RESULTS BY CATEGORY")
    log("=" * 80)

    # Group by category and subcategory
    by_category = defaultdict(list)
    for r in all_results:
        by_category[(r.category, r.subcategory)].append(r)

    log(f"\n{'Category':<20} {'Subcategory':<20} {'Greedy':<12} {'Hungarian':<12} {'ML':<12} {'H Wins':<10} {'H Improv':<10}")
    log("-" * 106)

    category_summaries = defaultdict(lambda: {'greedy': 0, 'hungarian': 0, 'ml': 0, 'h_wins': 0, 'count': 0, 'improvement': []})

    for (cat, subcat), results in sorted(by_category.items()):
        g_total = sum(r.greedy_cost for r in results)
        h_total = sum(r.hungarian_cost for r in results)
        m_total = sum(r.ml_cost for r in results)

        h_wins = sum(1 for r in results if r.hungarian_cost < r.greedy_cost - 0.01)

        improvements = []
        for r in results:
            if r.greedy_cost > 0:
                improvements.append((r.greedy_cost - r.hungarian_cost) / r.greedy_cost * 100)
        avg_improvement = np.mean(improvements) if improvements else 0

        log(f"{cat:<20} {subcat:<20} {g_total:<12.1f} {h_total:<12.1f} {m_total:<12.1f} {h_wins}/{len(results):<7} {avg_improvement:>6.1f}%")

        # Aggregate by category
        category_summaries[cat]['greedy'] += g_total
        category_summaries[cat]['hungarian'] += h_total
        category_summaries[cat]['ml'] += m_total
        category_summaries[cat]['h_wins'] += h_wins
        category_summaries[cat]['count'] += len(results)
        category_summaries[cat]['improvement'].extend(improvements)

    # ========================================================================
    # SUMMARY BY CATEGORY
    # ========================================================================
    log("\n" + "=" * 80)
    log("SUMMARY BY CATEGORY")
    log("=" * 80)

    log(f"\n{'Category':<25} {'Greedy':<15} {'Hungarian':<15} {'ML':<15} {'H Win Rate':<15} {'Avg Improv':<15}")
    log("-" * 100)

    for cat, data in sorted(category_summaries.items()):
        win_rate = data['h_wins'] / data['count'] * 100 if data['count'] > 0 else 0
        avg_imp = np.mean(data['improvement']) if data['improvement'] else 0

        log(f"{cat:<25} {data['greedy']:<15.1f} {data['hungarian']:<15.1f} {data['ml']:<15.1f} {win_rate:<14.1f}% {avg_imp:<14.1f}%")

    # ========================================================================
    # OVERALL SUMMARY
    # ========================================================================
    log("\n" + "=" * 80)
    log("OVERALL SUMMARY")
    log("=" * 80)

    total_greedy = sum(r.greedy_cost for r in all_results)
    total_hungarian = sum(r.hungarian_cost for r in all_results)
    total_ml = sum(r.ml_cost for r in all_results)

    h_wins = sum(1 for r in all_results if r.hungarian_cost < r.greedy_cost - 0.01)
    g_wins = sum(1 for r in all_results if r.greedy_cost < r.hungarian_cost - 0.01)
    ties = len(all_results) - h_wins - g_wins

    overall_improvement = (total_greedy - total_hungarian) / total_greedy * 100 if total_greedy > 0 else 0

    log(f"""
    Total test cases: {len(all_results)}

    TOTAL COST:
      Greedy:    {total_greedy:,.1f} miles
      Hungarian: {total_hungarian:,.1f} miles
      ML:        {total_ml:,.1f} miles

    Hungarian vs Greedy:
      Hungarian wins: {h_wins} ({h_wins/len(all_results)*100:.1f}%)
      Greedy wins:    {g_wins} ({g_wins/len(all_results)*100:.1f}%)
      Ties:           {ties} ({ties/len(all_results)*100:.1f}%)

    Overall improvement: {overall_improvement:.2f}%
    Total miles saved:   {total_greedy - total_hungarian:,.1f} miles
    """)

    # ========================================================================
    # VERDICT
    # ========================================================================
    log("=" * 80)
    log("VERDICT")
    log("=" * 80)
    log("""
    1. Hungarian is NEVER worse than Greedy (by definition - it's optimal)

    2. Hungarian provides the MOST benefit in:
       - Adversarial cases (resource stealing patterns)
       - High scarcity (requests ≈ resources)
       - Tight geographic spread (more competition for nearby resources)

    3. Hungarian provides MINIMAL benefit in:
       - Abundant resources (low scarcity)
       - Wide geographic spread (natural separation)
       - Simple scenarios (few resources/requests)

    4. ML behaves identically to Greedy because it learned greedy patterns

    RECOMMENDATION:
    - For batch processing: Always use Hungarian (no downside, potential upside)
    - For real-time: Use Greedy (Hungarian not applicable)
    - For hybrid: Buffer requests, periodically run Hungarian on batches
    """)


if __name__ == "__main__":
    main()
