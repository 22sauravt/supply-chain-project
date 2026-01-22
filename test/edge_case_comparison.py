#!/usr/bin/env python3
"""
Edge Cases: Where Greedy Fails

These scenarios demonstrate when the Hungarian algorithm outperforms greedy.
Results show concrete miles saved.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.optimize import linear_sum_assignment
from resource_allocator import Resource, Request, Location, TimeSlot

def log(msg=""):
    print(msg)
    sys.stdout.flush()

def run_comparison(name, description, resources, requests):
    """Run greedy vs hungarian and return results"""

    # GREEDY
    g_cost, used, g_assign = 0, set(), []
    for req in requests:
        best, best_c = None, float('inf')
        for res in resources:
            if res.resource_id not in used:
                c = res.current_location.distance_to(req.location)
                if c < best_c:
                    best_c, best = c, res
        if best:
            g_cost += best_c
            g_assign.append((req.request_id, best.resource_id))
            used.add(best.resource_id)

    # HUNGARIAN
    cost_matrix = np.array([
        [res.current_location.distance_to(req.location) for res in resources]
        for req in requests
    ])
    row, col = linear_sum_assignment(cost_matrix)
    h_cost = cost_matrix[row, col].sum()
    h_assign = [(requests[i].request_id, resources[j].resource_id) for i, j in zip(row, col)]

    saved = g_cost - h_cost
    pct = (saved / g_cost * 100) if g_cost > 0 else 0

    return {
        'name': name,
        'description': description,
        'greedy_cost': g_cost,
        'hungarian_cost': h_cost,
        'greedy_assign': g_assign,
        'hungarian_assign': h_assign,
        'miles_saved': saved,
        'percent_saved': pct
    }

def print_result(r):
    log(f"\n{'='*70}")
    log(f"CASE: {r['name']}")
    log(f"{'='*70}")
    log(f"\n{r['description']}\n")

    log(f"GREEDY assigns:")
    for req, res in r['greedy_assign']:
        log(f"  {req} → {res}")
    log(f"  Total: {r['greedy_cost']:.1f} miles")

    log(f"\nHUNGARIAN assigns:")
    for req, res in r['hungarian_assign']:
        log(f"  {req} → {res}")
    log(f"  Total: {r['hungarian_cost']:.1f} miles")

    if r['miles_saved'] > 0.1:
        log(f"\n>>> HUNGARIAN SAVES {r['miles_saved']:.1f} MILES ({r['percent_saved']:.1f}% better)")
    else:
        log(f"\n>>> TIE (same result)")

def main():
    log("="*70)
    log("EDGE CASES: WHERE GREEDY FAILS")
    log("="*70)
    log("\nThese scenarios show concrete examples where greedy")
    log("makes suboptimal choices and Hungarian finds better solutions.")

    results = []

    # =========================================================
    # CASE 1: Resource Stealing
    # =========================================================
    truck_a = Location("TruckA", 40.0, -74.0)
    truck_b = Location("TruckB", 41.5, -74.0)  # 104 mi north
    req1 = Location("Req1", 40.07, -74.0)      # 5 mi from A
    req2 = Location("Req2", 40.015, -74.0)     # 1 mi from A

    results.append(run_comparison(
        "Resource Stealing",
        """Truck-A at origin, Truck-B 104 miles north.
REQ-1 is 5 miles from A, REQ-2 is 1 mile from A.
Greedy assigns Truck-A to REQ-1 first (locally optimal),
forcing REQ-2 to use the far truck.""",
        [Resource("Truck-A", truck_a), Resource("Truck-B", truck_b)],
        [Request("REQ-1", req1, TimeSlot.MONDAY_AM), Request("REQ-2", req2, TimeSlot.MONDAY_PM)]
    ))

    # =========================================================
    # CASE 2: Chain Reaction
    # =========================================================
    t1 = Location("T1", 40.0, -74.0)
    t2 = Location("T2", 40.5, -74.0)   # 35mi north
    t3 = Location("T3", 41.0, -74.0)   # 69mi north
    r1 = Location("R1", 40.1, -74.0)   # 7mi from T1
    r2 = Location("R2", 40.02, -74.0)  # 1.4mi from T1
    r3 = Location("R3", 40.48, -74.0)  # 1.4mi from T2

    results.append(run_comparison(
        "Chain Reaction",
        """3 trucks in a line (T1-T2-T3, each ~35mi apart).
3 requests: R1 near T1, R2 very close to T1, R3 near T2.
Greedy's first assignment cascades into bad choices.""",
        [Resource("T1", t1), Resource("T2", t2), Resource("T3", t3)],
        [Request("R1", r1, TimeSlot.MONDAY_AM), Request("R2", r2, TimeSlot.MONDAY_PM),
         Request("R3", r3, TimeSlot.TUESDAY_AM)]
    ))

    # =========================================================
    # CASE 3: Four-Way Scramble
    # =========================================================
    t1 = Location("T1", 40.0, -74.0)   # SW
    t2 = Location("T2", 40.0, -73.0)   # SE
    t3 = Location("T3", 41.0, -74.0)   # NW
    t4 = Location("T4", 41.0, -73.0)   # NE
    r1 = Location("R1", 40.1, -73.9)   # near T1
    r2 = Location("R2", 40.05, -73.95) # very near T1
    r3 = Location("R3", 40.9, -73.1)   # near T4
    r4 = Location("R4", 40.95, -73.05) # very near T4

    results.append(run_comparison(
        "Four-Way Scramble",
        """4 trucks at corners of a square (~69mi sides).
4 requests: 2 clustered near T1, 2 clustered near T4.
Greedy grabs nearby trucks first, leaving suboptimal pairings.""",
        [Resource("T1", t1), Resource("T2", t2), Resource("T3", t3), Resource("T4", t4)],
        [Request("R1", r1, TimeSlot.MONDAY_AM), Request("R2", r2, TimeSlot.MONDAY_PM),
         Request("R3", r3, TimeSlot.TUESDAY_AM), Request("R4", r4, TimeSlot.TUESDAY_PM)]
    ))

    # =========================================================
    # CASE 4: The Long Haul
    # =========================================================
    t1 = Location("NYC", 40.7128, -74.0060)
    t2 = Location("Chicago", 41.8781, -87.6298)
    r1 = Location("Newark", 40.7357, -74.1724)    # 8mi from NYC
    r2 = Location("JerseyCity", 40.7178, -74.0431) # 2mi from NYC

    results.append(run_comparison(
        "The Long Haul",
        """Truck in NYC, Truck in Chicago (790 miles apart).
REQ-1 in Newark (8mi from NYC), REQ-2 in Jersey City (2mi from NYC).
Both requests are near NYC, but greedy processes them in order.""",
        [Resource("NYC-Truck", t1), Resource("CHI-Truck", t2)],
        [Request("Newark-Job", r1, TimeSlot.MONDAY_AM), Request("JC-Job", r2, TimeSlot.MONDAY_PM)]
    ))

    # =========================================================
    # CASE 5: Medical Emergency
    # =========================================================
    hosp1 = Location("Downtown-Hospital", 40.7128, -74.0060)
    hosp2 = Location("Uptown-Hospital", 40.8000, -73.9500)
    doc1_loc = Location("Doc1-Clinic", 40.7200, -74.0000)  # near downtown
    doc2_loc = Location("Doc2-Clinic", 40.7900, -73.9600)  # near uptown

    patient1 = Location("Patient1", 40.7150, -74.0030)  # very close to downtown
    patient2 = Location("Patient2", 40.7300, -73.9900)  # between both

    results.append(run_comparison(
        "Medical Dispatch",
        """2 doctors: one near Downtown Hospital, one near Uptown.
Patient-1 very close to Downtown doc (0.3mi).
Patient-2 between both (slightly closer to Downtown).
Greedy sends Downtown doc to Patient-2 first, leaving Patient-1 with far doctor.""",
        [Resource("Dr-Downtown", doc1_loc), Resource("Dr-Uptown", doc2_loc)],
        [Request("Patient-2", patient2, TimeSlot.MONDAY_AM), Request("Patient-1", patient1, TimeSlot.MONDAY_PM)]
    ))

    # Print all results
    for r in results:
        print_result(r)

    # Summary
    log("\n" + "="*70)
    log("SUMMARY")
    log("="*70)

    total_greedy = sum(r['greedy_cost'] for r in results)
    total_hungarian = sum(r['hungarian_cost'] for r in results)
    total_saved = total_greedy - total_hungarian

    log(f"\n{'Case':<25} {'Greedy':<12} {'Hungarian':<12} {'Saved':<15}")
    log("-"*65)
    for r in results:
        saved_str = f"{r['miles_saved']:.1f}mi ({r['percent_saved']:.1f}%)" if r['miles_saved'] > 0.1 else "TIE"
        log(f"{r['name']:<25} {r['greedy_cost']:<12.1f} {r['hungarian_cost']:<12.1f} {saved_str:<15}")
    log("-"*65)
    log(f"{'TOTAL':<25} {total_greedy:<12.1f} {total_hungarian:<12.1f} {total_saved:.1f}mi ({total_saved/total_greedy*100:.1f}%)")

    log("\n" + "="*70)
    log("KEY INSIGHT")
    log("="*70)
    log(f"""
Greedy processes requests in order and always picks the closest
available resource. This seems logical but fails when:

1. An early request "steals" a resource needed more by a later request
2. Multiple requests compete for the same nearby resources
3. The optimal solution requires a "sacrifice" - giving one request
   a slightly worse option to free up the best option for another

Hungarian considers ALL requests at once and finds the globally
optimal assignment. In these 5 cases, it saved {total_saved:.1f} miles total.

In a fleet of 100 trucks making 1000 deliveries/day, this could mean
thousands of miles saved per day.
""")

if __name__ == "__main__":
    main()
