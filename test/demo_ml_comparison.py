"""
Demo Comparison: Rule-Based vs ML-Based Allocator

Runs the same demo.py scenarios with both allocators for comparison.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot,
    ResourceAllocator
)
from ml_allocator import MLResourceAllocator


def print_separator():
    print("\n" + "="*80 + "\n")


def compare_assignment(rule_result, ml_result, scenario_name):
    """Print side-by-side comparison"""
    print(f"\n{'Rule-Based':<40} | {'ML-Based':<40}")
    print("-" * 85)

    rule_id = rule_result.resource_id if rule_result else "None"
    ml_id = ml_result.resource_id if ml_result else "None"

    print(f"Selected: {rule_id:<30} | Selected: {ml_id:<30}")

    if rule_result:
        print(f"Score: {rule_result.total_score:<32.2f} | Score: {ml_result.total_score if ml_result else 'N/A':<32.3f}")
        print(f"Reasoning: {rule_result.reasoning[:28]:<30} | Reasoning: {ml_result.reasoning[:28] if ml_result else 'N/A':<30}")

    match = rule_id == ml_id
    print(f"\n>>> MATCH: {'YES' if match else 'NO'}")
    return match


def demo_truck_scenario(rule_allocator, ml_allocator):
    """Original truck routing scenario"""
    print("SCENARIO 1: TRUCK ROUTING")
    print("-" * 40)
    print("Truck A: San Jose -> Gilroy (Wed-Thu)")
    print("Truck B: In Modesto (Wed PM)")
    print("Request: Need truck Friday AM in Modesto")

    san_jose = Location("San Jose", 37.3382, -121.8863)
    gilroy = Location("Gilroy", 37.0058, -121.5683)
    modesto = Location("Modesto", 37.6391, -120.9969)

    truck_a = Resource(
        resource_id="Truck-A",
        current_location=san_jose,
        schedule=[
            ScheduleEntry(TimeSlot.WEDNESDAY_AM, san_jose),
            ScheduleEntry(TimeSlot.WEDNESDAY_PM, gilroy),
            ScheduleEntry(TimeSlot.THURSDAY_AM, gilroy),
        ],
        capabilities={"type": "cargo", "capacity": "26ft"}
    )

    truck_b = Resource(
        resource_id="Truck-B",
        current_location=modesto,
        schedule=[
            ScheduleEntry(TimeSlot.WEDNESDAY_PM, modesto),
        ],
        capabilities={"type": "cargo", "capacity": "26ft"}
    )

    request = Request(
        request_id="REQ-001",
        location=modesto,
        time_slot=TimeSlot.FRIDAY_AM,
        requirements={"type": "cargo"}
    )

    rule_result = rule_allocator.assign_resource(request, [truck_a, truck_b])
    ml_result = ml_allocator.assign_resource(request, [truck_a, truck_b])

    return compare_assignment(rule_result, ml_result, "Truck Routing")


def demo_medical_staffing(rule_allocator, ml_allocator):
    """Medical staffing scenario"""
    print("SCENARIO 2: MEDICAL STAFFING")
    print("-" * 40)
    print("Dr. Smith: At Clinic A (Mon AM/PM scheduled)")
    print("Dr. Jones: At Hospital (no schedule)")
    print("Request: Cardiologist needed Tue AM at Hospital")

    clinic_a = Location("Clinic A", 40.7128, -74.0060)
    hospital = Location("Hospital", 40.7614, -73.9776)

    dr_smith = Resource(
        resource_id="Dr-Smith",
        current_location=clinic_a,
        schedule=[
            ScheduleEntry(TimeSlot.MONDAY_AM, clinic_a),
            ScheduleEntry(TimeSlot.MONDAY_PM, clinic_a),
        ],
        capabilities={"specialty": "cardiology", "languages": ["en", "es"]}
    )

    dr_jones = Resource(
        resource_id="Dr-Jones",
        current_location=hospital,
        schedule=[],
        capabilities={"specialty": "cardiology", "languages": ["en"]}
    )

    patient_request = Request(
        request_id="PATIENT-001",
        location=hospital,
        time_slot=TimeSlot.TUESDAY_AM,
        requirements={"specialty": "cardiology"}
    )

    rule_result = rule_allocator.assign_resource(patient_request, [dr_smith, dr_jones])
    ml_result = ml_allocator.assign_resource(patient_request, [dr_smith, dr_jones])

    return compare_assignment(rule_result, ml_result, "Medical Staffing")


def demo_equipment_rental(rule_allocator, ml_allocator):
    """Equipment rental scenario"""
    print("SCENARIO 3: EQUIPMENT RENTAL")
    print("-" * 40)
    print("Crane-1: At Site 1 (Mon/Tue scheduled)")
    print("Crane-2: At Warehouse (no schedule)")
    print("Request: Heavy equipment Wed AM at Site 2")

    site_1 = Location("Construction Site 1", 34.0522, -118.2437)
    site_2 = Location("Construction Site 2", 34.0407, -118.2468)
    warehouse = Location("Warehouse", 34.0194, -118.4912)

    crane_1 = Resource(
        resource_id="Crane-1",
        current_location=site_1,
        schedule=[
            ScheduleEntry(TimeSlot.MONDAY_AM, site_1),
            ScheduleEntry(TimeSlot.TUESDAY_AM, site_1),
        ],
        capabilities={"category": "heavy_equipment", "max_lift": 50}
    )

    crane_2 = Resource(
        resource_id="Crane-2",
        current_location=warehouse,
        schedule=[],
        capabilities={"category": "heavy_equipment", "max_lift": 50}
    )

    equipment_request = Request(
        request_id="EQUIP-001",
        location=site_2,
        time_slot=TimeSlot.WEDNESDAY_AM,
        requirements={"category": "heavy_equipment"}
    )

    rule_result = rule_allocator.assign_resource(equipment_request, [crane_1, crane_2])
    ml_result = ml_allocator.assign_resource(equipment_request, [crane_1, crane_2])

    return compare_assignment(rule_result, ml_result, "Equipment Rental")


def demo_batch_requests(rule_allocator, ml_allocator):
    """Batch processing scenario"""
    print("SCENARIO 4: BATCH PROCESSING")
    print("-" * 40)
    print("3 Technicians in San Francisco")
    print("3 Service requests: SF, Oakland, Berkeley")

    locations = {
        "SF": Location("San Francisco", 37.7749, -122.4194),
        "Oakland": Location("Oakland", 37.8044, -122.2712),
        "Berkeley": Location("Berkeley", 37.8715, -122.2730),
    }

    resources = [
        Resource(
            resource_id=f"Tech-{i}",
            current_location=locations["SF"],
            schedule=[],
            capabilities={"role": "technician", "certification": "A+"}
        )
        for i in range(1, 4)
    ]

    requests = [
        Request(
            request_id=f"SERVICE-{i}",
            location=locations[loc],
            time_slot=TimeSlot.FRIDAY_AM,
            requirements={"role": "technician"}
        )
        for i, loc in enumerate(["SF", "Oakland", "Berkeley"], 1)
    ]

    rule_results = rule_allocator.batch_assign(requests, resources)
    ml_results = ml_allocator.batch_assign(requests, resources)

    print(f"\n{'Rule-Based':<40} | {'ML-Based':<40}")
    print("-" * 85)

    matches = 0
    for req, rule_r, ml_r in zip(requests, rule_results, ml_results):
        rule_id = rule_r.resource_id if rule_r else "None"
        ml_id = ml_r.resource_id if ml_r else "None"
        match = rule_id == ml_id
        if match:
            matches += 1
        print(f"{req.request_id} @ {req.location.name}: {rule_id:<15} | {req.request_id} @ {req.location.name}: {ml_id:<15}")

    print(f"\n>>> BATCH MATCH: {matches}/3")
    return matches == 3


def main():
    print("\n")
    print("=" * 80)
    print(" " * 15 + "RULE-BASED vs ML-BASED ALLOCATOR COMPARISON")
    print("=" * 80)

    # Initialize allocators
    print("\nInitializing allocators...")
    rule_allocator = ResourceAllocator()

    print("Training ML model (improved features, more data)...")
    ml_allocator = MLResourceAllocator(hidden_dim=64)
    ml_allocator.train(num_samples=8000, epochs=150, verbose=False)
    print("ML model trained!\n")

    print_separator()

    # Run all scenarios
    results = []

    results.append(("Truck Routing", demo_truck_scenario(rule_allocator, ml_allocator)))
    print_separator()

    results.append(("Medical Staffing", demo_medical_staffing(rule_allocator, ml_allocator)))
    print_separator()

    results.append(("Equipment Rental", demo_equipment_rental(rule_allocator, ml_allocator)))
    print_separator()

    results.append(("Batch Processing", demo_batch_requests(rule_allocator, ml_allocator)))

    # Summary
    print("\n" + "=" * 80)
    print(" " * 30 + "SUMMARY")
    print("=" * 80)
    print(f"\n{'Scenario':<30} | {'Match':<10}")
    print("-" * 45)

    total_matches = 0
    for scenario, matched in results:
        status = "YES" if matched else "NO"
        print(f"{scenario:<30} | {status:<10}")
        if matched:
            total_matches += 1

    print("-" * 45)
    print(f"{'TOTAL':<30} | {total_matches}/{len(results)}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
