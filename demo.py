"""
Demo: Resource Allocation Engine

Demonstrates the system with a truck routing scenario.
Shows how the same engine can be used for different industries.
"""

from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot,
    ResourceAllocator, AvailabilityConstraint, ProximityConstraint,
    CapabilityMatchConstraint, UtilizationConstraint
)


def print_separator():
    print("\n" + "="*80 + "\n")


def demo_truck_scenario():
    """
    Original scenario from user:
    - Truck A has stops in San Jose and Gilroy
    - Truck B is in Modesto on Wednesday
    - Customer needs truck on Friday in Modesto
    - System should assign Truck B (already nearby, no disruption)
    """
    print("🚚 TRUCK ROUTING SCENARIO")
    print_separator()

    # Define locations
    san_jose = Location("San Jose", 37.3382, -121.8863)
    gilroy = Location("Gilroy", 37.0058, -121.5683)
    modesto = Location("Modesto", 37.6391, -120.9969)

    # Create resources (trucks)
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

    # Create request
    request = Request(
        request_id="REQ-001",
        location=modesto,
        time_slot=TimeSlot.FRIDAY_AM,
        requirements={"type": "cargo"}
    )

    print("📍 RESOURCES:")
    print(f"  {truck_a.resource_id}:")
    print(f"    Current: {truck_a.current_location.name}")
    print(f"    Schedule: San Jose (Wed AM) → Gilroy (Wed PM, Thu AM)")
    print(f"  {truck_b.resource_id}:")
    print(f"    Current: {truck_b.current_location.name}")
    print(f"    Schedule: Modesto (Wed PM)")

    print("\n📋 REQUEST:")
    print(f"  ID: {request.request_id}")
    print(f"  Location: {request.location.name}")
    print(f"  Time: {request.time_slot.value}")
    print(f"  Requirements: {request.requirements}")

    # Run allocator
    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [truck_a, truck_b])

    print_separator()
    print("✅ ASSIGNMENT RESULT:")
    if assignment:
        print(f"  Selected: {assignment.resource_id}")
        print(f"  Score: {assignment.total_score:.2f}")
        print(f"  Reasoning: {assignment.reasoning}")
        print(f"\n  Score Breakdown:")
        for reason, score in assignment.score_breakdown.items():
            print(f"    - {reason}: {score:.2f}")

        if assignment.alternatives:
            print(f"\n  Alternative Options:")
            for alt_id, alt_score in assignment.alternatives:
                print(f"    - {alt_id}: {alt_score:.2f}")
    else:
        print("  No valid resource found")


def demo_multi_industry():
    """
    Show the same engine with different resource types:
    - Medical staffing
    - Equipment rental
    """
    print("\n\n🏥 MULTI-INDUSTRY DEMONSTRATION")
    print_separator()

    # Medical Staffing Example
    print("SCENARIO 1: Medical Staffing")
    print("-" * 40)

    clinic_a = Location("Clinic A", 40.7128, -74.0060)
    clinic_b = Location("Clinic B", 40.7589, -73.9851)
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

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(patient_request, [dr_smith, dr_jones])

    print(f"Request: Cardiologist needed at {patient_request.location.name}")
    print(f"Result: {assignment.resource_id if assignment else 'None'}")
    if assignment:
        print(f"Reasoning: {assignment.reasoning}")

    print("\n" + "-" * 40)
    print("SCENARIO 2: Equipment Rental")
    print("-" * 40)

    # Equipment Rental Example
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

    assignment = allocator.assign_resource(equipment_request, [crane_1, crane_2])

    print(f"Request: Heavy equipment at {equipment_request.location.name}")
    print(f"Result: {assignment.resource_id if assignment else 'None'}")
    if assignment:
        print(f"Reasoning: {assignment.reasoning}")


def demo_batch_requests():
    """
    Show batch processing of multiple requests.
    """
    print("\n\n📊 BATCH REQUEST PROCESSING")
    print_separator()

    # Create locations
    locations = {
        "SF": Location("San Francisco", 37.7749, -122.4194),
        "Oakland": Location("Oakland", 37.8044, -122.2712),
        "Berkeley": Location("Berkeley", 37.8715, -122.2730),
    }

    # Create resources
    resources = [
        Resource(
            resource_id=f"Tech-{i}",
            current_location=locations["SF"],
            schedule=[],
            capabilities={"role": "technician", "certification": "A+"}
        )
        for i in range(1, 4)
    ]

    # Create multiple requests
    requests = [
        Request(
            request_id=f"SERVICE-{i}",
            location=locations[loc],
            time_slot=TimeSlot.FRIDAY_AM,
            requirements={"role": "technician"}
        )
        for i, loc in enumerate(["SF", "Oakland", "Berkeley"], 1)
    ]

    allocator = ResourceAllocator()
    assignments = allocator.batch_assign(requests, resources)

    print("Processing 3 service requests with 3 available technicians:\n")
    for req, assignment in zip(requests, assignments):
        if assignment:
            print(f"{req.request_id} @ {req.location.name}")
            print(f"  → Assigned to: {assignment.resource_id}")
            print(f"  → Score: {assignment.total_score:.2f}\n")


def main():
    """Run all demos"""
    print("\n")
    print("+" + "="*78 + "+")
    print("|" + " "*20 + "RESOURCE ALLOCATION ENGINE" + " "*32 + "|")
    print("|" + " "*15 + "Scalable Assignment System Demo" + " "*31 + "|")
    print("+" + "="*78 + "+")

    demo_truck_scenario()
    demo_multi_industry()
    demo_batch_requests()

    print("\n\n" + "="*80)
    print("🎯 KEY TAKEAWAYS:")
    print("="*80)
    print("""
1. ABSTRACTION: Same engine works for trucks, doctors, equipment
2. SCALABILITY: Add resources → loop scales; Add constraints → plug in
3. EXPLAINABILITY: Every decision includes reasoning
4. LOCAL OPTIMIZATION: Fast decisions without NP-hard complexity
5. INDUSTRY PORTABILITY: Change capabilities/constraints per domain
    """)


if __name__ == "__main__":
    main()
