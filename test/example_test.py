"""
Example Test Cases

Shows how to test the Resource Allocation Engine.
Can be run with pytest or as standalone script.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot,
    ResourceAllocator, AvailabilityConstraint, ProximityConstraint
)


def test_basic_assignment():
    """Test basic resource assignment"""
    loc = Location("Test Location", 40.7128, -74.0060)

    resource = Resource(
        resource_id="R1",
        current_location=loc,
        capabilities={"type": "test"}
    )

    request = Request(
        request_id="REQ1",
        location=loc,
        time_slot=TimeSlot.MONDAY_AM,
        requirements={"type": "test"}
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [resource])

    assert assignment is not None
    assert assignment.resource_id == "R1"
    assert assignment.request_id == "REQ1"
    print("✓ test_basic_assignment passed")


def test_availability_constraint():
    """Test that unavailable resources are filtered out"""
    loc = Location("Test Location", 40.7128, -74.0060)

    resource = Resource(
        resource_id="R1",
        current_location=loc,
        schedule=[
            ScheduleEntry(TimeSlot.MONDAY_AM, loc)
        ]
    )

    request = Request(
        request_id="REQ1",
        location=loc,
        time_slot=TimeSlot.MONDAY_AM
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [resource])

    assert assignment is None
    print("✓ test_availability_constraint passed")


def test_proximity_preference():
    """Test that closer resources are preferred"""
    loc_request = Location("Request Location", 40.7128, -74.0060)
    loc_near = Location("Near Location", 40.7200, -74.0100)
    loc_far = Location("Far Location", 41.0000, -75.0000)

    resource_near = Resource(
        resource_id="R_Near",
        current_location=loc_near
    )

    resource_far = Resource(
        resource_id="R_Far",
        current_location=loc_far
    )

    request = Request(
        request_id="REQ1",
        location=loc_request,
        time_slot=TimeSlot.MONDAY_AM
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [resource_near, resource_far])

    assert assignment.resource_id == "R_Near"
    print("✓ test_proximity_preference passed")


def test_capability_matching():
    """Test that capability requirements are enforced"""
    loc = Location("Test Location", 40.7128, -74.0060)

    resource_match = Resource(
        resource_id="R_Match",
        current_location=loc,
        capabilities={"specialty": "cardiology"}
    )

    resource_no_match = Resource(
        resource_id="R_NoMatch",
        current_location=loc,
        capabilities={"specialty": "dermatology"}
    )

    request = Request(
        request_id="REQ1",
        location=loc,
        time_slot=TimeSlot.MONDAY_AM,
        requirements={"specialty": "cardiology"}
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [resource_no_match, resource_match])

    assert assignment.resource_id == "R_Match"
    print("✓ test_capability_matching passed")


def test_batch_assignment():
    """Test batch processing of multiple requests"""
    loc = Location("Test Location", 40.7128, -74.0060)

    resources = [
        Resource(f"R{i}", loc) for i in range(3)
    ]

    requests = [
        Request(f"REQ{i}", loc, TimeSlot.MONDAY_AM)
        for i in range(3)
    ]

    allocator = ResourceAllocator()
    assignments = allocator.batch_assign(requests, resources)

    assert len(assignments) == 3
    assert all(a is not None for a in assignments)
    print("✓ test_batch_assignment passed")


def test_no_valid_resource():
    """Test handling when no valid resource exists"""
    loc1 = Location("Location 1", 40.7128, -74.0060)
    loc2 = Location("Location 2", 50.0000, -80.0000)

    resource = Resource(
        resource_id="R1",
        current_location=loc1
    )

    request = Request(
        request_id="REQ1",
        location=loc2,
        time_slot=TimeSlot.MONDAY_AM
    )

    allocator = ResourceAllocator(constraints=[
        AvailabilityConstraint(),
        ProximityConstraint(max_distance=100)
    ])

    assignment = allocator.assign_resource(request, [resource])

    assert assignment is None
    print("✓ test_no_valid_resource passed")


def test_alternatives_returned():
    """Test that alternative options are returned"""
    loc = Location("Test Location", 40.7128, -74.0060)

    resources = [
        Resource(f"R{i}", loc) for i in range(5)
    ]

    request = Request(
        request_id="REQ1",
        location=loc,
        time_slot=TimeSlot.MONDAY_AM
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, resources, top_n_alternatives=3)

    assert len(assignment.alternatives) > 0
    assert len(assignment.alternatives) <= 3
    print("✓ test_alternatives_returned passed")


def run_all_tests():
    """Run all tests"""
    print("Running Resource Allocation Engine Tests\n")
    print("=" * 60)

    tests = [
        test_basic_assignment,
        test_availability_constraint,
        test_proximity_preference,
        test_capability_matching,
        test_batch_assignment,
        test_no_valid_resource,
        test_alternatives_returned
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__} failed: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} error: {e}")
            failed += 1

    print("=" * 60)
    print(f"\nResults: {passed} passed, {failed} failed")

    if failed == 0:
        print("All tests passed!")
    else:
        print(f"{failed} test(s) failed")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
