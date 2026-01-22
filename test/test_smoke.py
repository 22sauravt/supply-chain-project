from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot,
    ResourceAllocator
)


def test_smoke_assigns_nearest_available_resource():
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
        capabilities={"type": "cargo"}
    )

    truck_b = Resource(
        resource_id="Truck-B",
        current_location=modesto,
        schedule=[
            ScheduleEntry(TimeSlot.WEDNESDAY_PM, modesto),
        ],
        capabilities={"type": "cargo"}
    )

    request = Request(
        request_id="REQ-001",
        location=modesto,
        time_slot=TimeSlot.FRIDAY_AM,
        requirements={"type": "cargo"}
    )

    allocator = ResourceAllocator()
    assignment = allocator.assign_resource(request, [truck_a, truck_b])

    assert assignment is not None
    assert assignment.resource_id == "Truck-B"
