"""
Industry Configuration Examples

Shows how to configure the Resource Allocation Engine for different industries
by customizing constraints and their weights.
"""

from resource_allocator import (
    ResourceAllocator,
    AvailabilityConstraint,
    ProximityConstraint,
    CapabilityMatchConstraint,
    UtilizationConstraint,
    Constraint,
    Resource,
    Request,
    ConstraintResult
)
from typing import List


class PriorityConstraint(Constraint):
    """Example custom constraint: Prefer high-priority resources"""

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        priority = resource.capabilities.get("priority", 1)

        # Lower priority number = higher priority = lower penalty
        penalty = priority * self.weight

        return ConstraintResult(
            is_valid=True,
            penalty_score=penalty,
            reason=f"Priority level: {priority}"
        )


class CostConstraint(Constraint):
    """Example custom constraint: Factor in hourly cost"""

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        cost_per_hour = resource.capabilities.get("cost_per_hour", 0)

        penalty = cost_per_hour * self.weight

        return ConstraintResult(
            is_valid=True,
            penalty_score=penalty,
            reason=f"Cost: ${cost_per_hour}/hr"
        )


class IndustryConfigs:
    """Pre-configured constraint sets for different industries"""

    @staticmethod
    def logistics() -> List[Constraint]:
        """
        Logistics / Trucking Configuration
        Priority: Availability > Distance > Utilization
        """
        return [
            AvailabilityConstraint(),
            ProximityConstraint(weight=1.0),  # High weight on distance
            UtilizationConstraint(weight=0.3),  # Low weight on utilization
        ]

    @staticmethod
    def healthcare() -> List[Constraint]:
        """
        Healthcare / Medical Staffing Configuration
        Priority: Capability Match > Availability > Proximity
        """
        return [
            CapabilityMatchConstraint(),  # Must match specialty
            AvailabilityConstraint(),
            ProximityConstraint(weight=0.5),  # Lower weight - doctors can travel
            UtilizationConstraint(weight=0.8),  # Balance workload important
        ]

    @staticmethod
    def equipment_rental() -> List[Constraint]:
        """
        Equipment Rental Configuration
        Priority: Availability > Capability > Utilization > Distance
        """
        return [
            AvailabilityConstraint(),
            CapabilityMatchConstraint(),
            UtilizationConstraint(weight=1.0),  # Maximize utilization
            ProximityConstraint(weight=0.5, max_distance=50),  # Soft distance limit
        ]

    @staticmethod
    def field_service() -> List[Constraint]:
        """
        Field Service / Technician Dispatch Configuration
        Priority: Availability > Skills Match > Distance > Priority
        """
        return [
            AvailabilityConstraint(),
            CapabilityMatchConstraint(),
            ProximityConstraint(weight=1.5),  # High weight - minimize travel time
            PriorityConstraint(weight=0.5),  # Consider technician priority/seniority
        ]

    @staticmethod
    def cost_optimized() -> List[Constraint]:
        """
        Cost-Optimized Configuration
        Priority: Availability > Cost > Distance > Utilization
        """
        return [
            AvailabilityConstraint(),
            CostConstraint(weight=2.0),  # Heavily weight cost
            ProximityConstraint(weight=0.8),
            UtilizationConstraint(weight=0.5),
        ]

    @staticmethod
    def emergency_response() -> List[Constraint]:
        """
        Emergency Response Configuration
        Priority: Availability > Distance (heavily weighted)
        """
        return [
            AvailabilityConstraint(),
            ProximityConstraint(weight=5.0),  # Extreme weight on proximity
            # Note: No utilization constraint - just get there fast
        ]


def create_allocator_for_industry(industry: str) -> ResourceAllocator:
    """
    Factory function to create configured allocator for specific industry.

    Args:
        industry: One of 'logistics', 'healthcare', 'equipment_rental',
                  'field_service', 'cost_optimized', 'emergency_response'

    Returns:
        ResourceAllocator configured for that industry
    """
    config_map = {
        'logistics': IndustryConfigs.logistics,
        'healthcare': IndustryConfigs.healthcare,
        'equipment_rental': IndustryConfigs.equipment_rental,
        'field_service': IndustryConfigs.field_service,
        'cost_optimized': IndustryConfigs.cost_optimized,
        'emergency_response': IndustryConfigs.emergency_response,
    }

    if industry not in config_map:
        raise ValueError(f"Unknown industry: {industry}. Choose from {list(config_map.keys())}")

    return ResourceAllocator(constraints=config_map[industry]())


def demo_industry_comparison():
    """
    Show how the same request gets different results with different industry configs.
    """
    from resource_allocator import Location, TimeSlot

    # Same request and resources
    location_a = Location("Location A", 37.7749, -122.4194)
    location_b = Location("Location B", 37.8044, -122.2712)

    resource_1 = Resource(
        resource_id="Resource-1",
        current_location=location_a,
        schedule=[],
        capabilities={"cost_per_hour": 100, "priority": 1}
    )

    resource_2 = Resource(
        resource_id="Resource-2",
        current_location=location_b,
        schedule=[],
        capabilities={"cost_per_hour": 50, "priority": 2}
    )

    request = Request(
        request_id="REQ-001",
        location=location_a,
        time_slot=TimeSlot.MONDAY_AM,
        requirements={}
    )

    print("🔄 INDUSTRY CONFIGURATION COMPARISON")
    print("=" * 60)
    print(f"Request: {request.location.name}")
    print(f"Resource 1: At {location_a.name}, $100/hr, Priority 1")
    print(f"Resource 2: At {location_b.name}, $50/hr, Priority 2")
    print("=" * 60)

    industries = ['logistics', 'cost_optimized', 'emergency_response']

    for industry in industries:
        allocator = create_allocator_for_industry(industry)
        assignment = allocator.assign_resource(request, [resource_1, resource_2])

        print(f"\n{industry.upper().replace('_', ' ')}:")
        if assignment:
            print(f"  Selected: {assignment.resource_id}")
            print(f"  Score: {assignment.total_score:.2f}")
            print(f"  Reasoning: {assignment.reasoning}")
        else:
            print("  No valid assignment")


if __name__ == "__main__":
    demo_industry_comparison()

    print("\n\n📚 USAGE EXAMPLE:")
    print("=" * 60)
    print("""
# Quick industry setup:
allocator = create_allocator_for_industry('healthcare')
assignment = allocator.assign_resource(request, resources)

# Custom configuration:
allocator = ResourceAllocator(constraints=[
    AvailabilityConstraint(),
    ProximityConstraint(weight=2.0),
    CustomConstraint(weight=0.5)
])
    """)
