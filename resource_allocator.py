"""
Resource Allocation Engine

A scalable system for assigning mobile resources to requests based on
location, time, and pluggable constraints. Applicable across industries:
trucks, doctors, equipment, technicians, servers, etc.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import math


class TimeSlot(Enum):
    """Discrete time representation for simplicity"""
    MONDAY_AM = "MON_AM"
    MONDAY_PM = "MON_PM"
    TUESDAY_AM = "TUE_AM"
    TUESDAY_PM = "TUE_PM"
    WEDNESDAY_AM = "WED_AM"
    WEDNESDAY_PM = "WED_PM"
    THURSDAY_AM = "THU_AM"
    THURSDAY_PM = "THU_PM"
    FRIDAY_AM = "FRI_AM"
    FRIDAY_PM = "FRI_PM"
    SATURDAY_AM = "SAT_AM"
    SATURDAY_PM = "SAT_PM"
    SUNDAY_AM = "SUN_AM"
    SUNDAY_PM = "SUN_PM"


@dataclass
class Location:
    """Geographic location"""
    name: str
    latitude: float
    longitude: float

    def distance_to(self, other: 'Location') -> float:
        """Calculate distance using Haversine formula (in miles)"""
        R = 3959  # Earth radius in miles

        lat1, lon1 = math.radians(self.latitude), math.radians(self.longitude)
        lat2, lon2 = math.radians(other.latitude), math.radians(other.longitude)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.asin(math.sqrt(a))

        return R * c


@dataclass
class ScheduleEntry:
    """Single entry in a resource's schedule"""
    time_slot: TimeSlot
    location: Location


@dataclass
class Resource:
    """
    Mobile resource with schedule and capabilities.
    Industry-agnostic design.
    """
    resource_id: str
    current_location: Location
    schedule: List[ScheduleEntry] = field(default_factory=list)
    capabilities: Dict[str, Any] = field(default_factory=dict)
    status: str = "available"

    def get_location_at(self, time_slot: TimeSlot) -> Optional[Location]:
        """Get scheduled location at specific time"""
        for entry in self.schedule:
            if entry.time_slot == time_slot:
                return entry.location
        return None

    def is_available_at(self, time_slot: TimeSlot) -> bool:
        """Check if resource is available at time slot"""
        return self.get_location_at(time_slot) is None


@dataclass
class Request:
    """
    Demand for a resource at specific time and location.
    Industry-agnostic design.
    """
    request_id: str
    location: Location
    time_slot: TimeSlot
    requirements: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstraintResult:
    """Result from constraint evaluation"""
    is_valid: bool
    penalty_score: float
    reason: str


@dataclass
class Assignment:
    """
    Resource assignment with explanation.
    Includes reasoning for explainability.
    """
    request_id: str
    resource_id: str
    total_score: float
    constraint_results: List[ConstraintResult]
    score_breakdown: Dict[str, float]
    reasoning: str
    alternatives: List[Tuple[str, float]] = field(default_factory=list)


class Constraint:
    """Base class for all constraints"""

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        """
        Evaluate constraint for resource-request pair.
        Returns validation result and penalty score.
        """
        raise NotImplementedError


class AvailabilityConstraint(Constraint):
    """Hard constraint: Resource must be available at requested time"""

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        is_available = resource.is_available_at(request.time_slot)

        return ConstraintResult(
            is_valid=is_available,
            penalty_score=0.0 if is_available else float('inf'),
            reason=f"Available at {request.time_slot.value}" if is_available
                   else f"Already scheduled at {request.time_slot.value}"
        )


class ProximityConstraint(Constraint):
    """Soft constraint: Prefer resources closer to request location"""

    def __init__(self, weight: float = 1.0, max_distance: Optional[float] = None):
        super().__init__(weight)
        self.max_distance = max_distance

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        # Find where resource will be just before the request
        resource_location = self._get_prior_location(resource, request.time_slot)
        distance = resource_location.distance_to(request.location)

        # Hard limit check
        if self.max_distance and distance > self.max_distance:
            return ConstraintResult(
                is_valid=False,
                penalty_score=float('inf'),
                reason=f"Distance {distance:.1f} mi exceeds max {self.max_distance} mi"
            )

        # Soft penalty proportional to distance
        penalty = distance * self.weight

        return ConstraintResult(
            is_valid=True,
            penalty_score=penalty,
            reason=f"Distance: {distance:.1f} mi"
        )

    def _get_prior_location(self, resource: Resource, time_slot: TimeSlot) -> Location:
        """Get resource location just before the requested time slot"""
        # Simple: check most recent schedule entry before time_slot
        # For demo purposes, use current_location or last scheduled location
        if resource.schedule:
            # Find last scheduled location before time_slot
            time_values = [ts.value for ts in TimeSlot]
            request_idx = time_values.index(time_slot.value)

            for entry in reversed(resource.schedule):
                entry_idx = time_values.index(entry.time_slot.value)
                if entry_idx < request_idx:
                    return entry.location

        return resource.current_location


class CapabilityMatchConstraint(Constraint):
    """Hard constraint: Resource must have required capabilities"""

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        if not request.requirements:
            return ConstraintResult(
                is_valid=True,
                penalty_score=0.0,
                reason="No specific requirements"
            )

        missing = []
        for key, required_value in request.requirements.items():
            if key not in resource.capabilities:
                missing.append(key)
            elif resource.capabilities[key] != required_value:
                missing.append(f"{key}={required_value}")

        if missing:
            return ConstraintResult(
                is_valid=False,
                penalty_score=float('inf'),
                reason=f"Missing capabilities: {', '.join(missing)}"
            )

        return ConstraintResult(
            is_valid=True,
            penalty_score=0.0,
            reason="All requirements met"
        )


class UtilizationConstraint(Constraint):
    """Soft constraint: Prefer resources with low utilization (idle time bonus)"""

    def __init__(self, weight: float = 0.5):
        super().__init__(weight)

    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        # Count scheduled slots
        scheduled_slots = len(resource.schedule)

        # More scheduled = higher penalty
        # Fewer scheduled = bonus (negative penalty)
        penalty = scheduled_slots * self.weight

        return ConstraintResult(
            is_valid=True,
            penalty_score=penalty,
            reason=f"Utilization: {scheduled_slots} slots scheduled"
        )


class ResourceAllocator:
    """
    Main allocation engine.
    Evaluates resources against constraints and selects best match.
    """

    def __init__(self, constraints: Optional[List[Constraint]] = None):
        self.constraints = constraints or self._default_constraints()

    def _default_constraints(self) -> List[Constraint]:
        """Default constraint configuration"""
        return [
            AvailabilityConstraint(),
            ProximityConstraint(weight=1.0),
            CapabilityMatchConstraint(),
            UtilizationConstraint(weight=0.5)
        ]

    def assign_resource(
        self,
        request: Request,
        resources: List[Resource],
        top_n_alternatives: int = 3
    ) -> Optional[Assignment]:
        """
        Assign best resource to request.
        Returns None if no valid resource found.
        """
        candidates = []

        for resource in resources:
            # Evaluate all constraints
            constraint_results = []
            total_penalty = 0.0
            is_valid = True

            for constraint in self.constraints:
                result = constraint.evaluate(resource, request)
                constraint_results.append(result)

                if not result.is_valid:
                    is_valid = False
                    break

                total_penalty += result.penalty_score

            if is_valid:
                candidates.append({
                    'resource': resource,
                    'score': total_penalty,
                    'constraint_results': constraint_results
                })

        if not candidates:
            return None

        # Sort by score (lower is better)
        candidates.sort(key=lambda x: x['score'])

        best = candidates[0]

        # Build score breakdown
        score_breakdown = {}
        for result in best['constraint_results']:
            score_breakdown[result.reason] = result.penalty_score

        # Generate reasoning
        reasoning = self._generate_reasoning(best, request)

        # Get alternatives
        alternatives = [
            (c['resource'].resource_id, c['score'])
            for c in candidates[1:top_n_alternatives]
        ]

        return Assignment(
            request_id=request.request_id,
            resource_id=best['resource'].resource_id,
            total_score=best['score'],
            constraint_results=best['constraint_results'],
            score_breakdown=score_breakdown,
            reasoning=reasoning,
            alternatives=alternatives
        )

    def _generate_reasoning(self, best_candidate: Dict, request: Request) -> str:
        """Generate human-readable explanation"""
        reasons = []

        for result in best_candidate['constraint_results']:
            if result.penalty_score < 1.0 or "Available" in result.reason:
                reasons.append(result.reason)

        return " | ".join(reasons)

    def batch_assign(
        self,
        requests: List[Request],
        resources: List[Resource]
    ) -> List[Optional[Assignment]]:
        """Assign multiple requests (independent local decisions)"""
        return [self.assign_resource(req, resources) for req in requests]
