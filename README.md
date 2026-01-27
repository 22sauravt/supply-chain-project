# Resource Allocation Engine

A scalable, industry-agnostic system for assigning mobile resources to requests based on location, time, and pluggable constraints.

## The Problem (Reframed)

Instead of "truck routing," we solve the general problem:

> **Given a set of mobile resources, time windows, locations, and constraints, choose the best resource for a future request.**

This abstraction works for:
- **Logistics**: Trucks, delivery vehicles, cargo
- **Healthcare**: Doctors, nurses, medical equipment
- **Field Services**: Technicians, maintenance crews
- **Equipment Rental**: Construction equipment, tools
- **Compute**: Servers, containers, compute jobs

## Quick Start

```bash
pip install -r requirements.txt
python run_demo.py
```

Note: `run_demo.py` enables UTF-8 on Windows so emoji output does not crash.

Alternative CLI:
```bash
python run.py demo
```

### Visual Dashboard

Launch the web-based dashboard for interactive visualization:

```bash
python web_app.py
```

Then open http://localhost:5000 in your browser. The dashboard provides:

- **Assignment Map View** -- Map showing resource/request locations with assignment lines and a detail panel with reasoning and alternatives
- **Algorithm Comparison View** -- Side-by-side Greedy vs Hungarian results with visual diff and metrics (distance, cost, computation time)
- **Interactive Scenario Builder** -- Click the map to add resources and requests, then run allocation to see results immediately

## Architecture

### Core Components

- Input layer: Request + available resources
- Filtering layer: Hard constraints (availability, capability match)
- Scoring layer: Soft constraints (proximity, utilization)
- Decision layer: Select best resource + explain reasoning

## Data Model

### Resource
```python
Resource:
  - resource_id: str
  - current_location: Location
  - schedule: List[ScheduleEntry]
  - capabilities: Dict[str, Any]  # Industry-specific attributes
  - status: str
```

**Industry Examples:**
- Truck: `capabilities = {"type": "cargo", "capacity": "26ft"}`
- Doctor: `capabilities = {"specialty": "cardiology", "languages": ["en", "es"]}`
- Equipment: `capabilities = {"category": "power_tool", "voltage": 220}`

### Request
```python
Request:
  - request_id: str
  - location: Location
  - time_slot: TimeSlot
  - requirements: Dict[str, Any]  # What capabilities needed
```

### Assignment
```python
Assignment:
  - request_id: str
  - resource_id: str
  - total_score: float
  - reasoning: str  # Explainable decision
  - alternatives: List[(resource_id, score)]
```

## Constraint System

The power of this system lies in **pluggable constraints**. Each constraint:
1. Returns `(is_valid, penalty_score, reason)`
2. Can be hard (invalid -> reject) or soft (penalty -> rank)
3. Has configurable weight

### Built-in Constraints

| Constraint | Type | Purpose |
|------------|------|---------|
| `AvailabilityConstraint` | Hard | Must be free at time slot |
| `ProximityConstraint` | Soft | Prefer nearby resources |
| `CapabilityMatchConstraint` | Hard | Must meet requirements |
| `UtilizationConstraint` | Soft | Balance workload |

### Adding Custom Constraints

```python
class CustomConstraint(Constraint):
    def evaluate(self, resource: Resource, request: Request) -> ConstraintResult:
        # Your logic here
        is_valid = True
        penalty = 0.0
        reason = "Custom reason"

        return ConstraintResult(is_valid, penalty, reason)

# Use it
allocator = ResourceAllocator(constraints=[
    AvailabilityConstraint(),
    ProximityConstraint(weight=1.0),
    CustomConstraint(weight=0.5)
])
```

## Quick Start (Detailed)

### 1. Install (No dependencies for rule-based demo)
```bash
# Just Python 3.7+
python --version
```

### 2. Run Demo
```bash
python run_demo.py
```

### 3. Basic Usage

```python
from resource_allocator import ResourceAllocator, Resource, Request, Location, TimeSlot

# Create resources
truck_a = Resource(
    resource_id="Truck-A",
    current_location=Location("San Jose", 37.3382, -121.8863),
    capabilities={"type": "cargo"}
)

# Create request
request = Request(
    request_id="REQ-001",
    location=Location("Modesto", 37.6391, -120.9969),
    time_slot=TimeSlot.FRIDAY_AM,
    requirements={"type": "cargo"}
)

# Allocate
allocator = ResourceAllocator()
assignment = allocator.assign_resource(request, [truck_a])

print(f"Assigned: {assignment.resource_id}")
print(f"Reasoning: {assignment.reasoning}")
```

## Scalability Properties

### Horizontal Scalability
- **More resources**: O(n) loop through resources
- **More requests**: Independent evaluation (parallelizable)
- **More constraints**: Linear constraint chain

### Vertical Scalability
- **New industries**: Change `capabilities` dict, swap constraints
- **New constraint types**: Extend `Constraint` base class
- **Different scoring**: Override `ResourceAllocator._default_constraints()`

### Industry Portability

| From | To | What Changes |
|------|-----|--------------|
| Trucks | Doctors | `capabilities` keys, add `CapabilityMatchConstraint` |
| Trucks | Equipment | Time slots -> rental periods, add availability buffer |
| Trucks | Servers | Location -> datacenter/zone, add latency constraint |

## Example: Truck Routing

**Scenario**: Truck B is in Modesto Wednesday. Customer needs truck Friday in Modesto.

**Result**:
```
Selected: Truck-B
Score: 0.50
Reasoning: Available at FRI_AM | Distance: 0.0 mi
```

**Why Truck B?**
- Already at destination (0 distance penalty)
- Available at requested time
- Low utilization (idle -> bonus)

## Example: Medical Staffing

**Scenario**: Need cardiologist at Hospital on Tuesday.

```python
dr_jones = Resource(
    resource_id="Dr-Jones",
    current_location=hospital,
    capabilities={"specialty": "cardiology"}
)

patient_request = Request(
    request_id="PATIENT-001",
    location=hospital,
    time_slot=TimeSlot.TUESDAY_AM,
    requirements={"specialty": "cardiology"}
)
```

**Result**: Dr-Jones assigned (already at hospital, matches specialty)

## What This System Does NOT Do

We intentionally scope this as a **local optimization** system to stay practical:

- Global route optimization (traveling salesman)
- Multi-day rebalancing (dynamic repositioning)
- Real-time GPS ingestion (live tracking)
- NP-hard scheduling (optimal multi-resource assignment)

**What we do**: Fast, explainable, local decisions for resource-request pairs

**Defense**: "This system focuses on fast, explainable local decisions, which is often what ops teams need in practice."

## Extensibility

### Add New Constraint
```python
class WeatherConstraint(Constraint):
    def evaluate(self, resource, request):
        # Check if resource can operate in current weather
        pass
```

### Add New Scoring Factor
```python
class CustomAllocator(ResourceAllocator):
    def _default_constraints(self):
        return [
            AvailabilityConstraint(),
            ProximityConstraint(weight=2.0),  # Emphasize distance
            CustomBusinessLogicConstraint()
        ]
```

### Multi-Industry Config
```python
INDUSTRY_CONFIGS = {
    "logistics": [AvailabilityConstraint(), ProximityConstraint()],
    "healthcare": [AvailabilityConstraint(), CapabilityMatchConstraint()],
    "equipment": [AvailabilityConstraint(), UtilizationConstraint()],
}

allocator = ResourceAllocator(constraints=INDUSTRY_CONFIGS["logistics"])
```

## Time Complexity

- **Per request**: O(R * C)
  - R = number of resources
  - C = number of constraints
- **Batch requests**: O(N * R * C)
  - N = number of requests

With 1000 resources, 5 constraints, 100 requests: ~500k operations (milliseconds)

## Design Principles

1. **Abstraction First**: Generic "resources" not "trucks"
2. **Pluggable Logic**: Constraints are composable
3. **Explainability**: Every decision has reasoning
4. **Local Optimization**: Fast decisions over perfect solutions
5. **Industry Agnostic**: Capabilities dict + constraint swapping

## Future Extensions

If building this for production:

1. **Persistence**: Add database layer (PostgreSQL, MongoDB)
2. **API**: REST/GraphQL endpoints for assignments
3. **UI**: Dashboard for viewing assignments and alternatives
4. **Analytics**: Track utilization, distance traveled, constraint violations
5. **Machine Learning**: Learn constraint weights from historical data
6. **Multi-objective**: Pareto optimization for competing goals

## License

MIT (or your preferred license)

## Presentation Talking Points

When presenting this system:

> "I built a **Resource Allocation Engine** that solves the local assignment problem: given a future request and available resources with schedules, find the best match using pluggable constraints.
>
> The truck example is one application, but the same system handles field technicians, equipment rentals, medical staffing, or compute resources by swapping the constraint configuration.
>
> The key insight is **abstraction**: instead of hard-coding truck logic, I made resources and constraints generic. This makes it horizontally scalable (add more resources), vertically scalable (add more constraint types), and industry-portable (change the capabilities dict).
>
> The system focuses on fast, explainable local decisions rather than trying to solve NP-hard global optimization, which is often what operations teams actually need."
