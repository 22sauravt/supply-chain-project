# Quick Start Guide

## Web App (Visual Dashboard)

```bash
pip install -r requirements.txt
python web_app.py
```

Open the URL printed in the terminal (usually http://localhost:5000). The dashboard has two tabs:

### Truck Simulation
1. Select **Trucks** mode and click the map to place trucks (up to 7).
2. Switch to **Deliveries** mode and click the map to place delivery locations.
3. Click **Run Simulation** to compare Greedy vs Hungarian.
4. The sidebar shows which truck is assigned to which delivery for each algorithm, total cost, savings, and a side-by-side comparison table.
5. On the map, orange dashed lines show Greedy assignments and green solid lines show Hungarian assignments.
6. Click **Clear & Reset** to start over.

### Algorithm Comparison
1. Pick a pre-built edge-case scenario from the dropdown (e.g. "Northeast Corridor", "Texas Triangle").
2. Read the problem statement and why Greedy fails for that scenario.
3. Click **Compare Algorithms** to run both and see per-delivery distance breakdowns, total miles saved, and the diff on the map.

---

## Installation

```bash
pip install -r requirements.txt
```

## Run the Demo (CLI)

```bash
python run_demo.py
```

This shows:
- Truck routing scenario
- Medical staffing example
- Equipment rental example
- Batch processing

Note: `run_demo.py` enables UTF-8 on Windows so emoji output does not crash.

Alternative CLI:
```bash
python run.py demo
```

## Run the Tests

### Smoke Test (fast)
```bash
pytest -q test/test_smoke.py
```

Alternative CLI:
```bash
python run.py smoke
```

### Unit Tests (30 seconds)
```bash
python test/example_test.py
```
Alternative CLI:
```bash
python run.py unit
```
All 7 tests should pass.

### All Test Suites
```bash
# Unit tests - core functionality
python test/example_test.py

# ML vs Rule-based comparison (trains model, tests on 500 held-out scenarios)
python test/large_scale_test.py

# Greedy vs Hungarian comparison across categories
python test/comprehensive_comparison.py

# Multi-industry comparison (trucks, doctors, equipment, technicians, servers)
python test/multi_scenario_comparison.py

# Edge cases where greedy fails
python test/edge_case_comparison.py

# Demo scenario comparison (Rule-based vs ML)
python test/demo_ml_comparison.py
```

Alternative CLI:
```bash
python run.py all
```

### Run All Tests at Once
```bash
cd test && for f in *.py; do echo "=== $f ===" && python "$f" && echo; done
```

## Three Allocation Approaches

### 1. Rule-Based (Greedy)
```python
from resource_allocator import ResourceAllocator, Resource, Request, Location, TimeSlot

allocator = ResourceAllocator()
assignment = allocator.assign_resource(request, resources)
```
- Processes requests one-by-one, picks best available each time
- Fast: O(R * C) where R=resources, C=constraints
- Best for: Real-time single requests

### 2. ML-Based (Neural Network)
```python
from ml_allocator import MLResourceAllocator

ml_allocator = MLResourceAllocator(hidden_dim=64)
ml_allocator.train(num_samples=5000, epochs=100)
assignment = ml_allocator.assign_resource(request, resources)
```
- Learns scoring from rule-based system
- 100% agreement with rule-based on 100 held-out test scenarios
- Best for: When rules become too complex to maintain

### 3. Hungarian Algorithm (Optimal)
```python
from hungarian_allocator import HungarianAllocator

hungarian = HungarianAllocator()
assignments, total_cost = hungarian.batch_assign(requests, resources)
```
- Globally optimal batch assignment
- O(N^3) complexity
- Best for: Batch processing where optimality matters

## Basic Usage (5 minutes)

```python
from resource_allocator import ResourceAllocator, Resource, Request, Location, TimeSlot

# 1. Create your resources
truck = Resource(
    resource_id="Truck-1",
    current_location=Location("San Jose", 37.3382, -121.8863),
    capabilities={"type": "cargo", "capacity": "26ft"}
)

# 2. Create a request
request = Request(
    request_id="DELIVERY-001",
    location=Location("Modesto", 37.6391, -120.9969),
    time_slot=TimeSlot.FRIDAY_AM,
    requirements={"type": "cargo"}
)

# 3. Allocate
allocator = ResourceAllocator()
assignment = allocator.assign_resource(request, [truck])

# 4. Use the result
print(f"Assigned: {assignment.resource_id}")
print(f"Reasoning: {assignment.reasoning}")
print(f"Score: {assignment.total_score}")
```

## Customize for Your Industry (10 minutes)

```python
from industry_configs import create_allocator_for_industry

# Use pre-configured industry settings
allocator = create_allocator_for_industry('healthcare')
# or 'logistics', 'equipment_rental', 'field_service', etc.

assignment = allocator.assign_resource(request, resources)
```

## Custom Cost Functions (Hungarian)

```python
from hungarian_allocator import HungarianAllocator

class MyAllocator(HungarianAllocator):
    def compute_cost(self, resource, request):
        # Your custom cost function
        distance = resource.current_location.distance_to(request.location)
        skill_gap = request.complexity - resource.skill_level
        return distance + (skill_gap * 10 if skill_gap > 0 else 0)

allocator = MyAllocator()
assignments, total = allocator.batch_assign(requests, resources)
```

## Add Custom Constraints (15 minutes)

```python
from resource_allocator import Constraint, ConstraintResult

class MyCustomConstraint(Constraint):
    def evaluate(self, resource, request):
        # Your logic here
        is_valid = True
        penalty = 0.0
        reason = "My custom reason"
        return ConstraintResult(is_valid, penalty, reason)

# Use it
allocator = ResourceAllocator(constraints=[
    AvailabilityConstraint(),
    ProximityConstraint(weight=1.0),
    MyCustomConstraint(weight=0.5)
])
```

## Project Files

```
avathon-project/
|-- resource_allocator.py   # Rule-based greedy allocator
|-- ml_allocator.py         # Neural network allocator
|-- hungarian_allocator.py  # Optimal batch allocator
|-- industry_configs.py     # Industry-specific configurations
|-- demo.py                 # Demo scenarios
|-- run_demo.py             # Cross-platform demo runner
|-- web_app.py              # Visual dashboard (Flask)
|-- templates/
|   `-- dashboard.html      # Dashboard UI (truck simulation, algorithm comparison)
|-- README.md               # Full documentation
|-- QUICKSTART.md           # This file
|-- TEST_SUMMARY.md         # Test documentation
`-- test/
    |-- example_test.py              # Unit tests (7 cases)
    |-- large_scale_test.py          # ML evaluation (500 cases)
    |-- comprehensive_comparison.py  # Algorithm comparison (202 cases)
    |-- multi_scenario_comparison.py # Multi-industry (500 cases)
    |-- edge_case_comparison.py      # Adversarial cases (5 cases)
    `-- demo_ml_comparison.py        # Demo comparison (4 cases)
```

## Key Concepts

1. **Resource** = Thing that moves (truck, doctor, equipment)
2. **Request** = Future need (location + time + requirements)
3. **Constraint** = Rule for assignment (availability, distance, capabilities)
4. **Assignment** = Decision + explanation
5. **Cost Function** = What to minimize (distance, wait time, skill gap, etc.)

## Choosing an Allocator

| Scenario | Allocator | Why |
|----------|-----------|-----|
| Real-time single requests | Rule-based | Fast, explainable |
| Complex scoring rules | ML-based | Learns patterns |
| Batch processing | Hungarian | Globally optimal |
| Hybrid (buffer + batch) | Hungarian | Best of both worlds |

## Performance

| Scale | Hungarian O(N^3) | Greedy O(N * M) |
|-------|------------------|----------------|
| 100 requests | Fast | Fast |
| 1,000 requests | ~1 sec | Fast |
| 10,000 requests | ~minutes | Still fast |

## Next Steps

1. Run the demos and tests
2. Read TEST_SUMMARY.md for test coverage details
3. Choose your allocator based on use case
4. Customize cost functions/constraints for your industry
5. Add persistence layer if needed (database)
6. Build REST API if needed (Flask/FastAPI)
