# Test Summary

## Test Files

All test files are located in the `test/` directory.

| File | Test Cases | Purpose |
|------|------------|---------|
| `test/example_test.py` | 7 | Unit tests for core functionality |
| `test/large_scale_test.py` | 500 | Held-out evaluation (ML vs Rule-based) |
| `test/comprehensive_comparison.py` | 202 | Greedy vs Hungarian across categories |
| `test/multi_scenario_comparison.py` | 500 | Different industries/cost functions |
| `test/edge_case_comparison.py` | 5 | Adversarial cases where greedy fails |
| `test/demo_ml_comparison.py` | 4 | Demo scenarios (truck, medical, etc.) |

**Total: ~1,218 test cases**

## How Tests Were Generated

**Unit tests** (`test/example_test.py`): Hand-crafted scenarios testing specific constraints (availability, proximity, capability matching).

**Random generation** (`test/large_scale_test.py`, `test/comprehensive_comparison.py`): Procedurally generated using seeded random parameters:
- Random locations (lat/lon within US bounds)
- Random capabilities and requirements
- Random schedules and time slots
- Controlled variables: number of resources, requests, geographic spread, scarcity ratio

**Multi-scenario tests** (`test/multi_scenario_comparison.py`): Same random generation approach but with 5 different cost functions (truck routing, doctor scheduling, equipment rental, technician dispatch, server allocation). Each scenario uses domain-specific attributes.

**Adversarial tests** (`test/edge_case_comparison.py`): Manually constructed to exploit greedy's weakness—early requests "steal" resources needed by later requests.

## Key Test Categories

1. **By resource count**: 2, 5, 10, 20, 50 resources
2. **By request count**: 2, 5, 10, 15, 20 requests
3. **By scarcity**: abundant (0.2 ratio), moderate (0.5), tight (0.8), exact (1.0), scarce (1.5)
4. **By geographic spread**: tight (clustered), medium, wide (continental)
5. **By industry**: trucks, doctors, equipment, technicians, servers

## Running Tests

```bash
cd test/
python3 example_test.py              # Unit tests
python3 large_scale_test.py          # ML accuracy evaluation
python3 comprehensive_comparison.py  # Greedy vs Hungarian
python3 multi_scenario_comparison.py # Multi-industry comparison
python3 edge_case_comparison.py      # Adversarial cases
```
