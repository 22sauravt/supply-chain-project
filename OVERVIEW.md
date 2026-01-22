# Resource Allocation Engine

## The Problem

Given a set of mobile resources (trucks, doctors, equipment, technicians) and incoming requests, how do we optimally assign resources to requests while respecting constraints like availability, location, and capability requirements?

This is a classic **assignment problem** with real-world applications across logistics, healthcare, field services, and cloud computing.

## What This Project Provides

A pluggable resource allocation system with three different algorithmic approaches, extensive test coverage (~1,200 cases), and support for multiple industries through configurable cost functions.

## Three Approaches

### 1. Rule-Based Greedy
Processes requests one at a time, always picking the best available resource for the current request. Fast and explainable, but can miss globally optimal solutions because early decisions don't account for future requests.

### 2. ML-Based Greedy
A neural network trained to mimic the rule-based system. Useful when scoring rules become too complex to maintain manually. Achieves 100% agreement with rule-based on 100 held-out test scenarios (see `RESULTS.md`), but inherits the same greedy limitations.

### 3. Hungarian Algorithm
Considers all requests simultaneously to find the globally optimal assignment. Guarantees minimum total cost, but requires batch processing. Outperforms greedy by up to 35% when resources are scarce (see `RESULTS.md`).

## When to Use What

| Use Case | Approach |
|----------|----------|
| Real-time single requests | Greedy |
| Batch scheduling | Hungarian |
| Complex/evolving rules | ML-based |

## Quick Start

```bash
pip install torch numpy scipy
python run_demo.py
python3 test/example_test.py
```

See `QUICKSTART.md` for full documentation. See `TEST_SUMMARY.md` for test coverage and `RESULTS.md` for published metrics and seeds.
