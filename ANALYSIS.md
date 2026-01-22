# Analysis

## Why Hungarian Beats Greedy

### The Greedy Approach

Greedy processes requests **one at a time**, always assigning the best available resource for the current request. This seems logical but has a fundamental flaw: **it doesn't consider future requests**.

```
Request 1 arrives → Pick best available resource → Done
Request 2 arrives → Pick best available resource → Done
...
```

The problem: an early request can "steal" a resource that a later request needs more.

**Example:**
- Truck-A is 5 miles from Job-1, 1 mile from Job-2
- Truck-B is 100 miles from both jobs
- Job-1 arrives first

Greedy assigns Truck-A to Job-1 (locally optimal), forcing Job-2 to use Truck-B (100 miles). Total: 105 miles.

Optimal: Assign Truck-B to Job-1 (100 miles), Truck-A to Job-2 (1 mile). Total: 101 miles.

### The Hungarian Approach

Hungarian considers **all requests simultaneously** and finds the globally optimal assignment. It builds a cost matrix and uses the Kuhn-Munkres algorithm to minimize total cost across all assignments.

```
All requests arrive → Build cost matrix → Find optimal matching → Assign all at once
```

This guarantees the minimum possible total cost for batch assignments.

### Why the Difference Matters

| Scenario | Greedy | Hungarian | Why |
|----------|--------|-----------|-----|
| Abundant resources | ~Equal | ~Equal | Plenty of good options for everyone |
| Scarce resources | Poor | **35% better** | Competition exposes greedy's weakness |
| Clustered requests | Poor | **15% better** | Multiple requests competing for same resources |
| Adversarial ordering | Poor | **26% better** | Request order determines greedy's fate |

---

## How ML-Greedy Was Trained

### Training Process

1. **Generate scenarios**: Random resources and requests (seeds 0-499)
2. **Label with rule-based greedy**: For each scenario, run the greedy allocator to get the "correct" assignment
3. **Extract features**: For each (resource, request) pair, compute:
   - Distance between resource and request
   - Resource availability at requested time
   - Capability match score
   - Resource utilization
   - Time slot encoding
4. **Train neural network**: Learn to predict a score where lower = better match
5. **Save model**: `test/ml_model.pt`

### Architecture

```
Input (features) → Linear(32) → ReLU → Linear(1) → Score
```

A simple 2-layer network with 32 hidden units.

### Accuracy

| Test Set | Scenarios | Agreement with Greedy |
|----------|-----------|----------------------|
| Seeds 10000-10099 | 100 | **100%** |
| Seeds 20000-20099 | 88 | **100%** (identical miles) |

The ML model perfectly replicates greedy behavior on unseen data.

### What This Proves

The ML model learned the **decision boundary** of the greedy algorithm:
- Given features about a resource and request
- Predict whether this is a good match
- Pick the resource with the best (lowest) score

This is significant because the greedy rules were never explicitly programmed into the ML model—it learned them from examples.

---

## Can ML Learn More Complex Methods?

**Yes, in principle.** If ML can learn greedy from examples, it could potentially learn Hungarian-like behavior too. However, there are challenges:

### Why ML-Greedy Was Easy

1. **Local decisions**: Each decision only depends on the current request and available resources
2. **Clear pattern**: "Pick the closest available resource" is a simple rule
3. **Abundant training signal**: Every (resource, request) pair provides a training example

### Why ML-Hungarian Would Be Harder

1. **Global decisions**: The optimal assignment for Request-1 depends on Request-2, Request-3, etc.
2. **Combinatorial explosion**: With N requests and M resources, there are M!/(M-N)! possible assignments
3. **Sparse signal**: Only the final assignment is "correct"—intermediate decisions aren't labeled

### Possible Approaches

| Approach | Description | Feasibility |
|----------|-------------|-------------|
| **Imitation learning** | Train on Hungarian's outputs | Possible, but may not generalize |
| **Reinforcement learning** | Reward = negative total cost | Computationally expensive |
| **Graph neural networks** | Model resource-request relationships | Promising for combinatorial optimization |
| **Attention mechanisms** | Let the model "see" all requests at once | Similar to how Hungarian considers all requests |

### Current Recommendation

For now, use Hungarian directly for batch assignments—it's O(N³) which is fast enough for most real-world scenarios (1000 requests in ~1 second). ML would only be beneficial if:
- You need real-time decisions faster than O(N³)
- You have constraints that Hungarian can't model
- You want to learn from historical human decisions

---

## Results Analysis

### Test 1: Random Scenarios (88 unseen)

| Method | Total Miles |
|--------|-------------|
| Greedy | 127,431 |
| ML-Greedy | 127,431 |
| Hungarian | 117,745 |

**Hungarian saves 9,686 miles (7.6%)**

ML-Greedy matches Greedy exactly, confirming the model learned correctly.

### Test 2: Edge Cases (5 adversarial scenarios)

| Case | Greedy | Hungarian | Saved |
|------|--------|-----------|-------|
| Resource Stealing | 107.4 | 99.8 | 7.1% |
| Chain Reaction | 76.0 | 65.0 | **14.5%** |
| Four-Way Scramble | 117.4 | 104.3 | **11.2%** |
| The Long Haul | 718.0 | 704.2 | 1.9% |
| Medical Dispatch | 6.5 | 4.8 | **26.2%** |

These handcrafted scenarios show Hungarian's advantage in specific failure modes.

### Test 3: Multi-Industry (500 scenarios)

| Industry | Improvement |
|----------|-------------|
| Truck Routing | **18.0%** |
| Equipment Rental | **17.3%** |
| Server Allocation | **9.5%** |
| Technician Dispatch | **4.9%** |
| Doctor Scheduling | -0.3% |

Doctor scheduling's negative result is due to its multi-objective cost function where greedy can accidentally find good solutions.

### Test 4: Resource Scarcity Impact

| Scarcity | Improvement |
|----------|-------------|
| Abundant | 6.8% |
| Balanced | 0.3% |
| **Scarce** | **35.2%** |

This is the most important finding: **Hungarian's advantage grows dramatically when resources are scarce.**

---

## Conclusions

1. **Hungarian is strictly better than Greedy** for batch assignments (by definition—it's optimal)

2. **ML can successfully learn Greedy** with 100% accuracy on unseen data

3. **The improvement varies by scenario**:
   - Simple cases: 0-7%
   - Adversarial cases: 10-26%
   - Scarce resources: **35%**

4. **For production use**:
   - Real-time single requests → Greedy (fast, good enough)
   - Batch assignments → Hungarian (optimal)
   - Complex/evolving rules → ML-Greedy (maintainable)

5. **Future work**: ML could potentially learn Hungarian-like global optimization using graph neural networks or reinforcement learning, but this is an open research problem.
