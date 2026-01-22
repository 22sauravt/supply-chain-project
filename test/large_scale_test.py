#!/usr/bin/env python3
"""
ML vs Rule-Based Evaluation

Usage:
    python3 large_scale_test.py           # Train from scratch, save model
    python3 large_scale_test.py --load    # Load saved model, skip training
"""
import sys
import os
import argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import random
from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot, ResourceAllocator
)
from ml_allocator import FeatureExtractor

# Parse args
parser = argparse.ArgumentParser()
parser.add_argument('--load', action='store_true', help='Load saved model instead of training')
args = parser.parse_args()

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml_model.pt')

def log(msg):
    print(msg)
    sys.stdout.flush()

log("=" * 60)
log("ML vs RULE-BASED EVALUATION")
log("=" * 60)

# Set seeds
random.seed(999)
np.random.seed(999)
torch.manual_seed(999)

# Locations
locations = [
    Location("NYC", 40.7128, -74.0060),
    Location("LA", 34.0522, -118.2437),
    Location("Chicago", 41.8781, -87.6298),
    Location("Houston", 29.7604, -95.3698),
    Location("SF", 37.7749, -122.4194),
]

capabilities_options = [
    {"type": "cargo"},
    {"type": "refrigerated"},
    {"specialty": "cardiology"},
]

def generate_scenario(seed):
    random.seed(seed)
    num_resources = random.randint(3, 6)
    resources = []
    for i in range(num_resources):
        loc = random.choice(locations)
        caps = random.choice(capabilities_options)
        schedule = []
        for _ in range(random.randint(0, 2)):
            slot = random.choice(list(TimeSlot))
            if not any(e.time_slot == slot for e in schedule):
                schedule.append(ScheduleEntry(slot, random.choice(locations)))
        resources.append(Resource(f"R{i}", loc, schedule, caps))
    request = Request(
        f"REQ-{seed}",
        random.choice(locations),
        random.choice(list(TimeSlot)),
        random.choice(capabilities_options)
    )
    return resources, request

# Network
class AllocationNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

# Initialize
rule_allocator = ResourceAllocator()
feature_extractor = FeatureExtractor()
model = AllocationNet(feature_extractor.feature_dim)

if args.load and os.path.exists(MODEL_PATH):
    # Load saved model
    log(f"\n[1-2] Loading saved model from {MODEL_PATH}...")
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    log("    Model loaded! Skipping training.")
else:
    # Train from scratch
    log("\n[1] Generating training data from 500 scenarios...")

    X_train, y_train = [], []
    valid = 0

    for seed in range(500):
        resources, request = generate_scenario(seed)
        assignment = rule_allocator.assign_resource(request, resources)
        if assignment:
            valid += 1
            for resource in resources:
                features = feature_extractor.extract_features(resource, request)
                label = 0.0 if resource.resource_id == assignment.resource_id else 10.0
                X_train.append(features)
                y_train.append(label)

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    log(f"    Valid: {valid}, Samples: {len(X_train)}")

    # Train
    log("\n[2] Training (10 epochs)...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train).unsqueeze(1)

    for epoch in range(10):
        optimizer.zero_grad()
        loss = criterion(model(X_t), y_t)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 5 == 0:
            log(f"    Epoch {epoch+1}, Loss: {loss.item():.2f}")

    # Save model
    torch.save(model.state_dict(), MODEL_PATH)
    log(f"    Done! Model saved to {MODEL_PATH}")

# Test on UNSEEN scenarios
log("\n[3] Testing on 100 UNSEEN scenarios (seeds 10000-10099)...")
results = []
model.eval()

for seed in range(10000, 10100):
    resources, request = generate_scenario(seed)
    rule_r = rule_allocator.assign_resource(request, resources)

    candidates = []
    with torch.no_grad():
        for res in resources:
            feat = feature_extractor.extract_features(res, request)
            score = model(torch.FloatTensor(feat).unsqueeze(0)).item()
            if res.is_available_at(request.time_slot):
                if feature_extractor._compute_capability_score(res, request) == 1.0:
                    candidates.append((res.resource_id, score))

    candidates.sort(key=lambda x: x[1])
    ml_id = candidates[0][0] if candidates else None
    rule_id = rule_r.resource_id if rule_r else None
    results.append({'rule': rule_id, 'ml': ml_id, 'match': rule_id == ml_id})

# Results
matches = sum(r['match'] for r in results)
log("\n" + "=" * 60)
log(f"RESULT: ML agrees with Rule-based {matches}/100 = {matches}%")
log("=" * 60)
log(f"\nUsage:")
log(f"  python3 {os.path.basename(__file__)}         # Train from scratch")
log(f"  python3 {os.path.basename(__file__)} --load  # Load saved model (fast)")
