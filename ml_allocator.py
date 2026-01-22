"""
ML-Based Resource Allocator

Uses a simple neural network to learn resource allocation patterns
from the rule-based system and make predictions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from resource_allocator import (
    Resource, Request, Location, ScheduleEntry, TimeSlot,
    ResourceAllocator, Assignment
)


class FeatureExtractor:
    """Convert resource-request pairs into numeric feature vectors"""

    def __init__(self):
        self.time_slot_to_idx = {ts: i for i, ts in enumerate(TimeSlot)}
        self.num_time_slots = len(TimeSlot)

    def extract_features(self, resource: Resource, request: Request) -> np.ndarray:
        """
        Extract features for a resource-request pair.

        Features (improved):
        - Distance from current location to request
        - Distance from prior scheduled location to request (key for routing!)
        - Is resource available at requested time (binary)
        - Number of scheduled slots (utilization)
        - Capability match score
        - Is resource already at request location (binary)
        - Time slot encoding (one-hot)
        """
        features = []

        # 1. Distance from current location (normalized)
        current_distance = resource.current_location.distance_to(request.location)
        features.append(current_distance / 100.0)  # Scale to ~0-10 range

        # 2. Distance from prior location (where they'll be just before the request)
        prior_loc = self._get_prior_location(resource, request.time_slot)
        prior_distance = prior_loc.distance_to(request.location)
        features.append(prior_distance / 100.0)

        # 3. Is already at location (binary - key feature!)
        at_location = 1.0 if prior_distance < 1.0 else 0.0
        features.append(at_location)

        # 4. Availability (binary)
        is_available = 1.0 if resource.is_available_at(request.time_slot) else 0.0
        features.append(is_available)

        # 5. Utilization (normalized by max slots)
        utilization = len(resource.schedule) / self.num_time_slots
        features.append(utilization)

        # 6. Capability match score (0 to 1)
        cap_score = self._compute_capability_score(resource, request)
        features.append(cap_score)

        # 7. Time slot (one-hot encoding)
        time_onehot = [0.0] * self.num_time_slots
        time_onehot[self.time_slot_to_idx[request.time_slot]] = 1.0
        features.extend(time_onehot)

        return np.array(features, dtype=np.float32)

    def _get_prior_location(self, resource: Resource, time_slot: TimeSlot) -> Location:
        """Get resource location just before the requested time slot"""
        if resource.schedule:
            time_values = [ts.value for ts in TimeSlot]
            request_idx = time_values.index(time_slot.value)

            for entry in reversed(resource.schedule):
                entry_idx = time_values.index(entry.time_slot.value)
                if entry_idx < request_idx:
                    return entry.location

        return resource.current_location

    def _compute_capability_score(self, resource: Resource, request: Request) -> float:
        """Compute capability match score (1.0 = full match, 0.0 = no match)"""
        if not request.requirements:
            return 1.0

        matched = 0
        total = len(request.requirements)

        for key, required_value in request.requirements.items():
            if key in resource.capabilities:
                if resource.capabilities[key] == required_value:
                    matched += 1

        return matched / total if total > 0 else 1.0

    @property
    def feature_dim(self) -> int:
        """Return total feature dimension"""
        return 6 + self.num_time_slots  # 6 base features + one-hot time slots


class AllocationNet(nn.Module):
    """Simple neural network for scoring resource-request pairs"""

    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Output: score (lower is better)
        )

    def forward(self, x):
        return self.network(x)


class MLResourceAllocator:
    """
    Machine Learning-based Resource Allocator.

    Learns allocation patterns from the rule-based system
    and uses a neural network to make predictions.
    """

    def __init__(self, hidden_dim: int = 32):
        self.feature_extractor = FeatureExtractor()
        self.model = AllocationNet(self.feature_extractor.feature_dim, hidden_dim)
        self.is_trained = False
        self.rule_based_allocator = ResourceAllocator()

    def generate_training_data(
        self,
        num_samples: int = 5000,
        num_resources_range: Tuple[int, int] = (3, 10),
        seed: Optional[int] = 1234
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate training data using the rule-based system.

        For each sample:
        1. Generate random resources and a request
        2. Use rule-based system to get the best assignment
        3. Create feature vectors with labels (0 for best, higher for worse)
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        all_features = []
        all_labels = []

        # Predefined locations for variety
        locations = [
            Location("NYC", 40.7128, -74.0060),
            Location("LA", 34.0522, -118.2437),
            Location("Chicago", 41.8781, -87.6298),
            Location("Houston", 29.7604, -95.3698),
            Location("Phoenix", 33.4484, -112.0740),
            Location("San Francisco", 37.7749, -122.4194),
            Location("Seattle", 47.6062, -122.3321),
            Location("Denver", 39.7392, -104.9903),
            Location("Boston", 42.3601, -71.0589),
            Location("Atlanta", 33.7490, -84.3880),
        ]

        capabilities_options = [
            {"type": "cargo", "size": "large"},
            {"type": "cargo", "size": "small"},
            {"type": "refrigerated", "size": "large"},
            {"specialty": "cardiology"},
            {"specialty": "dermatology"},
            {"category": "power_tool"},
        ]

        for _ in range(num_samples):
            # Random number of resources
            num_resources = random.randint(*num_resources_range)

            # Create random resources
            resources = []
            for i in range(num_resources):
                loc = random.choice(locations)
                caps = random.choice(capabilities_options)

                # Random schedule
                schedule = []
                for ts in random.sample(list(TimeSlot), random.randint(0, 4)):
                    schedule.append(ScheduleEntry(ts, random.choice(locations)))

                resources.append(Resource(
                    resource_id=f"R{i}",
                    current_location=loc,
                    schedule=schedule,
                    capabilities=caps
                ))

            # Create random request
            req_loc = random.choice(locations)
            req_time = random.choice(list(TimeSlot))
            req_caps = random.choice([{}, random.choice(capabilities_options)])

            request = Request(
                request_id="REQ",
                location=req_loc,
                time_slot=req_time,
                requirements=req_caps
            )

            # Get assignment from rule-based system
            assignment = self.rule_based_allocator.assign_resource(request, resources)

            if assignment:
                # Create training examples for all resources
                for resource in resources:
                    features = self.feature_extractor.extract_features(resource, request)

                    # Label: 0 for selected resource, 1 for alternatives, 2 for invalid
                    if resource.resource_id == assignment.resource_id:
                        label = 0.0
                    elif resource.resource_id in [a[0] for a in assignment.alternatives]:
                        # Get score from alternatives
                        for alt_id, alt_score in assignment.alternatives:
                            if alt_id == resource.resource_id:
                                label = alt_score - assignment.total_score + 0.1
                                break
                    else:
                        label = 10.0  # Invalid/rejected resources

                    all_features.append(features)
                    all_labels.append(label)

        return np.array(all_features), np.array(all_labels)

    def train(
        self,
        num_samples: int = 5000,
        epochs: int = 100,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        verbose: bool = True,
        seed: Optional[int] = 1234
    ):
        """Train the neural network on generated data"""
        if verbose:
            print("Generating training data...")

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        X, y = self.generate_training_data(num_samples, seed=seed)

        if verbose:
            print(f"Training data: {len(X)} samples")
            print(f"Feature dimension: {X.shape[1]}")

        # Convert to tensors
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).unsqueeze(1)

        # Create dataset and loader
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Training
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

        if verbose:
            print(f"\nTraining for {epochs} epochs...")

        for epoch in range(epochs):
            total_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                predictions = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if verbose and (epoch + 1) % 20 == 0:
                avg_loss = total_loss / len(loader)
                print(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

        self.is_trained = True
        if verbose:
            print("Training complete!")

    def assign_resource(
        self,
        request: Request,
        resources: List[Resource],
        top_n_alternatives: int = 3
    ) -> Optional[Assignment]:
        """
        Assign best resource using the trained model.

        Scores all resources and selects the one with lowest score.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        self.model.eval()
        candidates = []

        with torch.no_grad():
            for resource in resources:
                features = self.feature_extractor.extract_features(resource, request)
                features_tensor = torch.FloatTensor(features).unsqueeze(0)
                score = self.model(features_tensor).item()

                # Check hard constraints (availability and capability)
                is_available = resource.is_available_at(request.time_slot)
                cap_score = self.feature_extractor._compute_capability_score(resource, request)

                if is_available and cap_score == 1.0:
                    candidates.append({
                        'resource': resource,
                        'score': score,
                        'features': features
                    })

        if not candidates:
            return None

        # Sort by score (lower is better)
        candidates.sort(key=lambda x: x['score'])

        best = candidates[0]

        # Build score breakdown
        score_breakdown = {
            "ML Score": best['score'],
            "Distance Feature": best['features'][0],
            "Utilization Feature": best['features'][2]
        }

        # Generate reasoning
        reasoning = f"ML predicted score: {best['score']:.3f}"

        # Get alternatives
        alternatives = [
            (c['resource'].resource_id, c['score'])
            for c in candidates[1:top_n_alternatives + 1]
        ]

        return Assignment(
            request_id=request.request_id,
            resource_id=best['resource'].resource_id,
            total_score=best['score'],
            constraint_results=[],
            score_breakdown=score_breakdown,
            reasoning=reasoning,
            alternatives=alternatives
        )

    def batch_assign(
        self,
        requests: List[Request],
        resources: List[Resource]
    ) -> List[Optional[Assignment]]:
        """Assign multiple requests using ML model"""
        return [self.assign_resource(req, resources) for req in requests]


def compare_allocators():
    """Compare ML allocator with rule-based allocator on test cases"""
    print("=" * 70)
    print("Comparing ML Allocator vs Rule-Based Allocator")
    print("=" * 70)

    # Train the ML allocator
    ml_allocator = MLResourceAllocator(hidden_dim=32)
    ml_allocator.train(num_samples=3000, epochs=80, verbose=True)

    # Rule-based allocator
    rule_allocator = ResourceAllocator()

    print("\n" + "=" * 70)
    print("Running Test Cases")
    print("=" * 70)

    # Test Case 1: Basic assignment
    print("\n--- Test 1: Basic Assignment ---")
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

    rule_result = rule_allocator.assign_resource(request, [resource])
    ml_result = ml_allocator.assign_resource(request, [resource])

    print(f"Rule-based: {rule_result.resource_id if rule_result else 'None'}")
    print(f"ML-based:   {ml_result.resource_id if ml_result else 'None'}")
    print(f"Match: {'Yes' if (rule_result and ml_result and rule_result.resource_id == ml_result.resource_id) else 'No'}")

    # Test Case 2: Proximity preference
    print("\n--- Test 2: Proximity Preference ---")
    loc_request = Location("Request Location", 40.7128, -74.0060)
    loc_near = Location("Near Location", 40.7200, -74.0100)
    loc_far = Location("Far Location", 41.0000, -75.0000)

    resource_near = Resource(resource_id="R_Near", current_location=loc_near)
    resource_far = Resource(resource_id="R_Far", current_location=loc_far)

    request = Request(
        request_id="REQ1",
        location=loc_request,
        time_slot=TimeSlot.MONDAY_AM
    )

    rule_result = rule_allocator.assign_resource(request, [resource_near, resource_far])
    ml_result = ml_allocator.assign_resource(request, [resource_near, resource_far])

    print(f"Rule-based: {rule_result.resource_id if rule_result else 'None'} (score: {rule_result.total_score:.2f})")
    print(f"ML-based:   {ml_result.resource_id if ml_result else 'None'} (score: {ml_result.total_score:.3f})")
    print(f"Match: {'Yes' if (rule_result and ml_result and rule_result.resource_id == ml_result.resource_id) else 'No'}")

    # Test Case 3: Capability matching
    print("\n--- Test 3: Capability Matching ---")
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

    rule_result = rule_allocator.assign_resource(request, [resource_no_match, resource_match])
    ml_result = ml_allocator.assign_resource(request, [resource_no_match, resource_match])

    print(f"Rule-based: {rule_result.resource_id if rule_result else 'None'}")
    print(f"ML-based:   {ml_result.resource_id if ml_result else 'None'}")
    print(f"Match: {'Yes' if (rule_result and ml_result and rule_result.resource_id == ml_result.resource_id) else 'No'}")

    # Test Case 4: Multiple resources with mixed attributes
    print("\n--- Test 4: Multiple Resources (Complex) ---")
    locations = [
        Location("NYC", 40.7128, -74.0060),
        Location("Boston", 42.3601, -71.0589),
        Location("Philly", 39.9526, -75.1652),
        Location("DC", 38.9072, -77.0369),
    ]

    resources = [
        Resource("R1", locations[0], capabilities={"type": "cargo"}),
        Resource("R2", locations[1], capabilities={"type": "cargo"}),
        Resource("R3", locations[2], capabilities={"type": "cargo"},
                schedule=[ScheduleEntry(TimeSlot.MONDAY_AM, locations[2])]),
        Resource("R4", locations[3], capabilities={"type": "refrigerated"}),
    ]

    request = Request(
        request_id="REQ1",
        location=locations[0],  # NYC
        time_slot=TimeSlot.MONDAY_AM,
        requirements={"type": "cargo"}
    )

    rule_result = rule_allocator.assign_resource(request, resources)
    ml_result = ml_allocator.assign_resource(request, resources)

    print(f"Rule-based: {rule_result.resource_id if rule_result else 'None'} (score: {rule_result.total_score:.2f})")
    print(f"ML-based:   {ml_result.resource_id if ml_result else 'None'} (score: {ml_result.total_score:.3f})")
    print(f"Match: {'Yes' if (rule_result and ml_result and rule_result.resource_id == ml_result.resource_id) else 'No'}")

    if rule_result:
        print(f"  Rule alternatives: {rule_result.alternatives}")
    if ml_result:
        print(f"  ML alternatives:   {ml_result.alternatives}")

    # Test Case 5: Batch processing
    print("\n--- Test 5: Batch Processing ---")
    loc = Location("Test", 40.0, -74.0)
    resources = [Resource(f"R{i}", loc) for i in range(5)]
    requests = [
        Request(f"REQ{i}", loc, list(TimeSlot)[i % len(TimeSlot)])
        for i in range(5)
    ]

    rule_results = rule_allocator.batch_assign(requests, resources)
    ml_results = ml_allocator.batch_assign(requests, resources)

    matches = sum(1 for r, m in zip(rule_results, ml_results)
                  if r and m and r.resource_id == m.resource_id)

    print(f"Batch of 5 requests:")
    print(f"  Rule-based assigned: {sum(1 for r in rule_results if r)}")
    print(f"  ML-based assigned:   {sum(1 for r in ml_results if r)}")
    print(f"  Matching decisions:  {matches}/5")

    print("\n" + "=" * 70)
    print("Comparison Complete!")
    print("=" * 70)


if __name__ == "__main__":
    compare_allocators()
