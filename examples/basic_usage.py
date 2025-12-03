#!/usr/bin/env python3
"""
Basic usage example for tiered memory system
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os

# Import tiered memory system
try:
    import tiered_torch as tt
except ImportError as e:
    print(f"Error importing tiered_torch: {e}")
    print("Please install the package first: pip install -e .")
    exit(1)

# Simple neural network for demonstration
class SimpleNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

def main():
    print("=== Tiered Memory System Demo ===\n")
    
    # Configuration
    config = tt.TieredConfig()
    config.arena_size_gb = 64  # 64 GB virtual arena
    config.max_ram_gb = 2      # 2 GB RAM limit
    config.backing_file = "/tmp/tiered_arena.bin"
    config.eviction_policy = "CLOCK"
    config.enable_prefetch = True
    config.prefetch_depth = 4
    
    print("1. Initializing tiered memory system...")
    success = tt.initialize(config)
    if not success:
        print("Failed to initialize tiered memory system")
        return
    
    print("✓ Tiered memory system initialized successfully\n")
    
    # Model parameters
    input_size = 1000
    hidden_size = 2000
    num_classes = 10
    batch_size = 32
    num_batches = 100
    
    print("2. Creating model with tiered memory...")
    print(f"   Model size: {input_size} -> {hidden_size} -> {hidden_size} -> {num_classes}")
    print(f"   Batch size: {batch_size}")
    print(f"   Number of batches: {num_batches}\n")
    
    # Create model
    model = SimpleNet(input_size, hidden_size, num_classes)
    
    # Create optimizer with tiered memory support
    optimizer = tt.optim.TieredAdam(model.parameters(), lr=1e-3)
    
    # Create loss function
    criterion = nn.CrossEntropyLoss()
    
    print("3. Starting training...")
    print("   (This will demonstrate page fault handling and memory management)\n")
    
    # Training loop
    start_time = time.time()
    step_times = []
    
    for batch_idx in range(num_batches):
        batch_start = time.time()
        
        # Create random data (in a real scenario, this would be your actual data)
        inputs = torch.randn(batch_size, input_size)
        targets = torch.randint(0, num_classes, (batch_size,))
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Update parameters
        optimizer.step()
        
        batch_time = time.time() - batch_start
        step_times.append(batch_time)
        
        if batch_idx % 10 == 0:
            print(f"   Batch {batch_idx:3d}/{num_batches} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Time: {batch_time:.3f}s")
            
            # Print memory stats every 20 batches
            if batch_idx % 20 == 0:
                print("\n   Memory Statistics:")
                tt.print_stats()
                print()
    
    total_time = time.time() - start_time
    avg_step_time = sum(step_times) / len(step_times)
    p95_step_time = sorted(step_times)[int(len(step_times) * 0.95)]
    
    print(f"\n4. Training completed!")
    print(f"   Total time: {total_time:.2f} seconds")
    print(f"   Average step time: {avg_step_time:.3f} seconds")
    print(f"   P95 step time: {p95_step_time:.3f} seconds")
    print(f"   Throughput: {num_batches / total_time:.2f} batches/second")
    
    print("\n5. Final memory statistics:")
    tt.print_stats()
    
    print("\n6. Memory management demonstrations:")
    
    # Demonstrate prefetching
    print("   - Prefetching model parameters...")
    for param in model.parameters():
        if tt.is_tiered(param):
            tt.prefetch(param)
    
    # Demonstrate eviction
    print("   - Evicting model parameters...")
    for param in model.parameters():
        if tt.is_tiered(param):
            tt.evict(param)
    
    # Sync memory
    print("   - Syncing dirty pages...")
    tt.sync()
    
    # Force garbage collection
    print("   - Forcing garbage collection...")
    tt.gc()
    
    print("\n7. Final statistics after operations:")
    tt.print_stats()
    
    print("\n=== Demo completed successfully! ===")
    print("\nKey features demonstrated:")
    print("✓ Transparent memory management")
    print("✓ Page fault handling")
    print("✓ Intelligent prefetching")
    print("✓ Efficient eviction policies")
    print("✓ Drop-in PyTorch integration")
    print("✓ Performance monitoring")

if __name__ == "__main__":
    main()