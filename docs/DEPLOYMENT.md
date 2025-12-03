# Deployment Guide

## System Requirements

### Hardware Requirements
- **CPU**: x86_64 architecture with AVX2 support
- **RAM**: Minimum 8 GB (16+ GB recommended)
- **Storage**: NVMe SSD with at least 512 GB free space
- **Network**: Optional, for distributed training scenarios

### Software Requirements
- **Operating System**: Linux kernel 5.8 or higher
- **Compiler**: GCC 9+ or Clang 10+
- **Python**: 3.8 or higher
- **PyTorch**: 2.0 or higher
- **CMake**: 3.16 or higher
- **liburing**: Latest version

### Kernel Configuration
The system requires specific kernel features:
- `CONFIG_USERFAULTFD=y`
- `CONFIG_IO_URING=y`
- `CONFIG_HUGETLBFS=y`
- `CONFIG_TRANSPARENT_HUGEPAGE=y`

Check kernel configuration:
```bash
zcat /proc/config.gz | grep -E "(USERFAULTFD|IO_URING|HUGETLB)"
```

## Installation

### Step 1: Install System Dependencies

#### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    liburing-dev \
    python3-dev \
    python3-pip \
    pkg-config \
    git
```

#### CentOS/RHEL
```bash
sudo yum install -y \
    gcc-c++ \
    cmake \
    liburing-devel \
    python3-devel \
    python3-pip \
    pkgconfig \
    git
```

### Step 2: Clone and Build

```bash
# Clone the repository
git clone https://github.com/tiered-memory/tiered-torch.git
cd tiered-torch

# Run the build script
./scripts/build.sh
```

### Step 3: Verify Installation

```bash
# Run the basic example
python3 examples/basic_usage.py

# Check metrics endpoint
curl http://localhost:8080/metrics
```

## Configuration

### Basic Configuration

Create a configuration file `tiered_config.yaml`:

```yaml
# Virtual arena configuration
arena_size_gb: 512
max_ram_gb: 4
backing_file: "/mnt/nvme0/tiered_arena.bin"

# Memory management
eviction_policy: "CLOCK"  # LRU, CLOCK, ADAPTIVE
enable_prefetch: true
prefetch_depth: 4

# Performance tuning
page_size: 4096
enable_hugepages: true
io_queue_depth: 1024

# Monitoring
enable_metrics: true
metrics_port: 8080
```

### Advanced Configuration

#### Memory Allocation
- `arena_size_gb`: Total virtual memory size (up to 512 GB)
- `max_ram_gb`: Maximum RAM usage before eviction starts
- `page_size`: Memory page size (4KB or 2MB for hugepages)

#### Eviction Policy
- `LRU`: Least Recently Used - simple but effective
- `CLOCK`: Approximate LRU with lower overhead
- `ADAPTIVE`: Dynamic policy based on access patterns

#### I/O Configuration
- `io_queue_depth`: Number of concurrent I/O operations
- `enable_async_io`: Use asynchronous I/O for better performance
- `io_batch_size`: Number of pages to process in batch

## Performance Tuning

### System-Level Optimizations

1. **Huge Pages**
```bash
# Enable transparent hugepages
echo always > /sys/kernel/mm/transparent_hugepage/enabled

# Set hugepage pool size
echo 2048 > /proc/sys/vm/nr_hugepages
```

2. **I/O Scheduler**
```bash
# Set NVMe device to none scheduler
echo none > /sys/block/nvme0n1/queue/scheduler

# Increase I/O queue depth
echo 1024 > /sys/block/nvme0n1/queue/nr_requests
```

3. **CPU Affinity**
```bash
# Pin pager threads to specific cores
taskset -c 0-3 ./your_application
```

### Application-Level Optimizations

1. **Batch Size Optimization**
```python
# Optimal batch size depends on model size and available memory
batch_size = 32  # Start with smaller batches
grad_accumulation_steps = 4  # Accumulate gradients
```

2. **Prefetch Configuration**
```python
# Tune prefetch depth based on access patterns
config.prefetch_depth = 8  # Increase for sequential access
config.prefetch_lookahead = 16  # Look ahead more pages
```

3. **Memory Layout**
```python
# Use contiguous memory layout for better performance
tensor = tiered_torch.empty(size, memory_format=torch.contiguous_format)
```

## Monitoring and Debugging

### Metrics Monitoring

1. **Prometheus Metrics**
```bash
# Access metrics endpoint
curl http://localhost:8080/metrics

# Use Prometheus for historical data
prometheus --config.file=prometheus.yml
```

2. **Grafana Dashboard**
```yaml
# Sample Grafana dashboard configuration
dashboard:
  title: "Tiered Memory System"
  panels:
    - title: "Page Fault Rate"
      targets:
        - expr: rate(tiered_page_faults_total[5m])
    - title: "Memory Usage"
      targets:
        - expr: tiered_memory_pages
```

### Performance Analysis

1. **Profiling**
```bash
# Use perf for kernel-level profiling
perf record -e page-faults ./your_application
perf report

# Use strace for system call analysis
strace -e userfaultfd ./your_application
```

2. **Memory Analysis**
```python
# Built-in profiling tools
import tiered_torch as tt

# Print memory statistics
tt.print_stats()

# Force garbage collection
tt.gc()

# Prefetch specific tensors
for param in model.parameters():
    tt.prefetch(param)
```

## Troubleshooting

### Common Issues

1. **Permission Denied**
```bash
# Fix file permissions
sudo chmod 666 /mnt/nvme0/tiered_arena.bin

# Or run with appropriate permissions
sudo ./your_application
```

2. **Out of Memory**
```bash
# Increase virtual memory limits
ulimit -v unlimited

# Check available disk space
df -h /mnt/nvme0
```

3. **Performance Degradation**
```bash
# Check system load
top -H

# Monitor I/O statistics
iostat -x 1

# Check page fault rate
cat /proc/vmstat | grep pgfault
```

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Enable verbose mode in configuration
config.enable_debug = True
config.log_level = "DEBUG"
```

## Production Deployment

### Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM ubuntu:22.04

# Install dependencies
RUN apt-get update && apt-get install -y \
    build-essential cmake liburing-dev python3 python3-pip

# Copy application
COPY . /app
WORKDIR /app

# Build and install
RUN pip install -e .

# Expose metrics port
EXPOSE 8080

# Run application
CMD ["python3", "your_application.py"]
```

### Kubernetes Deployment

Create `deployment.yaml`:
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: tiered-memory-app
spec:
  replicas: 1
  selector:
    matchLabels:
      app: tiered-memory
  template:
    metadata:
      labels:
        app: tiered-memory
    spec:
      containers:
      - name: app
        image: tiered-memory:latest
        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
          limits:
            memory: "16Gi"
            cpu: "8"
        volumeMounts:
        - name: nvme-storage
          mountPath: /mnt/nvme0
      volumes:
      - name: nvme-storage
        persistentVolumeClaim:
          claimName: nvme-pvc
```

### Scaling Considerations

1. **Horizontal Scaling**
   - Use distributed training frameworks (Horovod, DDP)
   - Each node manages its own tiered memory
   - Coordinate through parameter servers

2. **Vertical Scaling**
   - Increase NVMe storage for larger models
   - Add more RAM for better performance
   - Use faster NVMe devices (PCIe 4.0/5.0)

## Security Considerations

1. **File Permissions**
   - Secure backing file location
   - Set appropriate umask
   - Use encrypted storage for sensitive data

2. **Network Security**
   - Secure metrics endpoint
   - Use authentication for monitoring
   - Encrypt inter-node communication

3. **Resource Limits**
   - Set memory limits
   - Use cgroups for resource control
   - Monitor for resource exhaustion

## Maintenance

### Regular Tasks

1. **Performance Monitoring**
   - Check metrics daily
   - Monitor disk usage
   - Review performance trends

2. **System Updates**
   - Update kernel for new features
   - Upgrade dependencies
   - Apply security patches

3. **Capacity Planning**
   - Monitor growth trends
   - Plan storage expansion
   - Optimize for new workloads

### Backup and Recovery

1. **Configuration Backup**
```bash
# Backup configuration
cp tiered_config.yaml /backup/location/

# Backup monitoring data
cp -r prometheus_data /backup/location/
```

2. **Disaster Recovery**
```bash
# Restore from backup
cp /backup/location/tiered_config.yaml .
cp -r /backup/location/prometheus_data .

# Restart services
systemctl restart tiered-memory
```

## Support

For issues and questions:
- GitHub Issues: https://github.com/tiered-memory/tiered-torch/issues
- Documentation: https://tiered-memory.readthedocs.io
- Community: https://discord.gg/tiered-memory