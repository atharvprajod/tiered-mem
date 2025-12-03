"""
Prometheus metrics collection for tiered memory system
"""

import time
import threading
from typing import Dict, Any, Optional
from prometheus_client import Counter, Histogram, Gauge, start_http_server, REGISTRY

class PrometheusMetrics:
    """
    Prometheus metrics collector for tiered memory system.
    
    This class provides a comprehensive set of metrics for monitoring
    the performance and behavior of the tiered memory system.
    """
    
    def __init__(self, port: int = 8080):
        self.port = port
        self.server_thread = None
        self.running = False
        
        # Define metrics
        self.page_faults_total = Counter(
            'tiered_page_faults_total',
            'Total number of page faults',
            ['type']  # major, minor
        )
        
        self.page_faults_latency = Histogram(
            'tiered_page_faults_latency_seconds',
            'Page fault latency in seconds',
            ['type']  # major, minor
        )
        
        self.memory_pages = Gauge(
            'tiered_memory_pages',
            'Number of memory pages by state',
            ['state']  # resident, disk, inflight, unmapped
        )
        
        self.memory_bytes = Gauge(
            'tiered_memory_bytes',
            'Memory usage in bytes',
            ['type']  # allocated, reserved, dirty
        )
        
        self.io_operations_total = Counter(
            'tiered_io_operations_total',
            'Total number of I/O operations',
            ['operation', 'status']  # read/write, success/error
        )
        
        self.io_latency = Histogram(
            'tiered_io_latency_seconds',
            'I/O operation latency in seconds',
            ['operation']  # read, write
        )
        
        self.evictions_total = Counter(
            'tiered_evictions_total',
            'Total number of page evictions',
            ['policy']  # lru, clock, adaptive
        )
        
        self.prefetches_total = Counter(
            'tiered_prefetches_total',
            'Total number of prefetch operations',
            ['result']  # hit, miss
        )
        
        self.training_metrics = Gauge(
            'tiered_training_metrics',
            'Training performance metrics',
            ['metric']  # step_time, throughput, memory_efficiency
        )
        
        self.memory_efficiency = Gauge(
            'tiered_memory_efficiency_ratio',
            'Memory efficiency ratio',
            ['type']  # hit_ratio, resident_ratio
        )
        
        # Start metrics server
        self.start_server()
    
    def start_server(self):
        """Start the Prometheus metrics HTTP server."""
        if self.server_thread is None or not self.server_thread.is_alive():
            self.server_thread = threading.Thread(
                target=start_http_server,
                args=(self.port,),
                daemon=True
            )
            self.server_thread.start()
            self.running = True
    
    def stop_server(self):
        """Stop the Prometheus metrics server."""
        self.running = False
        # Note: prometheus_client doesn't provide a clean way to stop the server
        # The thread will be daemonized and will exit when main program exits
    
    def record_page_fault(self, fault_type: str, latency_seconds: float):
        """Record a page fault event.
        
        Args:
            fault_type: Type of page fault ('major' or 'minor')
            latency_seconds: Time taken to handle the fault
        """
        self.page_faults_total.labels(type=fault_type).inc()
        self.page_faults_latency.labels(type=fault_type).observe(latency_seconds)
    
    def record_memory_pages(self, resident: int, disk: int, inflight: int, unmapped: int):
        """Record memory page statistics.
        
        Args:
            resident: Number of pages resident in RAM
            disk: Number of pages on disk
            inflight: Number of pages being transferred
            unmapped: Number of unmapped pages
        """
        self.memory_pages.labels(state='resident').set(resident)
        self.memory_pages.labels(state='disk').set(disk)
        self.memory_pages.labels(state='inflight').set(inflight)
        self.memory_pages.labels(state='unmapped').set(unmapped)
    
    def record_memory_usage(self, allocated: int, reserved: int, dirty: int):
        """Record memory usage statistics.
        
        Args:
            allocated: Number of bytes allocated
            reserved: Number of bytes reserved
            dirty: Number of dirty bytes
        """
        self.memory_bytes.labels(type='allocated').set(allocated)
        self.memory_bytes.labels(type='reserved').set(reserved)
        self.memory_bytes.labels(type='dirty').set(dirty)
    
    def record_io_operation(self, operation: str, success: bool, latency_seconds: float):
        """Record an I/O operation.
        
        Args:
            operation: Type of I/O operation ('read' or 'write')
            success: Whether the operation succeeded
            latency_seconds: Time taken for the operation
        """
        status = 'success' if success else 'error'
        self.io_operations_total.labels(operation=operation, status=status).inc()
        self.io_latency.labels(operation=operation).observe(latency_seconds)
    
    def record_eviction(self, policy: str):
        """Record a page eviction.
        
        Args:
            policy: Eviction policy used ('lru', 'clock', or 'adaptive')
        """
        self.evictions_total.labels(policy=policy).inc()
    
    def record_prefetch(self, result: str):
        """Record a prefetch operation.
        
        Args:
            result: Result of prefetch ('hit' or 'miss')
        """
        self.prefetches_total.labels(result=result).inc()
    
    def record_training_metric(self, metric_name: str, value: float):
        """Record a training performance metric.
        
        Args:
            metric_name: Name of the metric ('step_time', 'throughput', etc.)
            value: Value of the metric
        """
        self.training_metrics.labels(metric=metric_name).set(value)
    
    def record_memory_efficiency(self, efficiency_type: str, ratio: float):
        """Record memory efficiency ratio.
        
        Args:
            efficiency_type: Type of efficiency ('hit_ratio', 'resident_ratio')
            ratio: Efficiency ratio (0.0 to 1.0)
        """
        self.memory_efficiency.labels(type=efficiency_type).set(ratio)
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics values.
        
        Returns:
            Dictionary of current metric values
        """
        metrics = {}
        
        # Get counter values
        for metric in REGISTRY.collect():
            for sample in metric.samples:
                name = sample.name
                labels = sample.labels
                value = sample.value
                
                if labels:
                    key = f"{name}{labels}"
                else:
                    key = name
                
                metrics[key] = value
        
        return metrics

# Global metrics instance
_global_metrics = None

def get_metrics(port: int = 8080) -> PrometheusMetrics:
    """Get the global Prometheus metrics instance.
    
    Args:
        port: Port for the metrics server
        
    Returns:
        PrometheusMetrics instance
    """
    global _global_metrics
    if _global_metrics is None:
        _global_metrics = PrometheusMetrics(port)
    return _global_metrics