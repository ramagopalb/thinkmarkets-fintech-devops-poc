"""
ELK Stack Observability Platform with Datadog APM and OpenTelemetry
Simulates Elasticsearch cluster management, Logstash transformation pipelines,
Kibana dashboard generation, distributed tracing, and Datadog metric integration.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import time
import math


class IndexHealth(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


class ShardState(Enum):
    STARTED = "started"
    RELOCATING = "relocating"
    INITIALIZING = "initializing"
    UNASSIGNED = "unassigned"


class TraceSeverity(Enum):
    DEBUG = "debug"
    INFO = "info"
    WARN = "warn"
    ERROR = "error"
    FATAL = "fatal"


@dataclass
class ElasticsearchIndex:
    name: str
    primary_shards: int
    replica_shards: int
    document_count: int = 0
    store_size_bytes: int = 0
    health: IndexHealth = IndexHealth.GREEN
    created_at: float = field(default_factory=time.time)
    ilm_policy: Optional[str] = None
    rollover_alias: Optional[str] = None

    def shard_count(self) -> int:
        return self.primary_shards * (1 + self.replica_shards)

    def avg_doc_size_bytes(self) -> float:
        if self.document_count == 0:
            return 0.0
        return self.store_size_bytes / self.document_count

    def index_id(self) -> str:
        return hashlib.md5(f"{self.name}{self.created_at}".encode()).hexdigest()[:12]


@dataclass
class ElasticsearchNode:
    node_id: str
    host: str
    role: List[str]  # master, data, ingest, coordinating
    heap_used_pct: float = 0.0
    disk_used_pct: float = 0.0
    cpu_pct: float = 0.0
    shard_count: int = 0
    is_master: bool = False

    def is_healthy(self) -> bool:
        return (
            self.heap_used_pct < 85.0 and
            self.disk_used_pct < 90.0 and
            self.cpu_pct < 95.0
        )

    def has_role(self, role: str) -> bool:
        return role in self.role


class ElasticsearchCluster:
    """Manages ES cluster state, index lifecycle, and shard allocation."""

    def __init__(self, cluster_name: str):
        self.cluster_name = cluster_name
        self.nodes: Dict[str, ElasticsearchNode] = {}
        self.indices: Dict[str, ElasticsearchIndex] = {}

    def add_node(self, node: ElasticsearchNode) -> None:
        self.nodes[node.node_id] = node

    def create_index(self, index: ElasticsearchIndex) -> None:
        self.indices[index.name] = index

    def cluster_health(self) -> Dict:
        total_nodes = len(self.nodes)
        healthy_nodes = sum(1 for n in self.nodes.values() if n.is_healthy())

        red_indices = [name for name, idx in self.indices.items()
                       if idx.health == IndexHealth.RED]
        yellow_indices = [name for name, idx in self.indices.items()
                          if idx.health == IndexHealth.YELLOW]

        if red_indices:
            overall_health = IndexHealth.RED
        elif yellow_indices:
            overall_health = IndexHealth.YELLOW
        else:
            overall_health = IndexHealth.GREEN

        total_docs = sum(idx.document_count for idx in self.indices.values())
        total_bytes = sum(idx.store_size_bytes for idx in self.indices.values())

        return {
            "cluster_name": self.cluster_name,
            "status": overall_health.value,
            "total_nodes": total_nodes,
            "healthy_nodes": healthy_nodes,
            "total_indices": len(self.indices),
            "red_indices": red_indices,
            "yellow_indices": yellow_indices,
            "total_documents": total_docs,
            "store_size_gb": round(total_bytes / (1024 ** 3), 2),
        }

    def index_rollover(self, alias: str, max_docs: int = 5_000_000,
                       max_size_gb: float = 50.0) -> Optional[str]:
        matching = [
            idx for idx in self.indices.values()
            if idx.rollover_alias == alias
        ]
        if not matching:
            return None

        latest = max(matching, key=lambda i: i.created_at)
        needs_rollover = (
            latest.document_count >= max_docs or
            latest.store_size_bytes >= max_size_gb * 1024 ** 3
        )

        if needs_rollover:
            new_name = f"{alias}-{int(time.time())}"
            new_index = ElasticsearchIndex(
                name=new_name,
                primary_shards=latest.primary_shards,
                replica_shards=latest.replica_shards,
                rollover_alias=alias,
                ilm_policy=latest.ilm_policy,
            )
            self.create_index(new_index)
            return new_name
        return None

    def shard_allocation_report(self) -> Dict:
        data_nodes = [n for n in self.nodes.values() if n.has_role("data")]
        if not data_nodes:
            return {"error": "No data nodes found"}

        total_shards = sum(idx.shard_count() for idx in self.indices.values())
        avg_shards = total_shards / max(len(data_nodes), 1)
        actual_shards = [n.shard_count for n in data_nodes]

        if actual_shards:
            imbalance = max(actual_shards) - min(actual_shards)
        else:
            imbalance = 0

        return {
            "total_shards": total_shards,
            "data_nodes": len(data_nodes),
            "avg_shards_per_node": round(avg_shards, 1),
            "max_shards_on_node": max(actual_shards, default=0),
            "min_shards_on_node": min(actual_shards, default=0),
            "imbalance": imbalance,
            "rebalance_needed": imbalance > avg_shards * 0.2,
        }


@dataclass
class LogstashPipeline:
    pipeline_id: str
    input_type: str  # kafka, beats, syslog, http
    filter_chain: List[str]  # grok, mutate, geoip, fingerprint, drop
    output_targets: List[str]  # elasticsearch, datadog, s3
    batch_size: int = 1000
    batch_delay_ms: int = 50
    workers: int = 4
    events_per_second: float = 0.0

    def throughput_estimate(self) -> float:
        return self.workers * self.batch_size * (1000 / max(self.batch_delay_ms, 1))

    def is_saturated(self) -> bool:
        return self.events_per_second >= self.throughput_estimate() * 0.85

    def pipeline_config(self) -> Dict:
        return {
            "pipeline.id": self.pipeline_id,
            "pipeline.workers": self.workers,
            "pipeline.batch.size": self.batch_size,
            "pipeline.batch.delay": self.batch_delay_ms,
            "input": {"type": self.input_type},
            "filter": self.filter_chain,
            "output": self.output_targets,
        }


@dataclass
class OpenTelemetrySpan:
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    service: str
    operation: str
    start_time: float
    end_time: float
    severity: TraceSeverity = TraceSeverity.INFO
    attributes: Dict = field(default_factory=dict)
    events: List[Dict] = field(default_factory=list)

    def duration_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000

    def is_error(self) -> bool:
        return self.severity in {TraceSeverity.ERROR, TraceSeverity.FATAL}

    def is_root(self) -> bool:
        return self.parent_span_id is None


class DistributedTracer:
    """OpenTelemetry-compatible distributed tracing."""

    def __init__(self):
        self.traces: Dict[str, List[OpenTelemetrySpan]] = {}

    def record_span(self, span: OpenTelemetrySpan) -> None:
        self.traces.setdefault(span.trace_id, []).append(span)

    def get_trace(self, trace_id: str) -> List[OpenTelemetrySpan]:
        spans = self.traces.get(trace_id, [])
        return sorted(spans, key=lambda s: s.start_time)

    def trace_summary(self, trace_id: str) -> Optional[Dict]:
        spans = self.get_trace(trace_id)
        if not spans:
            return None

        root_spans = [s for s in spans if s.is_root()]
        root = root_spans[0] if root_spans else spans[0]

        error_spans = [s for s in spans if s.is_error()]
        services = set(s.service for s in spans)

        return {
            "trace_id": trace_id,
            "total_spans": len(spans),
            "services_involved": sorted(services),
            "total_duration_ms": round(root.duration_ms(), 2),
            "error_count": len(error_spans),
            "has_errors": len(error_spans) > 0,
            "root_operation": f"{root.service}/{root.operation}",
        }

    def p99_latency(self, service: str, operation: str) -> float:
        durations = [
            s.duration_ms() for spans in self.traces.values()
            for s in spans
            if s.service == service and s.operation == operation
        ]
        if not durations:
            return 0.0
        durations.sort()
        idx = math.ceil(len(durations) * 0.99) - 1
        return round(durations[max(0, idx)], 2)


class DatadogMetricAggregator:
    """Aggregates infrastructure metrics for Datadog APM integration."""

    def __init__(self):
        self.metrics: Dict[str, List[Tuple[float, float]]] = {}  # name -> [(timestamp, value)]
        self.monitors: List[Dict] = []

    def record_metric(self, name: str, value: float, timestamp: Optional[float] = None) -> None:
        if timestamp is None:
            timestamp = time.time()
        self.metrics.setdefault(name, []).append((timestamp, value))

    def query_metric(self, name: str, window_seconds: int = 300) -> Dict:
        series = self.metrics.get(name, [])
        cutoff = time.time() - window_seconds
        recent = [(ts, v) for ts, v in series if ts >= cutoff]

        if not recent:
            return {"name": name, "count": 0}

        values = [v for _, v in recent]
        return {
            "name": name,
            "count": len(values),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "avg": round(sum(values) / len(values), 4),
            "p95": round(sorted(values)[int(len(values) * 0.95)], 4),
        }

    def create_monitor(self, name: str, query: str, threshold: float,
                       severity: str = "warning") -> Dict:
        monitor = {
            "id": hashlib.md5(name.encode()).hexdigest()[:8],
            "name": name,
            "query": query,
            "threshold": threshold,
            "severity": severity,
            "created_at": time.time(),
            "state": "ok",
        }
        self.monitors.append(monitor)
        return monitor

    def evaluate_monitors(self) -> List[Dict]:
        triggered = []
        for monitor in self.monitors:
            metric_name = monitor["query"].split("(")[-1].rstrip(")")
            stats = self.query_metric(metric_name)
            if stats.get("avg", 0) > monitor["threshold"]:
                triggered.append({
                    **monitor,
                    "current_value": stats.get("avg", 0),
                    "state": "alert",
                })
        return triggered


class ELKObservabilityStack:
    """Unified ELK + Datadog + OpenTelemetry observability platform."""

    def __init__(self, environment: str = "production"):
        self.environment = environment
        self.elasticsearch = ElasticsearchCluster(f"elk-{environment}")
        self.pipelines: Dict[str, LogstashPipeline] = {}
        self.tracer = DistributedTracer()
        self.datadog = DatadogMetricAggregator()

    def add_pipeline(self, pipeline: LogstashPipeline) -> None:
        self.pipelines[pipeline.pipeline_id] = pipeline

    def ingest_event(self, pipeline_id: str, event: Dict) -> bool:
        pipeline = self.pipelines.get(pipeline_id)
        if not pipeline:
            return False
        pipeline.events_per_second += 1
        return True

    def record_trace(self, span: OpenTelemetrySpan) -> None:
        self.tracer.record_span(span)
        self.datadog.record_metric(
            f"trace.{span.service}.{span.operation}.duration_ms",
            span.duration_ms(),
        )
        if span.is_error():
            self.datadog.record_metric(
                f"trace.{span.service}.error_count", 1.0
            )

    def platform_health(self) -> Dict:
        es_health = self.elasticsearch.cluster_health()
        saturated_pipelines = [
            p.pipeline_id for p in self.pipelines.values() if p.is_saturated()
        ]
        triggered_monitors = self.datadog.evaluate_monitors()

        return {
            "environment": self.environment,
            "elasticsearch": es_health,
            "logstash_pipelines": len(self.pipelines),
            "saturated_pipelines": saturated_pipelines,
            "active_monitors": len(self.datadog.monitors),
            "triggered_monitors": len(triggered_monitors),
            "traced_transactions": sum(
                len(spans) for spans in self.tracer.traces.values()
            ),
        }

    def generate_kibana_dashboard_config(self, title: str) -> Dict:
        return {
            "title": title,
            "environment": self.environment,
            "panels": [
                {"type": "metric", "title": "Cluster Status", "query": "cluster.health"},
                {"type": "line", "title": "Indexing Rate (docs/s)", "query": "es.indexing.rate"},
                {"type": "bar", "title": "Log Volume by Service", "query": "logstash.events.in"},
                {"type": "heatmap", "title": "Error Rate by Service", "query": "trace.*.error_count"},
                {"type": "table", "title": "Top Slow Traces (p99 > 1s)", "query": "trace.p99 > 1000"},
                {"type": "gauge", "title": "Datadog APM Coverage", "query": "apm.coverage_pct"},
            ],
            "auto_refresh": "30s",
            "time_range": "last 1h",
        }
