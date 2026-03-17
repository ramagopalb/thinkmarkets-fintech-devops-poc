"""Tests for ELK Observability Stack — Elasticsearch, Logstash, Tracing, Datadog."""
import pytest
import time
from elk_observability import (
    IndexHealth, ShardState, TraceSeverity,
    ElasticsearchIndex, ElasticsearchNode, ElasticsearchCluster,
    LogstashPipeline, OpenTelemetrySpan, DistributedTracer,
    DatadogMetricAggregator, ELKObservabilityStack,
)


def make_index(name="logs-app-2026.03", primary=3, replicas=1,
               docs=1_000_000, size_bytes=500 * 1024 * 1024,
               health=IndexHealth.GREEN):
    return ElasticsearchIndex(
        name=name,
        primary_shards=primary,
        replica_shards=replicas,
        document_count=docs,
        store_size_bytes=size_bytes,
        health=health,
    )


def make_node(node_id="node-1", roles=None, heap=50.0, disk=60.0, cpu=30.0):
    return ElasticsearchNode(
        node_id=node_id,
        host=f"{node_id}.es.internal",
        role=roles or ["master", "data", "ingest"],
        heap_used_pct=heap,
        disk_used_pct=disk,
        cpu_pct=cpu,
    )


def make_span(trace_id="trace-abc", span_id="span-1", service="order-service",
              operation="POST /orders", parent=None, severity=TraceSeverity.INFO,
              duration_ms=50.0):
    now = time.time()
    return OpenTelemetrySpan(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent,
        service=service,
        operation=operation,
        start_time=now,
        end_time=now + duration_ms / 1000,
        severity=severity,
    )


class TestElasticsearchIndex:
    def test_shard_count(self):
        idx = make_index(primary=3, replicas=1)
        assert idx.shard_count() == 6

    def test_avg_doc_size(self):
        idx = make_index(docs=1000, size_bytes=1_000_000)
        assert idx.avg_doc_size_bytes() == pytest.approx(1000.0)

    def test_avg_doc_size_no_docs(self):
        idx = make_index(docs=0)
        assert idx.avg_doc_size_bytes() == 0.0

    def test_index_id_deterministic(self):
        idx1 = ElasticsearchIndex("idx", 3, 1, created_at=1000.0)
        idx2 = ElasticsearchIndex("idx", 3, 1, created_at=1000.0)
        assert idx1.index_id() == idx2.index_id()


class TestElasticsearchNode:
    def test_healthy_node(self):
        node = make_node()
        assert node.is_healthy() is True

    def test_high_heap_unhealthy(self):
        node = make_node(heap=90.0)
        assert node.is_healthy() is False

    def test_high_disk_unhealthy(self):
        node = make_node(disk=95.0)
        assert node.is_healthy() is False

    def test_has_role(self):
        node = make_node(roles=["master", "data"])
        assert node.has_role("master") is True
        assert node.has_role("ingest") is False


class TestElasticsearchCluster:
    def test_cluster_health_green(self):
        cluster = ElasticsearchCluster("prod-cluster")
        cluster.add_node(make_node("n1"))
        cluster.create_index(make_index(health=IndexHealth.GREEN))
        health = cluster.cluster_health()
        assert health["status"] == "green"

    def test_cluster_health_red_with_red_index(self):
        cluster = ElasticsearchCluster("prod-cluster")
        cluster.add_node(make_node("n1"))
        cluster.create_index(make_index(health=IndexHealth.RED))
        health = cluster.cluster_health()
        assert health["status"] == "red"
        assert len(health["red_indices"]) > 0

    def test_total_document_count(self):
        cluster = ElasticsearchCluster("prod-cluster")
        cluster.create_index(make_index(name="idx-1", docs=1000))
        cluster.create_index(make_index(name="idx-2", docs=2000))
        health = cluster.cluster_health()
        assert health["total_documents"] == 3000

    def test_index_rollover_creates_new_index(self):
        cluster = ElasticsearchCluster("prod-cluster")
        idx = make_index(name="app-logs-000001", docs=6_000_000)
        idx.rollover_alias = "app-logs"
        cluster.create_index(idx)
        new_name = cluster.index_rollover("app-logs", max_docs=5_000_000)
        assert new_name is not None
        assert new_name in cluster.indices

    def test_index_rollover_no_action_under_limit(self):
        cluster = ElasticsearchCluster("prod-cluster")
        idx = make_index(name="app-logs-000001", docs=100)
        idx.rollover_alias = "app-logs"
        cluster.create_index(idx)
        result = cluster.index_rollover("app-logs", max_docs=5_000_000)
        assert result is None

    def test_shard_allocation_report_keys(self):
        cluster = ElasticsearchCluster("prod-cluster")
        node = make_node("n1")
        node.shard_count = 15
        cluster.add_node(node)
        cluster.create_index(make_index(primary=3, replicas=1))
        report = cluster.shard_allocation_report()
        assert "total_shards" in report
        assert "avg_shards_per_node" in report


class TestLogstashPipeline:
    def test_throughput_estimate(self):
        pipeline = LogstashPipeline(
            "kafka-to-es", "kafka", ["grok", "mutate"], ["elasticsearch"],
            batch_size=500, batch_delay_ms=100, workers=4
        )
        # 4 workers * 500 batch_size * (1000/100) = 20000
        assert pipeline.throughput_estimate() == pytest.approx(20000.0)

    def test_not_saturated_at_zero(self):
        pipeline = LogstashPipeline(
            "p1", "kafka", [], ["es"],
            batch_size=1000, batch_delay_ms=50, workers=2
        )
        pipeline.events_per_second = 0
        assert pipeline.is_saturated() is False

    def test_saturated_when_near_capacity(self):
        pipeline = LogstashPipeline(
            "p1", "kafka", [], ["es"],
            batch_size=1000, batch_delay_ms=1000, workers=1
        )
        pipeline.events_per_second = 950  # 95% of 1000
        assert pipeline.is_saturated() is True

    def test_pipeline_config_structure(self):
        pipeline = LogstashPipeline("p1", "kafka", ["grok"], ["elasticsearch"])
        config = pipeline.pipeline_config()
        assert config["pipeline.id"] == "p1"
        assert "input" in config
        assert "filter" in config
        assert "output" in config


class TestOpenTelemetrySpan:
    def test_duration_ms(self):
        now = time.time()
        span = OpenTelemetrySpan(
            trace_id="t1", span_id="s1", parent_span_id=None,
            service="svc", operation="op",
            start_time=now, end_time=now + 0.1,
        )
        assert span.duration_ms() == pytest.approx(100.0, abs=1.0)

    def test_is_root(self):
        span = make_span(parent=None)
        assert span.is_root() is True

    def test_is_not_root(self):
        span = make_span(parent="parent-span-id")
        assert span.is_root() is False

    def test_is_error(self):
        span = make_span(severity=TraceSeverity.ERROR)
        assert span.is_error() is True

    def test_info_is_not_error(self):
        span = make_span(severity=TraceSeverity.INFO)
        assert span.is_error() is False


class TestDistributedTracer:
    def test_record_and_retrieve_span(self):
        tracer = DistributedTracer()
        span = make_span(trace_id="trace-1")
        tracer.record_span(span)
        spans = tracer.get_trace("trace-1")
        assert len(spans) == 1

    def test_trace_summary_keys(self):
        tracer = DistributedTracer()
        root = make_span(trace_id="t1", span_id="root", parent=None)
        child = make_span(trace_id="t1", span_id="child", parent="root",
                          service="db-service")
        tracer.record_span(root)
        tracer.record_span(child)
        summary = tracer.trace_summary("t1")
        assert summary is not None
        assert summary["total_spans"] == 2
        assert len(summary["services_involved"]) == 2

    def test_trace_summary_none_for_unknown(self):
        tracer = DistributedTracer()
        assert tracer.trace_summary("nonexistent") is None

    def test_error_count_in_summary(self):
        tracer = DistributedTracer()
        tracer.record_span(make_span(trace_id="t1", span_id="s1",
                                     severity=TraceSeverity.ERROR))
        summary = tracer.trace_summary("t1")
        assert summary["error_count"] == 1
        assert summary["has_errors"] is True

    def test_p99_latency(self):
        tracer = DistributedTracer()
        for i in range(100):
            span = make_span(trace_id=f"t{i}", span_id=f"s{i}",
                              service="api", operation="GET /health",
                              duration_ms=float(i + 1))
            tracer.record_span(span)
        p99 = tracer.p99_latency("api", "GET /health")
        assert p99 >= 95.0  # 99th percentile of 1-100ms range


class TestDatadogMetricAggregator:
    def test_record_and_query_metric(self):
        dd = DatadogMetricAggregator()
        dd.record_metric("cpu.utilisation", 45.0)
        dd.record_metric("cpu.utilisation", 55.0)
        result = dd.query_metric("cpu.utilisation")
        assert result["avg"] == pytest.approx(50.0)
        assert result["min"] == pytest.approx(45.0)
        assert result["max"] == pytest.approx(55.0)

    def test_query_empty_metric(self):
        dd = DatadogMetricAggregator()
        result = dd.query_metric("nonexistent")
        assert result["count"] == 0

    def test_create_monitor(self):
        dd = DatadogMetricAggregator()
        monitor = dd.create_monitor("High CPU", "cpu.utilisation", 80.0)
        assert monitor["threshold"] == 80.0
        assert monitor["state"] == "ok"

    def test_evaluate_monitors_triggers(self):
        dd = DatadogMetricAggregator()
        dd.create_monitor("High metric", "my_metric", 50.0)
        for _ in range(5):
            dd.record_metric("my_metric", 90.0)
        triggered = dd.evaluate_monitors()
        assert len(triggered) == 1

    def test_evaluate_monitors_no_trigger(self):
        dd = DatadogMetricAggregator()
        dd.create_monitor("Low threshold", "my_metric2", 200.0)
        dd.record_metric("my_metric2", 10.0)
        triggered = dd.evaluate_monitors()
        assert len(triggered) == 0


class TestELKObservabilityStack:
    def test_add_pipeline_and_ingest(self):
        stack = ELKObservabilityStack("production")
        pipeline = LogstashPipeline(
            "kafka-ingest", "kafka", ["grok"], ["elasticsearch"],
            batch_size=100, batch_delay_ms=50, workers=2
        )
        stack.add_pipeline(pipeline)
        result = stack.ingest_event("kafka-ingest", {"log": "test"})
        assert result is True

    def test_ingest_unknown_pipeline_returns_false(self):
        stack = ELKObservabilityStack("production")
        result = stack.ingest_event("nonexistent", {})
        assert result is False

    def test_record_trace_adds_metrics(self):
        stack = ELKObservabilityStack("production")
        span = make_span(trace_id="t1", service="api", operation="POST /trade")
        stack.record_trace(span)
        metric = stack.datadog.query_metric("trace.api.POST /trade.duration_ms")
        assert metric["count"] >= 1

    def test_platform_health_structure(self):
        stack = ELKObservabilityStack("production")
        stack.elasticsearch.add_node(make_node("n1"))
        health = stack.platform_health()
        assert "elasticsearch" in health
        assert "environment" in health
        assert health["environment"] == "production"

    def test_kibana_dashboard_config(self):
        stack = ELKObservabilityStack("production")
        config = stack.generate_kibana_dashboard_config("Trading Overview")
        assert config["title"] == "Trading Overview"
        assert len(config["panels"]) > 0
        assert "auto_refresh" in config
