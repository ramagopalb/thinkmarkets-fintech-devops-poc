"""Tests for TradingSREPlatform — incidents, runbooks, SLO tracking, capacity planning."""
import pytest
import time
from trading_sre import (
    IncidentSeverity, IncidentState, RunbookStatus, SloWindow,
    TradingIncident, RunbookStep, AutomatedRunbook, SloTracker,
    CapacityPlanner, OnCallEscalationManager, TradingSREPlatform,
)


def make_incident(title="Kafka latency spike", severity=IncidentSeverity.SEV2,
                   services=None, revenue=1000.0):
    return TradingIncident(
        incident_id="INC-TEST01",
        title=title,
        severity=severity,
        affected_services=services or ["kafka", "order-service"],
        revenue_impact_per_minute=revenue,
    )


def make_runbook(runbook_id="rb-kafka-restart", auto_steps=1):
    steps = [
        RunbookStep("s1", "Check broker health", "kafka-topics.sh --list", timeout_seconds=30),
        RunbookStep("s2", "Rolling restart", "kubectl rollout restart deployment/kafka",
                    timeout_seconds=120, requires_approval=True),
        RunbookStep("s3", "Validate lag cleared", "kafka-consumer-groups.sh --describe", timeout_seconds=60),
    ]
    return AutomatedRunbook(
        runbook_id=runbook_id,
        name="Kafka Emergency Restart",
        trigger_conditions=["consumer_lag > 100000", "broker_offline"],
        steps=steps,
        auto_execute_up_to_step=auto_steps,
    )


class TestTradingIncident:
    def test_acknowledge_sets_state(self):
        incident = make_incident()
        incident.acknowledge("on-call-engineer")
        assert incident.state == IncidentState.ACKNOWLEDGED
        assert incident.acknowledged_at is not None
        assert incident.commander == "on-call-engineer"

    def test_resolve_sets_state(self):
        incident = make_incident()
        incident.acknowledge("engineer")
        incident.resolve("Fixed broker configuration")
        assert incident.state == IncidentState.RESOLVED
        assert incident.resolved_at is not None

    def test_time_to_acknowledge(self):
        incident = make_incident()
        time.sleep(0.01)
        incident.acknowledge("engineer")
        tta = incident.time_to_acknowledge()
        assert tta is not None
        assert tta > 0

    def test_time_to_acknowledge_none_before_ack(self):
        incident = make_incident()
        assert incident.time_to_acknowledge() is None

    def test_total_revenue_impact_unresolved(self):
        incident = make_incident(revenue=100.0)
        time.sleep(0.01)
        impact = incident.total_revenue_impact()
        assert impact >= 0

    def test_timeline_events(self):
        incident = make_incident()
        incident.add_timeline_event("Started investigation", "engineer")
        assert len(incident.timeline) == 1
        assert incident.timeline[0]["message"] == "Started investigation"


class TestRunbookStep:
    def test_destructive_detection(self):
        step = RunbookStep("s1", "Drop table", "psql -c 'DROP TABLE orders'", 30)
        assert step.is_destructive() is True

    def test_non_destructive_step(self):
        step = RunbookStep("s1", "Check status", "kubectl get pods", 30)
        assert step.is_destructive() is False

    def test_rm_rf_is_destructive(self):
        step = RunbookStep("s1", "Clean up", "rm -rf /tmp/kafka-logs", 30)
        assert step.is_destructive() is True


class TestAutomatedRunbook:
    def test_can_auto_execute_within_limit(self):
        rb = make_runbook(auto_steps=1)
        assert rb.can_auto_execute(0) is True  # Step 0 <= auto_execute_up_to_step=1

    def test_cannot_auto_execute_approval_required(self):
        rb = make_runbook(auto_steps=2)
        # Step 1 has requires_approval=True
        assert rb.can_auto_execute(1) is False

    def test_execute_step_auto(self):
        rb = make_runbook(auto_steps=1)
        result = rb.execute_step(0)
        assert result["success"] is True
        assert "executed_at" in result

    def test_execute_step_needs_approval(self):
        rb = make_runbook(auto_steps=0)
        result = rb.execute_step(1)
        assert result["requires_approval"] is True

    def test_rollback_returns_commands(self):
        rb = make_runbook()
        rb.steps[0].rollback_command = "kafka-topics.sh --rollback"
        rb.execute_step(0)
        commands = rb.rollback()
        assert rb.status == RunbookStatus.ABORTED
        assert len(commands) >= 1

    def test_status_completed_after_all_steps(self):
        rb = AutomatedRunbook(
            runbook_id="rb-simple",
            name="Simple",
            trigger_conditions=[],
            steps=[RunbookStep("s1", "Check", "echo ok", 10)],
            auto_execute_up_to_step=0,
        )
        rb.execute_step(0)
        assert rb.status == RunbookStatus.COMPLETED


class TestSloTracker:
    def test_error_budget_100pct_slo(self):
        tracker = SloTracker("order-service", slo_target_pct=99.9,
                             window=SloWindow.ROLLING_30D)
        budget = tracker.error_budget_minutes()
        # 30 * 24 * 60 * 0.1 / 100 = 43.2 minutes
        assert budget == pytest.approx(43.2)

    def test_perfect_sli_with_all_good(self):
        tracker = SloTracker("trading-api", slo_target_pct=99.0)
        for _ in range(100):
            tracker.record_event(good=True, latency_ms=50.0)
        assert tracker.current_sli() == pytest.approx(100.0)

    def test_degraded_sli(self):
        tracker = SloTracker("trading-api", slo_target_pct=99.0)
        for _ in range(90):
            tracker.record_event(good=True)
        for _ in range(10):
            tracker.record_event(good=False)
        assert tracker.current_sli() == pytest.approx(90.0)

    def test_error_budget_consumed_when_below_slo(self):
        tracker = SloTracker("svc", slo_target_pct=99.0)
        for _ in range(95):
            tracker.record_event(good=True)
        for _ in range(5):
            tracker.record_event(good=False)
        # SLI = 95%, allowed bad = 1%, actual bad = 5%
        consumed = tracker.error_budget_consumed_pct()
        assert consumed > 0

    def test_slo_summary_keys(self):
        tracker = SloTracker("trading-api", slo_target_pct=99.9)
        tracker.record_event(good=True, latency_ms=30.0)
        summary = tracker.slo_summary()
        required = ["service", "slo_target_pct", "current_sli_pct",
                    "error_budget_consumed_pct", "burn_rate", "at_risk"]
        for key in required:
            assert key in summary

    def test_at_risk_with_high_burn_rate(self):
        tracker = SloTracker("svc", slo_target_pct=99.99)
        # Generate many errors quickly
        for _ in range(100):
            tracker.record_event(good=False)
        summary = tracker.slo_summary()
        assert summary["error_budget_consumed_pct"] > 0


class TestCapacityPlanner:
    def test_forecast_with_sufficient_data(self):
        planner = CapacityPlanner()
        base = time.time() - 30 * 86400
        for i in range(30):
            planner.record_metric("cpu.utilisation_pct",
                                   50.0 + i * 0.5,
                                   base + i * 86400)
        result = planner.forecast("cpu.utilisation_pct", days_ahead=30)
        assert "forecast_value" in result
        assert "growth_pct" in result
        assert "recommendation" in result

    def test_forecast_insufficient_data(self):
        planner = CapacityPlanner()
        planner.record_metric("cpu.utilisation_pct", 50.0)
        result = planner.forecast("cpu.utilisation_pct")
        assert "error" in result

    def test_forecast_unknown_resource(self):
        planner = CapacityPlanner()
        result = planner.forecast("nonexistent.metric")
        assert "error" in result

    def test_growing_resource_recommendation(self):
        planner = CapacityPlanner()
        base = time.time() - 30 * 86400
        for i in range(30):
            planner.record_metric("disk.used_gb", 100.0 + i * 5.0,
                                   base + i * 86400)
        result = planner.forecast("disk.used_gb", days_ahead=30)
        assert result["growth_pct"] > 0


class TestOnCallEscalationManager:
    def test_set_and_get_on_call(self):
        mgr = OnCallEscalationManager()
        mgr.set_on_call("trading-infra", "alice@company.com")
        assert mgr.who_is_on_call("trading-infra") == "alice@company.com"

    def test_unknown_rotation_returns_none(self):
        mgr = OnCallEscalationManager()
        assert mgr.who_is_on_call("nonexistent") is None

    def test_escalation_needed_sev1_after_5min(self):
        mgr = OnCallEscalationManager()
        incident = make_incident(severity=IncidentSeverity.SEV1)
        incident.detected_at = time.time() - 360  # 6 minutes ago
        assert mgr.escalation_needed(incident) is True

    def test_no_escalation_for_resolved(self):
        mgr = OnCallEscalationManager()
        incident = make_incident(severity=IncidentSeverity.SEV1)
        incident.detected_at = time.time() - 360
        incident.state = IncidentState.RESOLVED
        assert mgr.escalation_needed(incident) is False

    def test_page_on_call_structure(self):
        mgr = OnCallEscalationManager()
        mgr.set_on_call("trading-infra", "on-call@company.com")
        mgr.set_escalation_chain("trading-infra", ["manager@company.com"])
        incident = make_incident(severity=IncidentSeverity.SEV1)
        page = mgr.page_on_call(incident)
        assert "incident_id" in page
        assert "severity" in page
        assert "notification_channels" in page


class TestTradingSREPlatform:
    def test_detect_incident(self):
        platform = TradingSREPlatform()
        incident = platform.detect_incident(
            "Kafka consumer lag spike", IncidentSeverity.SEV2,
            ["kafka", "order-service"], revenue_impact_per_minute=500.0
        )
        assert incident.incident_id in platform.incidents
        assert incident.severity == IncidentSeverity.SEV2

    def test_mttr_stats_no_resolved(self):
        platform = TradingSREPlatform()
        platform.detect_incident("Test", IncidentSeverity.SEV3, ["svc"])
        stats = platform.mttr_stats()
        assert stats["resolved"] == 0

    def test_mttr_with_resolved_incident(self):
        platform = TradingSREPlatform()
        incident = platform.detect_incident(
            "DB timeout", IncidentSeverity.SEV2, ["db"]
        )
        incident.acknowledge("engineer")
        incident.resolve("Connection pool increased")
        stats = platform.mttr_stats()
        assert stats["resolved"] == 1
        assert stats["mttr_minutes"] >= 0

    def test_register_and_retrieve_runbook(self):
        platform = TradingSREPlatform()
        rb = make_runbook()
        platform.register_runbook(rb)
        assert rb.runbook_id in platform.runbooks

    def test_slo_health_report(self):
        platform = TradingSREPlatform()
        tracker = SloTracker("trading-api", slo_target_pct=99.9)
        for _ in range(100):
            tracker.record_event(good=True)
        platform.register_slo(tracker)
        report = platform.slo_health_report()
        assert len(report) == 1
        assert report[0]["service"] == "trading-api"

    def test_platform_status_no_active_incidents(self):
        platform = TradingSREPlatform()
        status = platform.platform_status()
        assert status["active_incidents"] == 0
        assert status["trading_operational"] is True

    def test_platform_status_sev1_not_operational(self):
        platform = TradingSREPlatform()
        incident = platform.detect_incident(
            "Trading halt", IncidentSeverity.SEV1, ["trading-engine"]
        )
        status = platform.platform_status()
        assert status["sev1_active"] is True
        assert status["trading_operational"] is False
