"""
24/7 Trading SRE Automation Platform
Handles incident detection, automated runbook execution, capacity planning,
SLO tracking, and on-call escalation for FinTech trading infrastructure.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import time
import math


class IncidentSeverity(Enum):
    SEV1 = 1  # P1: Trading halt, complete service loss
    SEV2 = 2  # P2: Degraded trading, significant revenue impact
    SEV3 = 3  # P3: Partial degradation, minor revenue impact
    SEV4 = 4  # P4: Low impact, no revenue effect


class IncidentState(Enum):
    DETECTED = "detected"
    ACKNOWLEDGED = "acknowledged"
    INVESTIGATING = "investigating"
    MITIGATING = "mitigating"
    RESOLVED = "resolved"
    POST_MORTEM = "post_mortem"


class RunbookStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    STEP_FAILED = "step_failed"
    NEEDS_APPROVAL = "needs_approval"
    COMPLETED = "completed"
    ABORTED = "aborted"


class SloWindow(Enum):
    ROLLING_7D = 7
    ROLLING_30D = 30
    ROLLING_90D = 90


@dataclass
class TradingIncident:
    incident_id: str
    title: str
    severity: IncidentSeverity
    affected_services: List[str]
    state: IncidentState = IncidentState.DETECTED
    detected_at: float = field(default_factory=time.time)
    acknowledged_at: Optional[float] = None
    resolved_at: Optional[float] = None
    commander: Optional[str] = None
    timeline: List[Dict] = field(default_factory=list)
    revenue_impact_per_minute: float = 0.0
    customer_impact_count: int = 0

    def time_to_acknowledge(self) -> Optional[float]:
        if self.acknowledged_at is None:
            return None
        return self.acknowledged_at - self.detected_at

    def time_to_resolve(self) -> Optional[float]:
        if self.resolved_at is None:
            return None
        return self.resolved_at - self.detected_at

    def total_revenue_impact(self) -> float:
        if self.resolved_at is None:
            duration_minutes = (time.time() - self.detected_at) / 60
        else:
            duration_minutes = (self.resolved_at - self.detected_at) / 60
        return duration_minutes * self.revenue_impact_per_minute

    def add_timeline_event(self, message: str, author: str) -> None:
        self.timeline.append({
            "timestamp": time.time(),
            "message": message,
            "author": author,
        })

    def acknowledge(self, commander: str) -> None:
        self.state = IncidentState.ACKNOWLEDGED
        self.acknowledged_at = time.time()
        self.commander = commander
        self.add_timeline_event(f"Incident acknowledged by {commander}", commander)

    def resolve(self, resolution_summary: str) -> None:
        self.state = IncidentState.RESOLVED
        self.resolved_at = time.time()
        self.add_timeline_event(f"Resolved: {resolution_summary}", self.commander or "system")


@dataclass
class RunbookStep:
    step_id: str
    title: str
    command: str
    timeout_seconds: int = 60
    requires_approval: bool = False
    rollback_command: Optional[str] = None
    expected_output_pattern: Optional[str] = None

    def is_destructive(self) -> bool:
        destructive_keywords = ["delete", "drop", "rm -rf", "truncate", "force"]
        return any(k in self.command.lower() for k in destructive_keywords)


@dataclass
class AutomatedRunbook:
    runbook_id: str
    name: str
    trigger_conditions: List[str]
    steps: List[RunbookStep]
    severity_threshold: IncidentSeverity = IncidentSeverity.SEV3
    auto_execute_up_to_step: int = 0  # Steps > this require manual approval
    status: RunbookStatus = RunbookStatus.PENDING
    current_step: int = 0
    execution_log: List[Dict] = field(default_factory=list)

    def can_auto_execute(self, step_index: int) -> bool:
        step = self.steps[step_index]
        return (
            step_index <= self.auto_execute_up_to_step and
            not step.requires_approval and
            not step.is_destructive()
        )

    def execute_step(self, step_index: int) -> Dict:
        if step_index >= len(self.steps):
            return {"error": "Step index out of range"}

        step = self.steps[step_index]
        self.current_step = step_index

        if not self.can_auto_execute(step_index):
            self.status = RunbookStatus.NEEDS_APPROVAL
            return {
                "step": step.title,
                "requires_approval": True,
                "command": step.command,
            }

        # Simulate execution
        result = {
            "step_id": step.step_id,
            "title": step.title,
            "executed_at": time.time(),
            "success": True,
            "output": f"[SIMULATED] {step.command} completed successfully",
        }
        self.execution_log.append(result)
        self.current_step = step_index + 1

        if self.current_step >= len(self.steps):
            self.status = RunbookStatus.COMPLETED

        return result

    def rollback(self) -> List[str]:
        rollback_commands = []
        for step in reversed(self.steps[:self.current_step]):
            if step.rollback_command:
                rollback_commands.append(step.rollback_command)
        self.status = RunbookStatus.ABORTED
        return rollback_commands


class SloTracker:
    """Tracks SLI/SLO compliance and error budget burn rate."""

    def __init__(self, service: str, slo_target_pct: float = 99.9,
                 window: SloWindow = SloWindow.ROLLING_30D):
        self.service = service
        self.slo_target_pct = slo_target_pct
        self.window = window
        self.events: List[Dict] = []  # {timestamp, good: bool, latency_ms: float}

    def record_event(self, good: bool, latency_ms: float = 0.0) -> None:
        self.events.append({
            "timestamp": time.time(),
            "good": good,
            "latency_ms": latency_ms,
        })

    def _recent_events(self) -> List[Dict]:
        cutoff = time.time() - self.window.value * 86400
        return [e for e in self.events if e["timestamp"] >= cutoff]

    def error_budget_minutes(self) -> float:
        return self.window.value * 24 * 60 * (100 - self.slo_target_pct) / 100

    def current_sli(self) -> float:
        recent = self._recent_events()
        if not recent:
            return 100.0
        good_count = sum(1 for e in recent if e["good"])
        return good_count / len(recent) * 100

    def error_budget_consumed_pct(self) -> float:
        sli = self.current_sli()
        if sli >= self.slo_target_pct:
            return 0.0
        actual_bad_pct = 100 - sli
        allowed_bad_pct = 100 - self.slo_target_pct
        return min(100.0, actual_bad_pct / max(allowed_bad_pct, 0.0001) * 100)

    def burn_rate(self) -> float:
        consumed = self.error_budget_consumed_pct()
        elapsed_days = min(
            self.window.value,
            (time.time() - (self.events[0]["timestamp"] if self.events else time.time())) / 86400
        )
        if elapsed_days == 0:
            return 0.0
        expected_consumed = elapsed_days / self.window.value * 100
        return consumed / max(expected_consumed, 0.01)

    def slo_summary(self) -> Dict:
        return {
            "service": self.service,
            "slo_target_pct": self.slo_target_pct,
            "current_sli_pct": round(self.current_sli(), 4),
            "error_budget_total_minutes": round(self.error_budget_minutes(), 1),
            "error_budget_consumed_pct": round(self.error_budget_consumed_pct(), 1),
            "burn_rate": round(self.burn_rate(), 2),
            "at_risk": self.burn_rate() > 2.0,
            "window_days": self.window.value,
            "total_events": len(self._recent_events()),
        }


class CapacityPlanner:
    """Forecasts resource capacity needs for trading infrastructure."""

    def __init__(self):
        self.metrics_history: Dict[str, List[Tuple[float, float]]] = {}

    def record_metric(self, resource: str, value: float,
                      timestamp: Optional[float] = None) -> None:
        if timestamp is None:
            timestamp = time.time()
        self.metrics_history.setdefault(resource, []).append((timestamp, value))

    def _linear_regression(self, points: List[Tuple[float, float]]) -> Tuple[float, float]:
        n = len(points)
        if n < 2:
            return 0.0, points[-1][1] if points else 0.0
        x_vals = [p[0] for p in points]
        y_vals = [p[1] for p in points]
        x_mean = sum(x_vals) / n
        y_mean = sum(y_vals) / n
        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
        denominator = sum((x - x_mean) ** 2 for x in x_vals)
        slope = numerator / max(denominator, 1e-10)
        intercept = y_mean - slope * x_mean
        return slope, intercept

    def forecast(self, resource: str, days_ahead: int = 30) -> Dict:
        history = self.metrics_history.get(resource, [])
        if len(history) < 3:
            return {"error": f"Insufficient data for {resource}"}

        slope, intercept = self._linear_regression(history)
        future_ts = time.time() + days_ahead * 86400
        forecast_value = slope * future_ts + intercept
        current_value = history[-1][1]

        growth_pct = ((forecast_value - current_value) / max(current_value, 0.01)) * 100

        return {
            "resource": resource,
            "current_value": round(current_value, 2),
            "forecast_value": round(max(0, forecast_value), 2),
            "forecast_days": days_ahead,
            "growth_pct": round(growth_pct, 1),
            "capacity_breach_days": (
                round((1.0 - intercept / slope) / 86400, 0) if slope > 0 else None
            ),
            "recommendation": (
                "Scale up within 2 weeks" if growth_pct > 50 else
                "Monitor closely" if growth_pct > 20 else
                "No action needed"
            ),
        }


class OnCallEscalationManager:
    """Manages on-call rotations and incident escalation for 24/7 trading ops."""

    SEV1_ESCALATION_MINUTES = 5
    SEV2_ESCALATION_MINUTES = 15
    SEV3_ESCALATION_MINUTES = 60

    def __init__(self):
        self.on_call_schedule: Dict[str, str] = {}  # rotation -> engineer
        self.escalation_chains: Dict[str, List[str]] = {}

    def set_on_call(self, rotation: str, engineer: str) -> None:
        self.on_call_schedule[rotation] = engineer

    def set_escalation_chain(self, rotation: str, chain: List[str]) -> None:
        self.escalation_chains[rotation] = chain

    def who_is_on_call(self, rotation: str) -> Optional[str]:
        return self.on_call_schedule.get(rotation)

    def escalation_needed(self, incident: TradingIncident) -> bool:
        if incident.state == IncidentState.RESOLVED:
            return False
        elapsed_minutes = (time.time() - incident.detected_at) / 60
        thresholds = {
            IncidentSeverity.SEV1: self.SEV1_ESCALATION_MINUTES,
            IncidentSeverity.SEV2: self.SEV2_ESCALATION_MINUTES,
            IncidentSeverity.SEV3: self.SEV3_ESCALATION_MINUTES,
        }
        threshold = thresholds.get(incident.severity, 120)
        return elapsed_minutes > threshold and incident.state == IncidentState.DETECTED

    def page_on_call(self, incident: TradingIncident) -> Dict:
        rotation = "trading-infra" if incident.severity in {
            IncidentSeverity.SEV1, IncidentSeverity.SEV2
        } else "platform"

        primary = self.who_is_on_call(rotation)
        chain = self.escalation_chains.get(rotation, [])

        return {
            "incident_id": incident.incident_id,
            "severity": incident.severity.name,
            "paged": primary,
            "escalation_chain": chain,
            "notification_channels": ["pagerduty", "slack", "sms"],
            "page_sent_at": time.time(),
        }


class TradingSREPlatform:
    """24/7 trading infrastructure SRE automation platform."""

    def __init__(self, platform_name: str = "thinkmarkets-infra"):
        self.platform_name = platform_name
        self.incidents: Dict[str, TradingIncident] = {}
        self.runbooks: Dict[str, AutomatedRunbook] = {}
        self.slo_trackers: Dict[str, SloTracker] = {}
        self.capacity = CapacityPlanner()
        self.escalation = OnCallEscalationManager()

    def detect_incident(self, title: str, severity: IncidentSeverity,
                         affected_services: List[str],
                         revenue_impact_per_minute: float = 0.0) -> TradingIncident:
        incident_id = f"INC-{hashlib.md5(f'{title}{time.time()}'.encode()).hexdigest()[:8].upper()}"
        incident = TradingIncident(
            incident_id=incident_id,
            title=title,
            severity=severity,
            affected_services=affected_services,
            revenue_impact_per_minute=revenue_impact_per_minute,
        )
        self.incidents[incident_id] = incident

        if self.escalation.escalation_needed(incident):
            self.escalation.page_on_call(incident)

        return incident

    def register_runbook(self, runbook: AutomatedRunbook) -> None:
        self.runbooks[runbook.runbook_id] = runbook

    def register_slo(self, slo: SloTracker) -> None:
        self.slo_trackers[slo.service] = slo

    def mttr_stats(self) -> Dict:
        resolved = [i for i in self.incidents.values()
                    if i.state == IncidentState.RESOLVED]
        if not resolved:
            return {"total_incidents": len(self.incidents), "resolved": 0}

        ttrs = [i.time_to_resolve() for i in resolved if i.time_to_resolve() is not None]
        ttrs_minutes = [t / 60 for t in ttrs]

        return {
            "total_incidents": len(self.incidents),
            "resolved": len(resolved),
            "mttr_minutes": round(sum(ttrs_minutes) / len(ttrs_minutes), 1) if ttrs_minutes else 0,
            "p95_ttr_minutes": round(sorted(ttrs_minutes)[int(len(ttrs_minutes) * 0.95)], 1)
            if ttrs_minutes else 0,
            "sev1_count": sum(1 for i in self.incidents.values()
                              if i.severity == IncidentSeverity.SEV1),
            "sev2_count": sum(1 for i in self.incidents.values()
                              if i.severity == IncidentSeverity.SEV2),
        }

    def slo_health_report(self) -> List[Dict]:
        return [tracker.slo_summary() for tracker in self.slo_trackers.values()]

    def platform_status(self) -> Dict:
        active_incidents = [i for i in self.incidents.values()
                            if i.state not in {IncidentState.RESOLVED,
                                               IncidentState.POST_MORTEM}]
        at_risk_slos = [
            slo for slo in self.slo_trackers.values()
            if slo.burn_rate() > 2.0
        ]
        return {
            "platform": self.platform_name,
            "active_incidents": len(active_incidents),
            "sev1_active": any(i.severity == IncidentSeverity.SEV1 for i in active_incidents),
            "automated_runbooks": len(self.runbooks),
            "slo_trackers": len(self.slo_trackers),
            "at_risk_slos": [slo.service for slo in at_risk_slos],
            "trading_operational": len(active_incidents) == 0 or
                                   not any(i.severity == IncidentSeverity.SEV1
                                           for i in active_incidents),
        }
