"""
Multi-Cloud Infrastructure Manager — AWS + GCP
Simulates Terraform-style resource provisioning, cross-cloud cost tracking,
and automated security policy enforcement for FinTech trading platforms.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import time


class CloudProvider(Enum):
    AWS = "aws"
    GCP = "gcp"


class ResourceType(Enum):
    COMPUTE = "compute"
    KUBERNETES = "kubernetes"
    DATABASE = "database"
    STORAGE = "storage"
    NETWORK = "network"
    IAM = "iam"


class ResourceState(Enum):
    PLANNED = "planned"
    CREATING = "creating"
    RUNNING = "running"
    UPDATING = "updating"
    DESTROYING = "destroying"
    DESTROYED = "destroyed"
    FAILED = "failed"


@dataclass
class CloudResource:
    resource_id: str
    provider: CloudProvider
    resource_type: ResourceType
    region: str
    name: str
    config: Dict
    state: ResourceState = ResourceState.PLANNED
    cost_per_hour: float = 0.0
    tags: Dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def hourly_cost(self) -> float:
        return self.cost_per_hour if self.state == ResourceState.RUNNING else 0.0

    def monthly_estimate(self) -> float:
        return self.hourly_cost() * 24 * 30

    def resource_hash(self) -> str:
        key = f"{self.provider.value}:{self.resource_type.value}:{self.region}:{self.name}"
        return hashlib.md5(key.encode()).hexdigest()[:12]


@dataclass
class TerraformState:
    workspace: str
    resources: Dict[str, CloudResource] = field(default_factory=dict)
    version: int = 0
    last_applied: Optional[float] = None

    def add_resource(self, resource: CloudResource) -> None:
        self.resources[resource.resource_id] = resource

    def remove_resource(self, resource_id: str) -> Optional[CloudResource]:
        return self.resources.pop(resource_id, None)

    def get_resource(self, resource_id: str) -> Optional[CloudResource]:
        return self.resources.get(resource_id)

    def resources_by_provider(self, provider: CloudProvider) -> List[CloudResource]:
        return [r for r in self.resources.values() if r.provider == provider]

    def total_monthly_cost(self) -> float:
        return sum(r.monthly_estimate() for r in self.resources.values())

    def state_summary(self) -> Dict:
        counts = {state: 0 for state in ResourceState}
        for r in self.resources.values():
            counts[r.state] += 1
        return {
            "workspace": self.workspace,
            "total_resources": len(self.resources),
            "state_counts": {s.value: c for s, c in counts.items() if c > 0},
            "monthly_cost_estimate": round(self.total_monthly_cost(), 2),
            "version": self.version,
        }


class CrossCloudNetworkManager:
    """Manages VPC/VNet peering and cross-cloud connectivity."""

    def __init__(self):
        self.peering_connections: Dict[str, Dict] = {}
        self.route_tables: Dict[str, List[Dict]] = {}

    def create_vpc_peering(
        self,
        aws_vpc_id: str,
        aws_region: str,
        gcp_vpc_name: str,
        gcp_project: str,
        cidr_aws: str,
        cidr_gcp: str,
    ) -> Dict:
        peering_id = f"pcx-{hashlib.md5(f'{aws_vpc_id}{gcp_vpc_name}'.encode()).hexdigest()[:8]}"
        connection = {
            "peering_id": peering_id,
            "aws_vpc": aws_vpc_id,
            "aws_region": aws_region,
            "gcp_vpc": gcp_vpc_name,
            "gcp_project": gcp_project,
            "cidr_aws": cidr_aws,
            "cidr_gcp": cidr_gcp,
            "status": "active",
            "latency_ms": 45,
            "bandwidth_gbps": 10.0,
        }
        self.peering_connections[peering_id] = connection
        self._update_route_tables(aws_vpc_id, cidr_gcp, peering_id)
        self._update_route_tables(gcp_vpc_name, cidr_aws, peering_id)
        return connection

    def _update_route_tables(self, vpc_id: str, destination_cidr: str, via: str) -> None:
        if vpc_id not in self.route_tables:
            self.route_tables[vpc_id] = []
        self.route_tables[vpc_id].append({
            "destination": destination_cidr,
            "via": via,
            "status": "active",
        })

    def get_cross_cloud_latency(self, source_vpc: str, dest_vpc: str) -> Optional[float]:
        for conn in self.peering_connections.values():
            if (conn["aws_vpc"] == source_vpc and conn["gcp_vpc"] == dest_vpc) or \
               (conn["gcp_vpc"] == source_vpc and conn["aws_vpc"] == dest_vpc):
                return conn["latency_ms"]
        return None

    def active_peering_count(self) -> int:
        return sum(1 for c in self.peering_connections.values() if c["status"] == "active")


class CostOptimizer:
    """Analyses cloud spend and recommends rightsizing."""

    RIGHTSIZING_THRESHOLDS = {
        ResourceType.COMPUTE: {"cpu_util_pct": 30.0, "mem_util_pct": 40.0},
        ResourceType.KUBERNETES: {"node_cpu_pct": 35.0, "node_mem_pct": 45.0},
        ResourceType.DATABASE: {"connections_pct": 25.0, "iops_pct": 30.0},
    }

    def analyse_resource(self, resource: CloudResource, utilisation: Dict) -> Dict:
        recommendations = []
        savings_pct = 0.0

        rt = resource.resource_type
        thresholds = self.RIGHTSIZING_THRESHOLDS.get(rt, {})

        for metric, threshold in thresholds.items():
            actual = utilisation.get(metric, 100.0)
            if actual < threshold:
                savings_pct = max(savings_pct, (threshold - actual) / threshold * 40)
                recommendations.append(
                    f"Downsize {metric.replace('_', ' ')}: {actual:.1f}% utilisation "
                    f"(threshold {threshold:.1f}%)"
                )

        monthly_savings = resource.monthly_estimate() * savings_pct / 100
        return {
            "resource_id": resource.resource_id,
            "resource_name": resource.name,
            "provider": resource.provider.value,
            "current_monthly_cost": round(resource.monthly_estimate(), 2),
            "potential_savings": round(monthly_savings, 2),
            "savings_pct": round(savings_pct, 1),
            "recommendations": recommendations,
        }

    def batch_analyse(
        self, state: TerraformState, utilisation_map: Dict[str, Dict]
    ) -> Tuple[List[Dict], float]:
        results = []
        total_savings = 0.0
        for res_id, resource in state.resources.items():
            if resource.state != ResourceState.RUNNING:
                continue
            util = utilisation_map.get(res_id, {})
            analysis = self.analyse_resource(resource, util)
            if analysis["potential_savings"] > 0:
                results.append(analysis)
                total_savings += analysis["potential_savings"]
        results.sort(key=lambda x: x["potential_savings"], reverse=True)
        return results, round(total_savings, 2)


class SecurityPolicyEnforcer:
    """Enforces cloud security policies across AWS and GCP resources."""

    REQUIRED_TAGS = {"environment", "team", "cost-centre", "data-classification"}
    BLOCKED_PUBLIC_RESOURCE_TYPES = {ResourceType.DATABASE, ResourceType.STORAGE}

    def check_resource(self, resource: CloudResource) -> List[str]:
        violations = []

        # Tag compliance
        missing_tags = self.REQUIRED_TAGS - set(resource.tags.keys())
        if missing_tags:
            violations.append(f"Missing required tags: {', '.join(sorted(missing_tags))}")

        # Public exposure check
        if resource.resource_type in self.BLOCKED_PUBLIC_RESOURCE_TYPES:
            if resource.config.get("public_access", False):
                violations.append(
                    f"{resource.resource_type.value} resource has public_access=True — "
                    "must be restricted to VPC only"
                )

        # Encryption check
        if resource.resource_type in {ResourceType.DATABASE, ResourceType.STORAGE}:
            if not resource.config.get("encryption_at_rest", False):
                violations.append("Encryption at rest not enabled — required for financial data")

        # IAM least-privilege
        if resource.resource_type == ResourceType.IAM:
            if resource.config.get("admin_access", False):
                violations.append("IAM role has admin_access=True — use least-privilege policies")

        return violations

    def audit_state(self, state: TerraformState) -> Dict:
        all_violations = {}
        compliant_count = 0
        for res_id, resource in state.resources.items():
            violations = self.check_resource(resource)
            if violations:
                all_violations[res_id] = {
                    "resource_name": resource.name,
                    "provider": resource.provider.value,
                    "violations": violations,
                }
            else:
                compliant_count += 1
        return {
            "total_resources": len(state.resources),
            "compliant": compliant_count,
            "non_compliant": len(all_violations),
            "compliance_pct": round(compliant_count / max(len(state.resources), 1) * 100, 1),
            "violations": all_violations,
        }


class MultiCloudInfraManager:
    """Orchestrates AWS + GCP resources with unified Terraform-style state management."""

    def __init__(self, workspace: str = "production"):
        self.state = TerraformState(workspace=workspace)
        self.network = CrossCloudNetworkManager()
        self.cost_optimizer = CostOptimizer()
        self.security = SecurityPolicyEnforcer()

    def plan_resource(self, resource: CloudResource) -> CloudResource:
        resource.state = ResourceState.PLANNED
        return resource

    def apply_resource(self, resource: CloudResource) -> CloudResource:
        resource.state = ResourceState.CREATING
        # Simulate provisioning
        resource.state = ResourceState.RUNNING
        self.state.add_resource(resource)
        self.state.version += 1
        self.state.last_applied = time.time()
        return resource

    def destroy_resource(self, resource_id: str) -> bool:
        resource = self.state.get_resource(resource_id)
        if not resource:
            return False
        resource.state = ResourceState.DESTROYING
        resource.state = ResourceState.DESTROYED
        self.state.remove_resource(resource_id)
        self.state.version += 1
        return True

    def cost_report(self, utilisation_map: Dict[str, Dict]) -> Dict:
        recommendations, total_savings = self.cost_optimizer.batch_analyse(
            self.state, utilisation_map
        )
        return {
            "current_monthly_cost": round(self.state.total_monthly_cost(), 2),
            "potential_monthly_savings": total_savings,
            "savings_pct": round(
                total_savings / max(self.state.total_monthly_cost(), 0.01) * 100, 1
            ),
            "top_recommendations": recommendations[:5],
        }

    def security_audit(self) -> Dict:
        return self.security.audit_state(self.state)

    def state_summary(self) -> Dict:
        summary = self.state.state_summary()
        summary["aws_resources"] = len(self.state.resources_by_provider(CloudProvider.AWS))
        summary["gcp_resources"] = len(self.state.resources_by_provider(CloudProvider.GCP))
        summary["active_peering_connections"] = self.network.active_peering_count()
        return summary
