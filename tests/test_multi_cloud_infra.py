"""Tests for MultiCloudInfraManager — AWS + GCP resource management."""
import pytest
from multi_cloud_infra import (
    CloudProvider, CloudResource, ResourceType, ResourceState,
    TerraformState, CrossCloudNetworkManager, CostOptimizer,
    SecurityPolicyEnforcer, MultiCloudInfraManager,
)


def make_resource(name="test-eks", provider=CloudProvider.AWS,
                  rtype=ResourceType.KUBERNETES, region="eu-west-1",
                  cost=2.50, state=ResourceState.RUNNING, resource_id=None,
                  tags=None, **config_kwargs):
    default_tags = tags or {
        "environment": "production",
        "team": "platform",
        "cost-centre": "cc-001",
        "data-classification": "internal",
    }
    rid = resource_id or f"{provider.value}-{name}"
    return CloudResource(
        resource_id=rid,
        provider=provider,
        resource_type=rtype,
        region=region,
        name=name,
        config={"encryption_at_rest": True, **config_kwargs},
        state=state,
        cost_per_hour=cost,
        tags=default_tags,
    )


class TestCloudResource:
    def test_hourly_cost_running(self):
        r = make_resource(cost=1.5)
        assert r.hourly_cost() == 1.5

    def test_hourly_cost_not_running(self):
        r = make_resource(cost=1.5, state=ResourceState.PLANNED)
        assert r.hourly_cost() == 0.0

    def test_monthly_estimate(self):
        r = make_resource(cost=1.0)
        assert r.monthly_estimate() == pytest.approx(720.0)

    def test_resource_hash_deterministic(self):
        r1 = make_resource(name="eks-cluster", region="eu-west-1", resource_id="aws-eks-1")
        r2 = make_resource(name="eks-cluster", region="eu-west-1", resource_id="aws-eks-2")
        assert r1.resource_hash() == r2.resource_hash()

    def test_resource_hash_different_region(self):
        r1 = make_resource(region="eu-west-1", resource_id="aws-r1")
        r2 = make_resource(region="us-east-1", resource_id="aws-r2")
        assert r1.resource_hash() != r2.resource_hash()


class TestTerraformState:
    def test_add_and_get_resource(self):
        state = TerraformState(workspace="prod")
        r = make_resource()
        state.add_resource(r)
        assert state.get_resource(r.resource_id) is r

    def test_remove_resource(self):
        state = TerraformState(workspace="prod")
        r = make_resource()
        state.add_resource(r)
        removed = state.remove_resource(r.resource_id)
        assert removed is r
        assert state.get_resource(r.resource_id) is None

    def test_resources_by_provider(self):
        state = TerraformState(workspace="prod")
        aws_r = make_resource(provider=CloudProvider.AWS, resource_id="aws-eks")
        gcp_r = make_resource(name="gke-cluster", provider=CloudProvider.GCP,
                               resource_id="gcp-gke")
        state.add_resource(aws_r)
        state.add_resource(gcp_r)
        aws_resources = state.resources_by_provider(CloudProvider.AWS)
        assert aws_r in aws_resources
        assert gcp_r not in aws_resources

    def test_total_monthly_cost(self):
        state = TerraformState(workspace="prod")
        state.add_resource(make_resource(name="r1", resource_id="aws-r1", cost=1.0))
        state.add_resource(make_resource(name="r2", resource_id="aws-r2", cost=2.0))
        assert state.total_monthly_cost() == pytest.approx(3.0 * 24 * 30)

    def test_state_summary_keys(self):
        state = TerraformState(workspace="staging")
        state.add_resource(make_resource())
        summary = state.state_summary()
        assert "workspace" in summary
        assert "total_resources" in summary
        assert "monthly_cost_estimate" in summary

    def test_remove_nonexistent_returns_none(self):
        state = TerraformState(workspace="prod")
        assert state.remove_resource("nonexistent") is None


class TestCrossCloudNetworkManager:
    def test_create_vpc_peering(self):
        nm = CrossCloudNetworkManager()
        conn = nm.create_vpc_peering(
            "vpc-abc123", "eu-west-1", "gcp-vpc-main", "my-project",
            "10.0.0.0/16", "10.1.0.0/16"
        )
        assert conn["status"] == "active"
        assert conn["aws_vpc"] == "vpc-abc123"
        assert conn["gcp_vpc"] == "gcp-vpc-main"
        assert "peering_id" in conn

    def test_get_cross_cloud_latency(self):
        nm = CrossCloudNetworkManager()
        nm.create_vpc_peering(
            "vpc-1", "eu-west-1", "gcp-vpc", "proj", "10.0.0.0/16", "10.1.0.0/16"
        )
        latency = nm.get_cross_cloud_latency("vpc-1", "gcp-vpc")
        assert latency == 45

    def test_get_latency_no_peering(self):
        nm = CrossCloudNetworkManager()
        assert nm.get_cross_cloud_latency("vpc-1", "vpc-2") is None

    def test_active_peering_count(self):
        nm = CrossCloudNetworkManager()
        assert nm.active_peering_count() == 0
        nm.create_vpc_peering("vpc-1", "eu-w1", "gcp-1", "p1", "10.0.0.0/16", "10.1.0.0/16")
        nm.create_vpc_peering("vpc-2", "us-e1", "gcp-2", "p1", "10.2.0.0/16", "10.3.0.0/16")
        assert nm.active_peering_count() == 2

    def test_route_tables_updated_on_peering(self):
        nm = CrossCloudNetworkManager()
        nm.create_vpc_peering("vpc-a", "eu-w1", "gcp-b", "proj", "10.0.0.0/16", "10.1.0.0/16")
        assert "vpc-a" in nm.route_tables
        assert len(nm.route_tables["vpc-a"]) > 0


class TestCostOptimizer:
    def test_analyse_underutilised_resource(self):
        optimizer = CostOptimizer()
        r = make_resource(rtype=ResourceType.COMPUTE, cost=0.5)
        util = {"cpu_util_pct": 5.0, "mem_util_pct": 10.0}
        result = optimizer.analyse_resource(r, util)
        assert result["potential_savings"] > 0
        assert len(result["recommendations"]) > 0

    def test_analyse_well_utilised_resource(self):
        optimizer = CostOptimizer()
        r = make_resource(rtype=ResourceType.COMPUTE, cost=0.5)
        util = {"cpu_util_pct": 85.0, "mem_util_pct": 90.0}
        result = optimizer.analyse_resource(r, util)
        assert result["potential_savings"] == 0.0
        assert result["recommendations"] == []

    def test_batch_analyse_returns_sorted(self):
        optimizer = CostOptimizer()
        state = TerraformState(workspace="prod")
        r1 = make_resource(name="big", resource_id="aws-big", cost=5.0,
                            rtype=ResourceType.COMPUTE)
        r2 = make_resource(name="small", resource_id="aws-small", cost=1.0,
                            rtype=ResourceType.COMPUTE)
        state.add_resource(r1)
        state.add_resource(r2)
        util_map = {
            "aws-big": {"cpu_util_pct": 2.0},
            "aws-small": {"cpu_util_pct": 2.0},
        }
        results, total = optimizer.batch_analyse(state, util_map)
        assert total > 0
        if len(results) >= 2:
            assert results[0]["potential_savings"] >= results[1]["potential_savings"]

    def test_batch_analyse_skips_non_running(self):
        optimizer = CostOptimizer()
        state = TerraformState(workspace="prod")
        r = make_resource(state=ResourceState.PLANNED, rtype=ResourceType.COMPUTE)
        state.add_resource(r)
        results, total = optimizer.batch_analyse(state, {})
        assert len(results) == 0
        assert total == 0.0


class TestSecurityPolicyEnforcer:
    def test_compliant_resource_no_violations(self):
        enforcer = SecurityPolicyEnforcer()
        r = make_resource(
            rtype=ResourceType.DATABASE,
            encryption_at_rest=True,
            public_access=False,
        )
        violations = enforcer.check_resource(r)
        assert violations == []

    def test_missing_tags_violation(self):
        enforcer = SecurityPolicyEnforcer()
        r = make_resource(tags={"environment": "prod"})  # missing 3 required tags
        violations = enforcer.check_resource(r)
        assert any("Missing required tags" in v for v in violations)

    def test_public_database_violation(self):
        enforcer = SecurityPolicyEnforcer()
        r = make_resource(rtype=ResourceType.DATABASE, public_access=True,
                          encryption_at_rest=True)
        violations = enforcer.check_resource(r)
        assert any("public_access" in v for v in violations)

    def test_unencrypted_storage_violation(self):
        enforcer = SecurityPolicyEnforcer()
        r = make_resource(rtype=ResourceType.STORAGE, encryption_at_rest=False)
        violations = enforcer.check_resource(r)
        assert any("Encryption at rest" in v for v in violations)

    def test_audit_state_compliance_pct(self):
        enforcer = SecurityPolicyEnforcer()
        state = TerraformState(workspace="prod")
        state.add_resource(make_resource(name="ok", resource_id="aws-ok"))
        bad_r = make_resource(name="bad", resource_id="aws-bad",
                               rtype=ResourceType.DATABASE,
                               public_access=True, tags={})
        state.add_resource(bad_r)
        audit = enforcer.audit_state(state)
        assert audit["compliance_pct"] == pytest.approx(50.0)


class TestMultiCloudInfraManager:
    def test_apply_resource_to_state(self):
        mgr = MultiCloudInfraManager("production")
        r = make_resource()
        mgr.apply_resource(r)
        assert r.state == ResourceState.RUNNING
        assert mgr.state.get_resource(r.resource_id) is r

    def test_destroy_resource(self):
        mgr = MultiCloudInfraManager("production")
        r = make_resource()
        mgr.apply_resource(r)
        result = mgr.destroy_resource(r.resource_id)
        assert result is True
        assert mgr.state.get_resource(r.resource_id) is None

    def test_destroy_nonexistent_resource(self):
        mgr = MultiCloudInfraManager("production")
        assert mgr.destroy_resource("nonexistent") is False

    def test_state_summary_has_provider_counts(self):
        mgr = MultiCloudInfraManager("production")
        mgr.apply_resource(make_resource(name="eks", resource_id="aws-eks"))
        mgr.apply_resource(make_resource(name="gke", resource_id="gcp-gke",
                                          provider=CloudProvider.GCP))
        summary = mgr.state_summary()
        assert summary["aws_resources"] == 1
        assert summary["gcp_resources"] == 1

    def test_security_audit_returns_results(self):
        mgr = MultiCloudInfraManager("production")
        mgr.apply_resource(make_resource())
        audit = mgr.security_audit()
        assert "total_resources" in audit
        assert "compliance_pct" in audit

    def test_cost_report_structure(self):
        mgr = MultiCloudInfraManager("production")
        mgr.apply_resource(make_resource(rtype=ResourceType.COMPUTE, cost=0.5))
        report = mgr.cost_report({"aws-test-eks": {"cpu_util_pct": 5.0}})
        assert "current_monthly_cost" in report
        assert "potential_monthly_savings" in report
