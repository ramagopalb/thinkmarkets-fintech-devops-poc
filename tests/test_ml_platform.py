"""Tests for ML Platform — KubeFlow, SageMaker, A/B testing, RAG."""
import pytest
import time
from ml_platform import (
    ModelState, GpuType, VectorIndexType,
    GpuNode, ModelVersion, ABDeployment, VectorIndex,
    KubeFlowPipeline, SageMakerDeployer, RAGOrchestrator, MLPlatform,
)


def make_gpu_node(node_id="gpu-1", gpu_type=GpuType.A100, gpu_count=8,
                   utilisation=40.0, cost=8.0):
    return GpuNode(
        node_id=node_id,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        cpu_cores=96,
        memory_gb=768,
        gpu_memory_gb=80,
        utilisation_pct=utilisation,
        cost_per_hour=cost,
    )


def make_model(model_id="price-predictor", version="v1.2",
               state=ModelState.VALIDATING, accuracy=0.92, latency=45.0):
    return ModelVersion(
        model_id=model_id,
        version=version,
        framework="pytorch",
        algorithm="transformer",
        training_dataset="market-data-2025",
        metrics={"accuracy": accuracy, "auc": 0.95},
        state=state,
        inference_latency_ms=latency,
        gpu_required=True,
        gpu_memory_gb=16,
    )


def make_vector_index(name="market-embeddings", dims=1536, index_type=VectorIndexType.HNSW,
                       docs=500_000):
    return VectorIndex(
        index_name=name,
        dimensions=dims,
        index_type=index_type,
        document_count=docs,
    )


class TestGpuNode:
    def test_available_gpus(self):
        node = make_gpu_node(gpu_count=8)
        assert node.available_gpus() == 8
        assert node.available_gpus(allocated=3) == 5

    def test_available_gpus_no_negative(self):
        node = make_gpu_node(gpu_count=2)
        assert node.available_gpus(allocated=5) == 0

    def test_not_saturated_at_40pct(self):
        node = make_gpu_node(utilisation=40.0)
        assert node.is_saturated() is False

    def test_saturated_at_95pct(self):
        node = make_gpu_node(utilisation=95.0)
        assert node.is_saturated() is True

    def test_cost_per_gpu_hour(self):
        node = make_gpu_node(gpu_count=8, cost=8.0)
        assert node.cost_per_gpu_hour() == pytest.approx(1.0)


class TestModelVersion:
    def test_version_hash_deterministic(self):
        m1 = make_model(model_id="m", version="v1")
        m2 = make_model(model_id="m", version="v1")
        assert m1.version_hash() == m2.version_hash()

    def test_version_hash_differs_on_version(self):
        m1 = make_model(version="v1")
        m2 = make_model(version="v2")
        assert m1.version_hash() != m2.version_hash()

    def test_promotion_ready_good_model(self):
        model = make_model(state=ModelState.VALIDATING, accuracy=0.92, latency=45.0)
        assert model.is_promotion_ready() is True

    def test_not_ready_wrong_state(self):
        model = make_model(state=ModelState.TRAINING, accuracy=0.95, latency=20.0)
        assert model.is_promotion_ready() is False

    def test_not_ready_low_accuracy(self):
        model = make_model(state=ModelState.VALIDATING, accuracy=0.70, latency=50.0)
        assert model.is_promotion_ready() is False

    def test_not_ready_high_latency(self):
        model = make_model(state=ModelState.VALIDATING, accuracy=0.95, latency=250.0)
        assert model.is_promotion_ready() is False

    def test_not_ready_zero_latency(self):
        model = make_model(state=ModelState.VALIDATING, accuracy=0.95, latency=0.0)
        assert model.is_promotion_ready() is False


class TestABDeployment:
    def test_traffic_split_sums_to_100(self):
        m_a = make_model(version="v1")
        m_b = make_model(version="v2")
        dep = ABDeployment("dep-1", m_a, m_b, traffic_split_a_pct=90.0)
        assert dep.traffic_split_a_pct + dep.traffic_split_b_pct == pytest.approx(100.0)

    def test_conversion_rate_zero_without_obs(self):
        m_a = make_model(version="v1")
        m_b = make_model(version="v2")
        dep = ABDeployment("dep-1", m_a, m_b)
        assert dep.conversion_rate_a() == 0.0
        assert dep.conversion_rate_b() == 0.0

    def test_no_winner_insufficient_data(self):
        m_a = make_model(version="v1")
        m_b = make_model(version="v2")
        dep = ABDeployment("dep-1", m_a, m_b, traffic_split_a_pct=90.0)
        dep.observations_a = 10
        dep.observations_b = 5
        assert dep.winner() is None

    def test_winner_b_with_sufficient_data(self):
        m_a = make_model(version="v1")
        m_b = make_model(version="v2")
        dep = ABDeployment("dep-1", m_a, m_b, traffic_split_a_pct=50.0,
                           min_observations=100)
        dep.observations_a = 1000
        dep.conversions_a = 100  # 10%
        dep.observations_b = 1000
        dep.conversions_b = 200  # 20% > 10% * 1.05
        assert dep.winner() == "B"

    def test_summary_has_required_keys(self):
        m_a = make_model(version="v1")
        m_b = make_model(version="v2")
        dep = ABDeployment("dep-1", m_a, m_b)
        summary = dep.summary()
        required_keys = ["deployment_id", "model_a", "model_b", "winner",
                         "sufficient_data", "observations_a", "observations_b"]
        for key in required_keys:
            assert key in summary


class TestVectorIndex:
    def test_estimated_memory_hnsw(self):
        idx = make_vector_index(dims=1536, docs=100_000)
        # 100k * 1536 * 4 bytes * 1.5 HNSW overhead / (1024^2) ≈ 877 MB
        mem = idx.estimated_memory_mb()
        assert mem > 800
        assert mem < 1100

    def test_flat_search_latency_increases_with_docs(self):
        idx_small = VectorIndex("idx", 128, VectorIndexType.FLAT, document_count=100_000)
        idx_large = VectorIndex("idx", 128, VectorIndexType.FLAT, document_count=10_000_000)
        assert idx_large.search_latency_estimate_ms() > idx_small.search_latency_estimate_ms()

    def test_hnsw_search_latency_sublinear(self):
        idx_small = make_vector_index(docs=1_000, index_type=VectorIndexType.HNSW)
        idx_large = make_vector_index(docs=10_000_000, index_type=VectorIndexType.HNSW)
        ratio = idx_large.search_latency_estimate_ms() / idx_small.search_latency_estimate_ms()
        assert ratio < 5.0  # Sublinear growth (log scale)

    def test_index_config_hnsw(self):
        idx = make_vector_index(index_type=VectorIndexType.HNSW)
        config = idx.index_config()
        assert "ef_construction" in config
        assert "m" in config

    def test_index_config_flat_no_hnsw_params(self):
        idx = make_vector_index(index_type=VectorIndexType.FLAT)
        config = idx.index_config()
        assert "ef_construction" not in config


class TestKubeFlowPipeline:
    def test_add_step(self):
        pipeline = KubeFlowPipeline("training-pipeline")
        pipeline.add_step(
            "preprocess", "python:3.11", ["python", "preprocess.py"],
            cpu="4", memory="16Gi"
        )
        assert len(pipeline.steps) == 1

    def test_gpu_step_adds_resource_limit(self):
        pipeline = KubeFlowPipeline("training-pipeline")
        pipeline.add_step(
            "train", "pytorch:2.0", ["python", "train.py"],
            gpu_count=4, gpu_type=GpuType.A100
        )
        step = pipeline.steps[0]
        assert step["resources"]["limits"].get("nvidia.com/gpu") == 4

    def test_schedule_gpu_workload_returns_node(self):
        pipeline = KubeFlowPipeline("training-pipeline")
        pipeline.add_gpu_node(make_gpu_node("gpu-1", GpuType.A100, 8))
        node = pipeline.schedule_gpu_workload(4, GpuType.A100)
        assert node is not None
        assert node.gpu_type == GpuType.A100

    def test_schedule_gpu_insufficient_capacity(self):
        pipeline = KubeFlowPipeline("training-pipeline")
        pipeline.add_gpu_node(make_gpu_node("gpu-1", GpuType.A100, 2))
        node = pipeline.schedule_gpu_workload(8, GpuType.A100)
        assert node is None

    def test_run_pipeline_creates_run(self):
        pipeline = KubeFlowPipeline("training-pipeline")
        result = pipeline.run_pipeline({"epochs": 10})
        assert "run_id" in result
        assert result["status"] == "running"
        assert len(pipeline.run_history) == 1


class TestSageMakerDeployer:
    def test_register_model(self):
        deployer = SageMakerDeployer()
        model = make_model()
        arn = deployer.register_model(model)
        assert "sagemaker" in arn.lower()
        assert model.model_id in arn

    def test_create_endpoint(self):
        deployer = SageMakerDeployer()
        model = make_model()
        endpoint = deployer.create_endpoint("trading-inference", model)
        assert endpoint["status"] == "InService"
        assert "endpoint_url" in endpoint

    def test_update_endpoint_traffic_valid(self):
        deployer = SageMakerDeployer()
        model = make_model()
        deployer.create_endpoint("trading-inference", model)
        result = deployer.update_endpoint_traffic(
            "trading-inference",
            [{"variant": "A", "weight": 90}, {"variant": "B", "weight": 10}]
        )
        assert "variants" in result

    def test_update_endpoint_invalid_weights(self):
        deployer = SageMakerDeployer()
        model = make_model()
        deployer.create_endpoint("ep", model)
        with pytest.raises(ValueError, match="sum to 100"):
            deployer.update_endpoint_traffic("ep", [{"weight": 60}, {"weight": 60}])

    def test_list_endpoints(self):
        deployer = SageMakerDeployer()
        model = make_model()
        deployer.create_endpoint("ep-1", model)
        deployer.create_endpoint("ep-2", make_model(version="v2"))
        endpoints = deployer.list_endpoints()
        assert len(endpoints) == 2


class TestMLPlatform:
    def test_register_and_promote_model(self):
        platform = MLPlatform("production")
        model = make_model(state=ModelState.VALIDATING, accuracy=0.93, latency=50.0)
        platform.register_model(model)
        endpoint = platform.promote_to_production(model, "trading-ep")
        assert model.state == ModelState.PRODUCTION
        assert endpoint["status"] == "InService"

    def test_promote_not_ready_raises(self):
        platform = MLPlatform("production")
        model = make_model(state=ModelState.TRAINING, accuracy=0.50, latency=300.0)
        platform.register_model(model)
        with pytest.raises(ValueError):
            platform.promote_to_production(model, "ep")

    def test_start_ab_test(self):
        platform = MLPlatform("production")
        model_a = make_model(version="v1")
        model_b = make_model(version="v2")
        deployment = platform.start_ab_test("ab-1", model_a, model_b, 10.0)
        assert deployment.traffic_split_b_pct == pytest.approx(10.0)
        assert model_b.state == ModelState.SHADOW

    def test_platform_summary_keys(self):
        platform = MLPlatform("production")
        summary = platform.platform_summary()
        assert "environment" in summary
        assert "total_models" in summary
        assert "rag_system" in summary
