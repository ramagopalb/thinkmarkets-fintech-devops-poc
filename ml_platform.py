"""
ML Platform Infrastructure — KubeFlow + SageMaker + Vector Databases
Handles GPU node scheduling, model versioning, A/B deployment rollouts,
vector database provisioning, and RAG architecture deployment on Kubernetes.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import time
import math


class ModelState(Enum):
    TRAINING = "training"
    VALIDATING = "validating"
    STAGING = "staging"
    PRODUCTION = "production"
    SHADOW = "shadow"
    ARCHIVED = "archived"
    FAILED = "failed"


class GpuType(Enum):
    A100 = "nvidia-tesla-a100"
    V100 = "nvidia-tesla-v100"
    T4 = "nvidia-tesla-t4"
    A10G = "nvidia-a10g"


class VectorIndexType(Enum):
    HNSW = "hnsw"
    IVF_FLAT = "ivf_flat"
    IVF_PQ = "ivf_pq"
    FLAT = "flat"


@dataclass
class GpuNode:
    node_id: str
    gpu_type: GpuType
    gpu_count: int
    cpu_cores: int
    memory_gb: int
    gpu_memory_gb: int
    node_pool: str = "gpu-pool"
    utilisation_pct: float = 0.0
    allocated_pods: int = 0
    cost_per_hour: float = 0.0

    def available_gpus(self, allocated: int = 0) -> int:
        return max(0, self.gpu_count - allocated)

    def is_saturated(self) -> bool:
        return self.utilisation_pct >= 90.0

    def cost_per_gpu_hour(self) -> float:
        return self.cost_per_hour / max(self.gpu_count, 1)


@dataclass
class ModelVersion:
    model_id: str
    version: str
    framework: str  # pytorch, tensorflow, sklearn, xgboost
    algorithm: str
    training_dataset: str
    metrics: Dict[str, float] = field(default_factory=dict)
    state: ModelState = ModelState.TRAINING
    created_at: float = field(default_factory=time.time)
    artifact_uri: str = ""
    gpu_required: bool = False
    gpu_memory_gb: int = 0
    inference_latency_ms: float = 0.0

    def version_hash(self) -> str:
        return hashlib.sha256(
            f"{self.model_id}{self.version}{self.training_dataset}".encode()
        ).hexdigest()[:16]

    def is_promotion_ready(self, min_accuracy: float = 0.85) -> bool:
        accuracy = self.metrics.get("accuracy", self.metrics.get("auc", 0.0))
        return (
            self.state == ModelState.VALIDATING and
            accuracy >= min_accuracy and
            self.inference_latency_ms > 0 and
            self.inference_latency_ms < 200
        )


@dataclass
class ABDeployment:
    deployment_id: str
    model_a: ModelVersion
    model_b: ModelVersion
    traffic_split_a_pct: float = 90.0
    start_time: float = field(default_factory=time.time)
    observations_a: int = 0
    observations_b: int = 0
    conversions_a: int = 0
    conversions_b: int = 0
    min_observations: int = 1000

    @property
    def traffic_split_b_pct(self) -> float:
        return 100.0 - self.traffic_split_a_pct

    def conversion_rate_a(self) -> float:
        if self.observations_a == 0:
            return 0.0
        return self.conversions_a / self.observations_a

    def conversion_rate_b(self) -> float:
        if self.observations_b == 0:
            return 0.0
        return self.conversions_b / self.observations_b

    def has_sufficient_data(self) -> bool:
        return (self.observations_a >= self.min_observations and
                self.observations_b >= int(self.min_observations * self.traffic_split_b_pct / 100))

    def winner(self) -> Optional[str]:
        if not self.has_sufficient_data():
            return None
        if self.conversion_rate_b() > self.conversion_rate_a() * 1.05:
            return "B"
        if self.conversion_rate_a() > self.conversion_rate_b() * 1.05:
            return "A"
        return None  # No significant difference yet

    def summary(self) -> Dict:
        return {
            "deployment_id": self.deployment_id,
            "model_a": f"{self.model_a.model_id}@{self.model_a.version}",
            "model_b": f"{self.model_b.model_id}@{self.model_b.version}",
            "traffic_a_pct": self.traffic_split_a_pct,
            "traffic_b_pct": self.traffic_split_b_pct,
            "observations_a": self.observations_a,
            "observations_b": self.observations_b,
            "conversion_rate_a": round(self.conversion_rate_a(), 4),
            "conversion_rate_b": round(self.conversion_rate_b(), 4),
            "sufficient_data": self.has_sufficient_data(),
            "winner": self.winner(),
            "duration_hours": round((time.time() - self.start_time) / 3600, 1),
        }


@dataclass
class VectorIndex:
    index_name: str
    dimensions: int
    index_type: VectorIndexType
    document_count: int = 0
    embedding_model: str = "text-embedding-ada-002"
    similarity_metric: str = "cosine"
    ef_construction: int = 200  # HNSW param
    m: int = 16  # HNSW param
    created_at: float = field(default_factory=time.time)

    def estimated_memory_mb(self) -> float:
        bytes_per_vector = self.dimensions * 4  # float32
        overhead_factor = 1.5 if self.index_type == VectorIndexType.HNSW else 1.1
        return (self.document_count * bytes_per_vector * overhead_factor) / (1024 * 1024)

    def search_latency_estimate_ms(self, k: int = 10) -> float:
        if self.index_type == VectorIndexType.FLAT:
            return self.document_count / 1_000_000 * 100  # O(n) scan
        elif self.index_type == VectorIndexType.HNSW:
            return math.log(max(self.document_count, 1)) * 0.5 + k * 0.01
        return 5.0  # IVF variants

    def index_config(self) -> Dict:
        base = {
            "index_name": self.index_name,
            "dimensions": self.dimensions,
            "index_type": self.index_type.value,
            "similarity": self.similarity_metric,
            "embedding_model": self.embedding_model,
        }
        if self.index_type == VectorIndexType.HNSW:
            base.update({"ef_construction": self.ef_construction, "m": self.m})
        return base


class KubeFlowPipeline:
    """KubeFlow pipeline orchestrator with GPU scheduling."""

    def __init__(self, pipeline_name: str):
        self.pipeline_name = pipeline_name
        self.steps: List[Dict] = []
        self.gpu_nodes: Dict[str, GpuNode] = {}
        self.run_history: List[Dict] = []

    def add_gpu_node(self, node: GpuNode) -> None:
        self.gpu_nodes[node.node_id] = node

    def add_step(self, name: str, image: str, command: List[str],
                 gpu_count: int = 0, gpu_type: Optional[GpuType] = None,
                 cpu: str = "1", memory: str = "4Gi") -> None:
        self.steps.append({
            "name": name,
            "image": image,
            "command": command,
            "resources": {
                "requests": {"cpu": cpu, "memory": memory},
                "limits": {
                    "cpu": cpu,
                    "memory": memory,
                    **({"nvidia.com/gpu": gpu_count} if gpu_count > 0 else {}),
                },
            },
            "node_selector": (
                {"cloud.google.com/gke-accelerator": gpu_type.value}
                if gpu_type else {}
            ),
            "gpu_required": gpu_count > 0,
        })

    def schedule_gpu_workload(self, gpu_count_needed: int,
                               gpu_type: GpuType) -> Optional[GpuNode]:
        candidates = [
            n for n in self.gpu_nodes.values()
            if n.gpu_type == gpu_type and
               n.available_gpus() >= gpu_count_needed and
               not n.is_saturated()
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda n: n.utilisation_pct)

    def run_pipeline(self, params: Dict) -> Dict:
        run_id = hashlib.sha256(
            f"{self.pipeline_name}{time.time()}".encode()
        ).hexdigest()[:12]
        result = {
            "run_id": run_id,
            "pipeline": self.pipeline_name,
            "params": params,
            "steps": len(self.steps),
            "started_at": time.time(),
            "status": "running",
        }
        self.run_history.append(result)
        return result

    def pipeline_spec(self) -> Dict:
        return {
            "name": self.pipeline_name,
            "steps": self.steps,
            "gpu_nodes": len(self.gpu_nodes),
            "total_gpu_capacity": sum(n.gpu_count for n in self.gpu_nodes.values()),
        }


class SageMakerDeployer:
    """Manages SageMaker model deployment and endpoint configuration."""

    def __init__(self):
        self.endpoints: Dict[str, Dict] = {}
        self.model_registry: Dict[str, ModelVersion] = {}

    def register_model(self, model: ModelVersion) -> str:
        arn = f"arn:aws:sagemaker:eu-west-1:123456789:model/{model.model_id}/{model.version}"
        self.model_registry[model.version_hash()] = model
        return arn

    def create_endpoint(self, endpoint_name: str, model: ModelVersion,
                        instance_type: str = "ml.g4dn.xlarge",
                        instance_count: int = 1) -> Dict:
        endpoint = {
            "endpoint_name": endpoint_name,
            "model_id": model.model_id,
            "model_version": model.version,
            "instance_type": instance_type,
            "instance_count": instance_count,
            "status": "InService",
            "created_at": time.time(),
            "endpoint_url": f"https://runtime.sagemaker.eu-west-1.amazonaws.com/endpoints/{endpoint_name}/invocations",
        }
        self.endpoints[endpoint_name] = endpoint
        return endpoint

    def update_endpoint_traffic(self, endpoint_name: str,
                                 variants: List[Dict]) -> Dict:
        endpoint = self.endpoints.get(endpoint_name)
        if not endpoint:
            raise ValueError(f"Endpoint {endpoint_name} not found")

        total_weight = sum(v.get("weight", 0) for v in variants)
        if total_weight != 100:
            raise ValueError(f"Variant weights must sum to 100, got {total_weight}")

        endpoint["variants"] = variants
        endpoint["updated_at"] = time.time()
        return endpoint

    def list_endpoints(self) -> List[Dict]:
        return [
            {
                "name": name,
                "model": ep["model_id"],
                "status": ep["status"],
                "instances": ep["instance_count"],
            }
            for name, ep in self.endpoints.items()
        ]


class RAGOrchestrator:
    """RAG (Retrieval-Augmented Generation) architecture deployment."""

    def __init__(self):
        self.vector_indices: Dict[str, VectorIndex] = {}
        self.retrieval_pipelines: Dict[str, Dict] = {}

    def create_index(self, index: VectorIndex) -> None:
        self.vector_indices[index.index_name] = index

    def build_retrieval_pipeline(self, pipeline_name: str, index_name: str,
                                  top_k: int = 5, rerank: bool = True) -> Dict:
        index = self.vector_indices.get(index_name)
        if not index:
            raise ValueError(f"Index {index_name} not found")

        pipeline = {
            "pipeline_name": pipeline_name,
            "index": index_name,
            "top_k": top_k,
            "reranker_enabled": rerank,
            "embedding_model": index.embedding_model,
            "expected_latency_ms": round(
                index.search_latency_estimate_ms(top_k) + (20 if rerank else 0), 2
            ),
            "memory_requirement_mb": round(index.estimated_memory_mb(), 1),
        }
        self.retrieval_pipelines[pipeline_name] = pipeline
        return pipeline

    def rag_system_health(self) -> Dict:
        total_docs = sum(idx.document_count for idx in self.vector_indices.values())
        return {
            "vector_indices": len(self.vector_indices),
            "retrieval_pipelines": len(self.retrieval_pipelines),
            "total_indexed_documents": total_docs,
            "indices": {
                name: {
                    "dimensions": idx.dimensions,
                    "documents": idx.document_count,
                    "memory_mb": round(idx.estimated_memory_mb(), 1),
                    "p99_search_ms": round(idx.search_latency_estimate_ms(10), 2),
                }
                for name, idx in self.vector_indices.items()
            },
        }


class MLPlatform:
    """Unified ML platform: KubeFlow + SageMaker + Vector DB + A/B testing."""

    def __init__(self, environment: str = "production"):
        self.environment = environment
        self.kubeflow = KubeFlowPipeline(f"ml-training-{environment}")
        self.sagemaker = SageMakerDeployer()
        self.rag = RAGOrchestrator()
        self.model_registry: Dict[str, List[ModelVersion]] = {}
        self.ab_deployments: Dict[str, ABDeployment] = {}

    def register_model(self, model: ModelVersion) -> None:
        self.model_registry.setdefault(model.model_id, []).append(model)
        self.sagemaker.register_model(model)

    def promote_to_production(self, model: ModelVersion,
                               endpoint_name: str) -> Dict:
        if not model.is_promotion_ready():
            raise ValueError(
                f"Model {model.model_id}@{model.version} not ready for promotion: "
                f"metrics={model.metrics}, state={model.state.value}, "
                f"latency={model.inference_latency_ms}ms"
            )
        model.state = ModelState.PRODUCTION
        return self.sagemaker.create_endpoint(endpoint_name, model)

    def start_ab_test(self, deployment_id: str,
                       model_a: ModelVersion, model_b: ModelVersion,
                       initial_b_traffic_pct: float = 10.0) -> ABDeployment:
        deployment = ABDeployment(
            deployment_id=deployment_id,
            model_a=model_a,
            model_b=model_b,
            traffic_split_a_pct=100.0 - initial_b_traffic_pct,
        )
        model_b.state = ModelState.SHADOW
        self.ab_deployments[deployment_id] = deployment
        return deployment

    def platform_summary(self) -> Dict:
        models_in_prod = sum(
            1 for versions in self.model_registry.values()
            for v in versions if v.state == ModelState.PRODUCTION
        )
        return {
            "environment": self.environment,
            "total_models": sum(len(v) for v in self.model_registry.values()),
            "models_in_production": models_in_prod,
            "active_ab_tests": len(self.ab_deployments),
            "sagemaker_endpoints": len(self.sagemaker.endpoints),
            "rag_system": self.rag.rag_system_health(),
            "gpu_capacity": sum(
                n.gpu_count for n in self.kubeflow.gpu_nodes.values()
            ),
        }
