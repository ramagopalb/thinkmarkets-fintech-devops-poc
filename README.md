# ThinkMarkets FinTech DevOps POC

A proof-of-concept demonstrating DevOps and SRE capabilities for a 24/7 fintech trading platform — covering multi-cloud infrastructure, Kafka streaming operations, ELK observability, ML platform management, and trading SRE automation.

## Architecture Overview

```
thinkmarkets-fintech-devops-poc/
├── multi_cloud_infra.py       # AWS + GCP resource management (Terraform state, cost optimisation, security)
├── kafka_cluster_manager.py   # Kafka broker health, consumer lag, DLQ, partition rebalancing
├── elk_observability.py       # Elasticsearch cluster, Logstash pipelines, OpenTelemetry tracing, Datadog metrics
├── ml_platform.py             # KubeFlow pipelines, SageMaker deployment, A/B testing, RAG orchestration
├── trading_sre.py             # Incident management, automated runbooks, SLO tracking, capacity planning
└── tests/                     # Pytest test suite (150+ tests)
```

## Modules

### `multi_cloud_infra.py` — AWS + GCP Multi-Cloud IaC
- **TerraformState**: resource registry with provider-aware querying and monthly cost estimation
- **CrossCloudNetworkManager**: VPC peering between AWS and GCP with route table management
- **CostOptimizer**: utilisation-based rightsizing recommendations with batch analysis
- **SecurityPolicyEnforcer**: tag compliance, encryption-at-rest, public access controls, audit reporting
- **MultiCloudInfraManager**: unified apply/destroy lifecycle with security and cost reporting

### `kafka_cluster_manager.py` — Kafka Cluster Operations
- **KafkaBroker**: health checks, load scoring, rack-aware partition tracking
- **KafkaTopic**: trading-critical detection (trades/orders/execution/price topics), replication factor enforcement
- **ConsumerGroup**: lag monitoring with INFO/WARNING/CRITICAL thresholds (10K/100K messages)
- **DeadLetterQueue**: DLQ auto-provisioned for trading-critical topics with retry count management
- **PartitionRebalancer**: rack-aware partition assignment and imbalance calculation
- **KafkaSecurity**: SASL/TLS config, ACL management, service account provisioning

### `elk_observability.py` — ELK Stack + Distributed Tracing
- **ElasticsearchCluster**: node health, index lifecycle, automatic rollover, shard allocation reporting
- **LogstashPipeline**: throughput estimation, saturation detection, pipeline config generation
- **DistributedTracer**: OpenTelemetry span recording, trace summarisation, p99 latency calculation
- **DatadogMetricAggregator**: metric recording, monitor creation, threshold-based alerting
- **ELKObservabilityStack**: unified ingestion, tracing, and Kibana dashboard configuration

### `ml_platform.py` — KubeFlow / SageMaker ML Platform
- **KubeFlowPipeline**: GPU-aware workload scheduling (A100/V100/T4), pipeline run management
- **SageMakerDeployer**: model registration, endpoint creation, traffic variant management
- **ABDeployment**: statistical A/B testing with conversion rate tracking and winner declaration
- **VectorIndex**: HNSW/FLAT/IVF index memory estimation and search latency modelling
- **RAGOrchestrator**: retrieval pipeline with optional reranking and latency estimation
- **MLPlatform**: end-to-end model lifecycle (register → validate → promote → shadow → A/B test)

### `trading_sre.py` — 24/7 Trading SRE Platform
- **TradingIncident**: SEV1–SEV4 severity, acknowledge/resolve workflow, timeline tracking, revenue impact
- **AutomatedRunbook**: step-by-step automation with approval gates, destructive-action detection, rollback
- **SloTracker**: error budget calculation (30/90-day windows), burn rate monitoring, at-risk flagging
- **CapacityPlanner**: linear regression forecasting with growth percentage and scaling recommendations
- **OnCallEscalationManager**: SLA-based escalation (SEV1: 5 min, SEV2: 15 min, SEV3: 60 min)
- **TradingSREPlatform**: unified incident detection, MTTR stats, SLO health reports, platform status

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Expected: **150+ tests, all passing**

## Key Design Decisions

- **No external dependencies** — all modules use Python stdlib only; no cloud SDK calls
- **Fintech-focused thresholds** — Kafka consumer lag alert at 100K (not generic 50K), SEV1 escalation at 5 min (not 15 min)
- **Trading-critical path detection** — topics and services containing "trade", "order", "execution", "price" get stricter SLAs and auto-DLQ provisioning
- **Rack-aware design** — Kafka partition assignment and Elasticsearch shard allocation both respect AZ/rack topology

## Tech Stack Demonstrated

AWS (EKS, EC2, S3, IAM, RDS) · GCP (GKE, Compute, Cloud SQL, GCS) · Terraform · Kubernetes · Kafka · Elasticsearch · Logstash · OpenTelemetry · Datadog · KubeFlow · SageMaker · Python 3.11
