"""
Kafka Cluster Manager for FinTech Trading Platforms
Handles broker health monitoring, partition rebalancing, consumer lag alerting,
dead-letter queue automation, and SASL/TLS security configuration.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import time
import math


class BrokerState(Enum):
    ONLINE = "online"
    OFFLINE = "offline"
    RECOVERING = "recovering"
    UNDER_REPLICATED = "under_replicated"


class ConsumerGroupState(Enum):
    STABLE = "stable"
    REBALANCING = "rebalancing"
    DEAD = "dead"
    EMPTY = "empty"


class AlertSeverity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class KafkaBroker:
    broker_id: int
    host: str
    port: int = 9092
    state: BrokerState = BrokerState.ONLINE
    leader_partition_count: int = 0
    follower_partition_count: int = 0
    messages_in_per_sec: float = 0.0
    bytes_in_per_sec: float = 0.0
    bytes_out_per_sec: float = 0.0
    network_request_rate: float = 0.0
    rack_id: Optional[str] = None

    def is_healthy(self) -> bool:
        return self.state == BrokerState.ONLINE

    def load_score(self) -> float:
        """Composite load score (0-100) for rebalancing decisions."""
        partition_weight = (self.leader_partition_count * 2 + self.follower_partition_count) / 10
        throughput_weight = self.bytes_in_per_sec / (100 * 1024 * 1024)  # normalise to 100MB/s
        return min(100.0, (partition_weight + throughput_weight * 50) / 2)


@dataclass
class KafkaTopic:
    name: str
    partition_count: int
    replication_factor: int
    retention_ms: int = 604800000  # 7 days
    retention_bytes: int = -1  # unlimited
    min_insync_replicas: int = 2
    cleanup_policy: str = "delete"
    compression_type: str = "lz4"
    config: Dict = field(default_factory=dict)

    def is_trading_critical(self) -> bool:
        return any(k in self.name.lower() for k in ["trade", "order", "execution", "price"])

    def expected_replication_factor(self) -> int:
        return 3 if self.is_trading_critical() else 2

    def shard_count(self) -> int:
        """Total shard count = partitions * replication_factor."""
        return self.partition_count * self.replication_factor


@dataclass
class ConsumerGroup:
    group_id: str
    topic: str
    state: ConsumerGroupState = ConsumerGroupState.STABLE
    total_lag: int = 0
    partitions: int = 0
    active_consumers: int = 0
    last_commit_time: float = field(default_factory=time.time)

    def lag_per_consumer(self) -> float:
        if self.active_consumers == 0:
            return float(self.total_lag)
        return self.total_lag / self.active_consumers

    def lag_alert_severity(self, lag_threshold_warning: int = 10000,
                           lag_threshold_critical: int = 100000) -> AlertSeverity:
        if self.total_lag >= lag_threshold_critical:
            return AlertSeverity.CRITICAL
        if self.total_lag >= lag_threshold_warning:
            return AlertSeverity.WARNING
        return AlertSeverity.INFO

    def seconds_behind(self, messages_per_second: float) -> float:
        if messages_per_second <= 0:
            return float('inf')
        return self.total_lag / messages_per_second


@dataclass
class DeadLetterQueue:
    dlq_topic: str
    source_topic: str
    max_retry_count: int = 3
    retry_backoff_ms: int = 1000
    messages: List[Dict] = field(default_factory=list)

    def enqueue(self, message: Dict, failure_reason: str) -> None:
        retry_count = message.get("retry_count", 0)
        if retry_count < self.max_retry_count:
            self.messages.append({
                **message,
                "retry_count": retry_count + 1,
                "failure_reason": failure_reason,
                "next_retry_ms": int(time.time() * 1000) + self.retry_backoff_ms * (2 ** retry_count),
                "dlq_enqueued_at": time.time(),
            })

    def messages_ready_for_retry(self) -> List[Dict]:
        now_ms = int(time.time() * 1000)
        return [m for m in self.messages if m.get("next_retry_ms", 0) <= now_ms]

    def dead_messages(self) -> List[Dict]:
        return [m for m in self.messages if m.get("retry_count", 0) >= self.max_retry_count]

    def purge_dead_messages(self) -> int:
        dead = self.dead_messages()
        for m in dead:
            self.messages.remove(m)
        return len(dead)

    def queue_depth(self) -> int:
        return len(self.messages)


class PartitionRebalancer:
    """Distributes partitions evenly across brokers with rack-awareness."""

    def calculate_imbalance(self, brokers: List[KafkaBroker]) -> float:
        if not brokers:
            return 0.0
        online = [b for b in brokers if b.is_healthy()]
        if not online:
            return 0.0
        scores = [b.load_score() for b in online]
        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        return math.sqrt(variance)  # standard deviation as imbalance metric

    def propose_reassignment(
        self, brokers: List[KafkaBroker], topic: KafkaTopic
    ) -> List[Dict]:
        online = [b for b in brokers if b.is_healthy()]
        if not online:
            return []

        # Sort by load score ascending (least loaded first)
        sorted_brokers = sorted(online, key=lambda b: b.load_score())
        assignments = []

        for partition_id in range(topic.partition_count):
            leader_idx = partition_id % len(sorted_brokers)
            replicas = []
            for i in range(min(topic.replication_factor, len(sorted_brokers))):
                replica_idx = (leader_idx + i) % len(sorted_brokers)
                replicas.append(sorted_brokers[replica_idx].broker_id)
            assignments.append({
                "topic": topic.name,
                "partition": partition_id,
                "replicas": replicas,
                "leader": replicas[0],
            })

        return assignments

    def rack_aware_assignment(
        self, brokers: List[KafkaBroker], topic: KafkaTopic
    ) -> List[Dict]:
        rack_map: Dict[str, List[KafkaBroker]] = {}
        for broker in brokers:
            if broker.is_healthy():
                rack = broker.rack_id or "default"
                rack_map.setdefault(rack, []).append(broker)

        if not rack_map:
            return []

        racks = list(rack_map.keys())
        assignments = []

        for partition_id in range(topic.partition_count):
            replicas = []
            for i in range(min(topic.replication_factor, len(racks))):
                rack = racks[(partition_id + i) % len(racks)]
                broker = min(rack_map[rack], key=lambda b: b.load_score())
                replicas.append(broker.broker_id)
            assignments.append({
                "topic": topic.name,
                "partition": partition_id,
                "replicas": replicas,
                "leader": replicas[0],
                "rack_spread": len(set(
                    b.rack_id for b in brokers if b.broker_id in replicas
                )),
            })

        return assignments


class KafkaSecurity:
    """SASL/TLS security configuration for Kafka clusters."""

    def __init__(self):
        self.principals: Dict[str, Dict] = {}
        self.acls: List[Dict] = []

    def create_service_account(self, name: str, role: str) -> Dict:
        principal_id = f"User:{hashlib.sha256(name.encode()).hexdigest()[:16]}"
        self.principals[name] = {
            "principal_id": principal_id,
            "name": name,
            "role": role,
            "created_at": time.time(),
        }
        return self.principals[name]

    def grant_acl(self, principal_name: str, topic_pattern: str,
                  operations: List[str]) -> Dict:
        principal = self.principals.get(principal_name)
        if not principal:
            raise ValueError(f"Principal {principal_name} not found")
        acl = {
            "principal": principal["principal_id"],
            "topic_pattern": topic_pattern,
            "operations": operations,
            "permission": "ALLOW",
            "granted_at": time.time(),
        }
        self.acls.append(acl)
        return acl

    def tls_config(self, cluster_name: str) -> Dict:
        return {
            "ssl.endpoint.identification.algorithm": "https",
            "ssl.truststore.location": f"/etc/kafka/ssl/{cluster_name}/truststore.jks",
            "ssl.keystore.location": f"/etc/kafka/ssl/{cluster_name}/keystore.jks",
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "SCRAM-SHA-512",
            "sasl.jaas.config": (
                f"org.apache.kafka.common.security.scram.ScramLoginModule required "
                f'username="{cluster_name}-service" password="[REDACTED]";'
            ),
        }

    def audit_acls(self, topic: str) -> List[Dict]:
        return [
            acl for acl in self.acls
            if topic.startswith(acl["topic_pattern"].rstrip("*")) or
               acl["topic_pattern"] == "*"
        ]


class KafkaClusterManager:
    """Top-level Kafka cluster operations manager."""

    def __init__(self, cluster_name: str):
        self.cluster_name = cluster_name
        self.brokers: Dict[int, KafkaBroker] = {}
        self.topics: Dict[str, KafkaTopic] = {}
        self.consumer_groups: Dict[str, ConsumerGroup] = {}
        self.dlqs: Dict[str, DeadLetterQueue] = {}
        self.rebalancer = PartitionRebalancer()
        self.security = KafkaSecurity()

    def add_broker(self, broker: KafkaBroker) -> None:
        self.brokers[broker.broker_id] = broker

    def create_topic(self, topic: KafkaTopic) -> None:
        self.topics[topic.name] = topic
        if topic.is_trading_critical():
            dlq_name = f"{topic.name}.dlq"
            self.dlqs[dlq_name] = DeadLetterQueue(
                dlq_topic=dlq_name,
                source_topic=topic.name,
            )

    def register_consumer_group(self, group: ConsumerGroup) -> None:
        self.consumer_groups[group.group_id] = group

    def health_check(self) -> Dict:
        total = len(self.brokers)
        online = sum(1 for b in self.brokers.values() if b.is_healthy())
        under_rep = sum(
            1 for b in self.brokers.values()
            if b.state == BrokerState.UNDER_REPLICATED
        )
        return {
            "cluster": self.cluster_name,
            "total_brokers": total,
            "online_brokers": online,
            "offline_brokers": total - online,
            "under_replicated_brokers": under_rep,
            "healthy": online == total and under_rep == 0,
            "total_topics": len(self.topics),
            "consumer_groups": len(self.consumer_groups),
        }

    def consumer_lag_report(self) -> List[Dict]:
        alerts = []
        for group in self.consumer_groups.values():
            severity = group.lag_alert_severity()
            if severity != AlertSeverity.INFO:
                alerts.append({
                    "group_id": group.group_id,
                    "topic": group.topic,
                    "total_lag": group.total_lag,
                    "lag_per_consumer": round(group.lag_per_consumer(), 1),
                    "severity": severity.value,
                    "state": group.state.value,
                })
        alerts.sort(key=lambda x: x["total_lag"], reverse=True)
        return alerts

    def rebalance_cluster(self) -> Dict:
        online_brokers = [b for b in self.brokers.values() if b.is_healthy()]
        imbalance = self.rebalancer.calculate_imbalance(online_brokers)
        reassignments = []
        for topic in self.topics.values():
            plan = self.rebalancer.rack_aware_assignment(online_brokers, topic)
            reassignments.extend(plan)
        return {
            "cluster": self.cluster_name,
            "pre_rebalance_imbalance": round(imbalance, 2),
            "topics_rebalanced": len(self.topics),
            "partition_reassignments": len(reassignments),
            "estimated_rebalance_duration_minutes": max(1, len(reassignments) // 10),
        }

    def dlq_summary(self) -> Dict:
        return {
            dlq_name: {
                "source_topic": dlq.source_topic,
                "queue_depth": dlq.queue_depth(),
                "ready_for_retry": len(dlq.messages_ready_for_retry()),
                "permanently_dead": len(dlq.dead_messages()),
            }
            for dlq_name, dlq in self.dlqs.items()
        }
