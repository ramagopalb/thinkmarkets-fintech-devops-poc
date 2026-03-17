"""Tests for KafkaClusterManager — broker health, consumer lag, DLQ, rebalancing."""
import pytest
import time
from kafka_cluster_manager import (
    BrokerState, ConsumerGroupState, AlertSeverity,
    KafkaBroker, KafkaTopic, ConsumerGroup, DeadLetterQueue,
    PartitionRebalancer, KafkaSecurity, KafkaClusterManager,
)


def make_broker(broker_id=1, state=BrokerState.ONLINE, leaders=10, followers=20,
                msgs_per_sec=5000.0, rack="rack-a"):
    return KafkaBroker(
        broker_id=broker_id,
        host=f"kafka-broker-{broker_id}.internal",
        state=state,
        leader_partition_count=leaders,
        follower_partition_count=followers,
        messages_in_per_sec=msgs_per_sec,
        rack_id=rack,
    )


def make_topic(name="trades.execution", partitions=12, rf=3, trading=True):
    return KafkaTopic(
        name=name,
        partition_count=partitions,
        replication_factor=rf,
    )


def make_consumer_group(group_id="trade-consumer", topic="trades.execution",
                         lag=0, consumers=3):
    return ConsumerGroup(
        group_id=group_id,
        topic=topic,
        total_lag=lag,
        active_consumers=consumers,
        state=ConsumerGroupState.STABLE,
    )


class TestKafkaBroker:
    def test_healthy_broker(self):
        broker = make_broker()
        assert broker.is_healthy() is True

    def test_offline_broker_not_healthy(self):
        broker = make_broker(state=BrokerState.OFFLINE)
        assert broker.is_healthy() is False

    def test_load_score_range(self):
        broker = make_broker(leaders=50, followers=100)
        score = broker.load_score()
        assert 0.0 <= score <= 100.0

    def test_load_score_increases_with_partitions(self):
        low = make_broker(leaders=5, followers=5)
        high = make_broker(leaders=100, followers=200)
        assert high.load_score() > low.load_score()


class TestKafkaTopic:
    def test_trading_critical_detection(self):
        topic = make_topic(name="trades.execution")
        assert topic.is_trading_critical() is True

    def test_non_trading_topic(self):
        topic = make_topic(name="user.profiles")
        assert topic.is_trading_critical() is False

    def test_replication_factor_trading(self):
        topic = make_topic(name="orders.placed")
        assert topic.expected_replication_factor() == 3

    def test_replication_factor_normal(self):
        topic = make_topic(name="metrics.system")
        assert topic.expected_replication_factor() == 2

    def test_shard_count(self):
        topic = KafkaTopic(name="test", partition_count=6, replication_factor=3)
        assert topic.shard_count() == 18


class TestConsumerGroup:
    def test_lag_per_consumer(self):
        group = make_consumer_group(lag=300, consumers=3)
        assert group.lag_per_consumer() == pytest.approx(100.0)

    def test_lag_per_consumer_no_consumers(self):
        group = make_consumer_group(lag=1000, consumers=0)
        assert group.lag_per_consumer() == float(1000)

    def test_lag_alert_info(self):
        group = make_consumer_group(lag=500)
        assert group.lag_alert_severity() == AlertSeverity.INFO

    def test_lag_alert_warning(self):
        group = make_consumer_group(lag=50000)
        assert group.lag_alert_severity() == AlertSeverity.WARNING

    def test_lag_alert_critical(self):
        group = make_consumer_group(lag=200000)
        assert group.lag_alert_severity() == AlertSeverity.CRITICAL

    def test_seconds_behind(self):
        group = make_consumer_group(lag=10000)
        assert group.seconds_behind(1000.0) == pytest.approx(10.0)

    def test_seconds_behind_zero_rate(self):
        group = make_consumer_group(lag=1000)
        assert group.seconds_behind(0) == float('inf')


class TestDeadLetterQueue:
    def test_enqueue_adds_message(self):
        dlq = DeadLetterQueue("trades.dlq", "trades")
        dlq.enqueue({"id": "msg-1"}, "parse error")
        assert dlq.queue_depth() == 1

    def test_enqueue_increments_retry_count(self):
        dlq = DeadLetterQueue("trades.dlq", "trades")
        dlq.enqueue({"id": "msg-1", "retry_count": 0}, "timeout")
        assert dlq.messages[0]["retry_count"] == 1

    def test_max_retry_count_not_enqueued(self):
        dlq = DeadLetterQueue("trades.dlq", "trades", max_retry_count=3)
        dlq.enqueue({"id": "msg-1", "retry_count": 3}, "final failure")
        assert dlq.queue_depth() == 0

    def test_dead_messages(self):
        dlq = DeadLetterQueue("trades.dlq", "trades", max_retry_count=3)
        dlq.enqueue({"id": "m1", "retry_count": 0}, "err")  # retry_count becomes 1
        dlq.enqueue({"id": "m2", "retry_count": 2}, "err")  # retry_count becomes 3 → dead
        dead = dlq.dead_messages()
        assert len(dead) == 1
        assert dead[0]["id"] == "m2"

    def test_purge_dead_messages(self):
        dlq = DeadLetterQueue("trades.dlq", "trades", max_retry_count=3)
        dlq.enqueue({"id": "m1", "retry_count": 2}, "err")  # becomes dead
        purged = dlq.purge_dead_messages()
        assert purged == 1
        assert dlq.queue_depth() == 0


class TestPartitionRebalancer:
    def test_imbalance_zero_with_one_broker(self):
        rebalancer = PartitionRebalancer()
        broker = make_broker()
        assert rebalancer.calculate_imbalance([broker]) == pytest.approx(0.0)

    def test_rack_aware_assignment_count(self):
        rebalancer = PartitionRebalancer()
        brokers = [
            make_broker(1, rack="rack-a"),
            make_broker(2, rack="rack-b"),
            make_broker(3, rack="rack-c"),
        ]
        topic = make_topic(partitions=6, rf=3)
        assignments = rebalancer.rack_aware_assignment(brokers, topic)
        assert len(assignments) == 6

    def test_rack_aware_assignment_leader_in_replicas(self):
        rebalancer = PartitionRebalancer()
        brokers = [make_broker(i, rack=f"rack-{i}") for i in range(1, 4)]
        topic = make_topic(partitions=3, rf=2)
        assignments = rebalancer.rack_aware_assignment(brokers, topic)
        for a in assignments:
            assert a["leader"] in a["replicas"]

    def test_propose_reassignment_respects_rf(self):
        rebalancer = PartitionRebalancer()
        brokers = [make_broker(i) for i in range(1, 4)]
        topic = make_topic(partitions=4, rf=2)
        assignments = rebalancer.propose_reassignment(brokers, topic)
        for a in assignments:
            assert len(a["replicas"]) == 2


class TestKafkaSecurity:
    def test_create_service_account(self):
        sec = KafkaSecurity()
        acct = sec.create_service_account("trading-service", "producer")
        assert acct["name"] == "trading-service"
        assert acct["role"] == "producer"
        assert "principal_id" in acct

    def test_grant_acl(self):
        sec = KafkaSecurity()
        sec.create_service_account("svc", "producer")
        acl = sec.grant_acl("svc", "trades.*", ["WRITE", "DESCRIBE"])
        assert acl["operations"] == ["WRITE", "DESCRIBE"]
        assert "ALLOW" == acl["permission"]

    def test_grant_acl_unknown_principal_raises(self):
        sec = KafkaSecurity()
        with pytest.raises(ValueError):
            sec.grant_acl("nonexistent", "topic", ["READ"])

    def test_tls_config_structure(self):
        sec = KafkaSecurity()
        config = sec.tls_config("prod-cluster")
        assert config["security.protocol"] == "SASL_SSL"
        assert "ssl.truststore.location" in config

    def test_audit_acls(self):
        sec = KafkaSecurity()
        sec.create_service_account("svc", "producer")
        sec.grant_acl("svc", "trades.", ["WRITE"])
        acls = sec.audit_acls("trades.execution")
        assert len(acls) >= 1


class TestKafkaClusterManager:
    def test_health_check_all_online(self):
        mgr = KafkaClusterManager("trading-cluster")
        for i in range(1, 4):
            mgr.add_broker(make_broker(i))
        health = mgr.health_check()
        assert health["healthy"] is True
        assert health["online_brokers"] == 3

    def test_health_check_with_offline_broker(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.add_broker(make_broker(1))
        mgr.add_broker(make_broker(2, state=BrokerState.OFFLINE))
        health = mgr.health_check()
        assert health["healthy"] is False
        assert health["offline_brokers"] == 1

    def test_dlq_created_for_trading_topic(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.create_topic(make_topic("trades.execution"))
        assert "trades.execution.dlq" in mgr.dlqs

    def test_no_dlq_for_non_trading_topic(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.create_topic(make_topic("system.metrics"))
        assert len(mgr.dlqs) == 0

    def test_consumer_lag_report_no_alerts_when_ok(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.register_consumer_group(make_consumer_group(lag=100))
        alerts = mgr.consumer_lag_report()
        assert len(alerts) == 0

    def test_consumer_lag_report_with_critical_lag(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.register_consumer_group(make_consumer_group(lag=500000))
        alerts = mgr.consumer_lag_report()
        assert len(alerts) == 1
        assert alerts[0]["severity"] == "critical"

    def test_rebalance_cluster(self):
        mgr = KafkaClusterManager("trading-cluster")
        for i in range(1, 4):
            mgr.add_broker(make_broker(i, rack=f"rack-{i}"))
        mgr.create_topic(make_topic("trades.execution", partitions=6))
        result = mgr.rebalance_cluster()
        assert result["topics_rebalanced"] == 1
        assert result["partition_reassignments"] == 6

    def test_dlq_summary(self):
        mgr = KafkaClusterManager("trading-cluster")
        mgr.create_topic(make_topic("trades.execution"))
        summary = mgr.dlq_summary()
        assert "trades.execution.dlq" in summary
