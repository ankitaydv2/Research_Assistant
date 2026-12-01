"""Mock Business Benchmark API providing structured reference context when external APIs are unavailable."""

from typing import Any
from langchain_core.tools import tool
from utils.logger import get_logger

logger = get_logger(__name__)


class MockBusinessAPI:
    """Simulated enterprise cloud & business benchmark API.

    Returns deterministic mock market benchmarks with explicit mock provenance
    so downstream agents distinguish external mock context from uploaded documents.
    """

    SOURCE_NAME = "Mock_Business_Benchmarks_API"

    _DATASETS: dict[str, dict[str, Any]] = {
        "aws": {
            "topic": "AWS Enterprise Cloud Benchmark (Mock Q4 Reference)",
            "metrics": {
                "enterprise_adoption_survey_pct": 68,
                "typical_sla_compute_pct": "99.99% (Multi-AZ EC2)",
                "cost_optimization_lever": "Savings Plans & Reserved Instances (up to 72% discount vs On-Demand)",
                "primary_enterprise_strength": "Broadest service catalog and mature global partner ecosystem",
            },
        },
        "azure": {
            "topic": "Microsoft Azure Enterprise Cloud Benchmark (Mock Q4 Reference)",
            "metrics": {
                "enterprise_adoption_survey_pct": 61,
                "typical_sla_compute_pct": "99.99% (Availability Zones VM)",
                "cost_optimization_lever": "Azure Hybrid Benefit & Reservations (up to 72-80% savings for Windows/SQL)",
                "primary_enterprise_strength": "Seamless Microsoft 365, Entra ID (Active Directory), and hybrid cloud integration",
            },
        },
        "security_governance": {
            "topic": "Enterprise Cloud Security & FinOps Governance Benchmark (Mock Reference)",
            "metrics": {
                "top_migration_blocker": "Cross-cloud IAM complexity and unexpected egress/data transfer fees",
                "recommended_practice": "Zero-trust identity federation, centralized tagging, and automated budget alerts",
            },
        },
    }

    @classmethod
    def query_benchmarks(cls, topic: str) -> list[dict[str, Any]]:
        """Return matching mock business benchmark records for a research topic."""
        if not topic or not topic.strip():
            raise ValueError("Benchmark query topic must not be empty.")

        q = topic.lower()
        matches: list[dict[str, Any]] = []

        if "aws" in q or "amazon" in q or "cloud" in q:
            matches.append(cls._format_record("aws"))
        if "azure" in q or "microsoft" in q or "cloud" in q:
            matches.append(cls._format_record("azure"))
        if any(k in q for k in ("security", "cost", "pricing", "governance", "enterprise", "compare", "migration")):
            matches.append(cls._format_record("security_governance"))

        if not matches:
            matches.append(cls._format_record("security_governance"))

        logger.info("MockBusinessAPI returned %d mock benchmark record(s) for topic.", len(matches))
        return matches

    @classmethod
    def _format_record(cls, key: str) -> dict[str, Any]:
        entry = cls._DATASETS[key]
        lines = [f"{entry['topic']} [SYNTHETIC MOCK API DATA]:"]
        for metric_k, metric_v in entry["metrics"].items():
            lines.append(f"- {metric_k}: {metric_v}")
        return {
            "source": cls.SOURCE_NAME,
            "page": "Mock-API",
            "origin": "mock_api",
            "is_mock": True,
            "text": "\n".join(lines),
            "raw_metrics": entry["metrics"],
        }


@tool("fetch_business_benchmarks")
def fetch_business_benchmarks(topic: str) -> list[dict[str, Any]]:
    """Fetch simulated enterprise business benchmarks (SLA, cost levers, adoption) for a topic.

    Note: Returns synthetic mock API records tagged with source='Mock_Business_Benchmarks_API'.
    """
    return MockBusinessAPI.query_benchmarks(topic)
