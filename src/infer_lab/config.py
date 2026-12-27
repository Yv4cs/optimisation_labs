"""Experiment definition, loaded from configs/experiments/*.yaml."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from .schema import Workload, level_label

Precision = Literal["fp16", "bf16", "fp8", "awq-int4"]


class DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["sharegpt", "long_context", "shared_prefix"]
    # long_context: prompt length in tokens; shared_prefix: length of the prefix every request shares
    input_len: int | None = None
    output_len: int = 256  # every request generates exactly this many tokens (ignore_eos); 0 for embeddings
    seed: int = 0

    @model_validator(mode="after")
    def _length_given_when_needed(self) -> DatasetSpec:
        if self.kind != "sharegpt" and self.input_len is None:
            raise ValueError(f"dataset.input_len is required for kind={self.kind}")
        return self


class Slo(BaseModel):
    """Per-request latency limits. A request meets the SLO when it succeeds within both (docs/methodology.md D-015)."""

    model_config = ConfigDict(extra="forbid")

    ttft_ms: float = 2000
    tpot_ms: float = 100


@dataclass(frozen=True)
class Level:
    """A sweep point: `concurrency` requests always in flight, or Poisson arrivals at `request_rate` per second."""

    concurrency: int | None = None
    request_rate: float | None = None

    @property
    def label(self) -> str:
        return level_label(self.concurrency, self.request_rate)


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    name: str
    milestone: str
    runtime: Literal["vllm", "sglang", "trtllm"]
    model: str
    precision: Precision
    workload: Workload = "chat"  # batch and embeddings change how requests are sent (docs/methodology.md D-016)
    accuracy_reference: str | None = None  # experiment whose accuracy this one must keep (docs/methodology.md D-017)
    tp: int = Field(default=1, ge=1)
    dp: int = Field(default=1, ge=1)  # independent replicas, one server each
    max_num_seqs: int | None = None
    prefix_caching: bool = False
    max_model_len: int | None = None
    extra_server_args: list[str] = Field(default_factory=list)
    # trtllm only: LLM API options merged into the YAML file its server reads, e.g. cuda_graph_config
    trtllm_options: dict[str, Any] = Field(default_factory=dict)
    runtime_version: str | None = None  # set when the server runs outside this Python env
    interconnect: str = "PCIe"
    pod_hourly_usd: float = 0.0  # Kaggle is free
    port: int = 8000

    # The sweep: closed loop (`concurrency`, N requests always in flight) or open loop (`request_rates`, Poisson
    # arrivals per second, docs/methodology.md D-015). An experiment sets one of the two.
    concurrency: list[int] = Field(default_factory=list)
    request_rates: list[PositiveFloat] = Field(default_factory=list)
    slo: Slo = Field(default_factory=Slo)
    dataset: DatasetSpec
    min_requests: int = 32
    min_arrival_s: float = 0.0  # Poisson: keep arrivals coming at least this long, however high the rate
    client_processes: int = Field(default=1, ge=1)  # Poisson: processes that share the sending and reading (D-019)
    requests_per_slot: int = 4
    warmup_requests: int = 16
    repeats: int = Field(default=3, ge=1)
    max_cv: float = 0.05

    @model_validator(mode="after")
    def _one_kind_of_load(self) -> Experiment:
        if bool(self.concurrency) == bool(self.request_rates):
            raise ValueError("set exactly one of concurrency (closed loop) or request_rates (Poisson arrivals)")
        return self

    @model_validator(mode="after")
    def _workload_fits_the_load(self) -> Experiment:
        if self.workload == "batch" and self.request_rates:
            raise ValueError("a batch job sends every request at once: set concurrency to the job size")
        if self.workload == "embeddings" and self.dataset.output_len != 0:
            raise ValueError("embeddings generate no tokens: set dataset.output_len to 0")
        return self

    @model_validator(mode="after")
    def _options_fit_the_rest(self) -> Experiment:
        if self.trtllm_options and self.runtime != "trtllm":
            raise ValueError("trtllm_options only applies to runtime: trtllm")
        if (self.min_arrival_s or self.client_processes > 1) and not self.request_rates:
            raise ValueError("min_arrival_s and client_processes only apply to request_rates (Poisson arrivals)")
        return self

    @property
    def gpu_count(self) -> int:
        return self.tp * self.dp

    def features(self) -> list[str]:
        out = []
        if self.prefix_caching:
            out.append("prefix_caching")
        if self.max_num_seqs is not None:
            out.append(f"max_num_seqs={self.max_num_seqs}")
        if self.dataset.kind == "long_context":
            out.append(f"long_context={self.dataset.input_len}")
        if self.dataset.kind == "shared_prefix":
            out.append(f"shared_prefix={self.dataset.input_len}")
        if self.trtllm_options:
            out.append("trtllm_options=" + json.dumps(self.trtllm_options, sort_keys=True))
        if self.extra_server_args:
            out.append("args=" + " ".join(self.extra_server_args))
        return out

    def levels(self) -> list[Level]:
        return [Level(concurrency=c) for c in self.concurrency] + [Level(request_rate=q) for q in self.request_rates]

    def num_requests(self, level: Level) -> int:
        """Closed loop: enough that the server spends most of the run at the target concurrency (D-006).
        Poisson: min_requests, enough for a p99, or min_arrival_s of arrivals if that is more (D-015). Batch: the level is the job size (D-016)."""
        if level.request_rate is not None:
            return max(self.min_requests, math.ceil(level.request_rate * self.min_arrival_s))
        if self.workload == "batch":
            return level.concurrency
        return max(self.min_requests, self.requests_per_slot * level.concurrency)


def load_experiment(path: Path | str) -> Experiment:
    with open(path, encoding="utf-8") as f:
        return Experiment.model_validate(yaml.safe_load(f))
