import asyncio
import logging
import time
from typing import Any, Dict, Optional, List, Callable
from datetime import datetime, timedelta
import threading

# ------------------------------
# Base LLM Client
# ------------------------------

class BaseLLM:
    async def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    async def health_check(self) -> bool:
        raise NotImplementedError

# ------------------------------
# Model Metadata
# ------------------------------

class ModelMeta:
    def __init__(
        self,
        client: BaseLLM,
        name: str,
        cost: float = 0.01,
        rate_limit_per_minute: int = 60,
        circuit_breaker_threshold: int = 3,
        circuit_breaker_reset: int = 30,
        specialization: Optional[List[str]] = None,
        rate_limiter: Optional[Callable] = None,
    ):
        self.client = client
        self.name = name
        self.healthy = False
        self.failure_count = 0
        self.last_failure: Optional[datetime] = None
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_reset = timedelta(seconds=circuit_breaker_reset)
        self.latency_history: List[float] = []
        self.rate_limit_per_minute = rate_limit_per_minute
        self.requests_this_minute = 0
        self.minute_window_start = datetime.utcnow()
        self.cost = cost
        self.specialization = specialization or []
        self.lock = threading.Lock()
        self.rate_limiter = rate_limiter  # Optional distributed rate limiter

    def is_circuit_open(self) -> bool:
        if self.failure_count >= self.circuit_breaker_threshold:
            if datetime.utcnow() - (self.last_failure or datetime.utcnow()) < self.circuit_breaker_reset:
                return True
            self.failure_count = 0
        return False

    def can_make_request(self) -> bool:
        if self.rate_limiter:
            return self.rate_limiter(self.name)
        now = datetime.utcnow()
        with self.lock:
            if now - self.minute_window_start > timedelta(minutes=1):
                self.minute_window_start = now
                self.requests_this_minute = 0
            return self.requests_this_minute < self.rate_limit_per_minute

    def record_request(self, latency: float):
        with self.lock:
            self.requests_this_minute += 1
            self.latency_history.append(latency)
            self.latency_history = self.latency_history[-100:]

    @property
    def avg_latency(self) -> float:
        if not self.latency_history:
            return 0.0
        return sum(self.latency_history) / len(self.latency_history)

# ------------------------------
# Dynamic Model Switchboard
# ------------------------------

class DynamicModelSwitchboard:
    """
    Production-grade dynamic model switchboard:
    - Structured logging
    - Background health checks
    - Circuit breaker, rate limiting, retries
    - Extensible routing logic
    - Observability hooks
    """

    def __init__(
        self,
        models: Dict[str, BaseLLM],
        model_preferences: Optional[Dict[str, Dict[str, Any]]] = None,
        health_check_interval: int = 30,
        max_retries: int = 2,
        observability_hook: Optional[Callable] = None,
    ):
        self.logger = logging.getLogger("DynamicSwitchboard")
        self.logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}'
        )
        handler.setFormatter(formatter)
        if not self.logger.handlers:
            self.logger.addHandler(handler)

        self.models: Dict[str, ModelMeta] = {}
        for name, client in models.items():
            prefs = model_preferences.get(name, {}) if model_preferences else {}
            self.models[name] = ModelMeta(
                client=client,
                name=name,
                cost=prefs.get("cost", 0.01),
                rate_limit_per_minute=prefs.get("rate_limit_per_minute", 60),
                circuit_breaker_threshold=prefs.get("circuit_breaker_threshold", 3),
                circuit_breaker_reset=prefs.get("circuit_breaker_reset", 30),
                specialization=prefs.get("specialization", []),
                rate_limiter=prefs.get("rate_limiter"),
            )

        self.health_check_interval = health_check_interval
        self.max_retries = max_retries
        self.observability_hook = observability_hook
        self._health_check_task = asyncio.create_task(self._periodic_health_check())

    async def _periodic_health_check(self):
        while True:
            await self._update_health()
            await asyncio.sleep(self.health_check_interval)

    async def _update_health(self):
        tasks = {name: asyncio.create_task(meta.client.health_check()) for name, meta in self.models.items()}
        for name, task in tasks.items():
            meta = self.models[name]
            try:
                meta.healthy = await task
                self.logger.info(f"Health check {name}: {meta.healthy}")
            except Exception as e:
                meta.healthy = False
                self.logger.error(f"Health check failed {name}: {str(e)}")

    async def route_request(
        self,
        prompt: str,
        context_type: Optional[str] = None,
        **kwargs
    ) -> str:
        # Filter healthy and available models
        candidates = [
            (name, meta) for name, meta in self.models.items()
            if meta.healthy and not meta.is_circuit_open() and meta.can_make_request()
        ]

        if not candidates:
            self.logger.error("No available models to handle the request")
            raise RuntimeError("No available models to handle the request")

        # Routing logic: prioritize by context, cost, latency
        if context_type:
            candidates = [
                (n, m) for n, m in candidates if context_type in m.specialization or not m.specialization
            ] or candidates

        candidates.sort(key=lambda x: (x[1].cost, x[1].avg_latency))

        # Try candidates in order, with retries
        last_exception = None
        for model_name, meta in candidates:
            for attempt in range(self.max_retries + 1):
                try:
                    start = time.time()
                    response = await meta.client.generate(prompt, **kwargs)
                    latency = time.time() - start
                    meta.record_request(latency)
                    self.logger.info(
                        f"Routed to {model_name} | latency={latency:.2f}s | cost={meta.cost} | attempt={attempt+1}"
                    )
                    if self.observability_hook:
                        self.observability_hook(
                            model=model_name,
                            latency=latency,
                            cost=meta.cost,
                            success=True,
                            context_type=context_type,
                        )
                    return response
                except Exception as e:
                    meta.failure_count += 1
                    meta.last_failure = datetime.utcnow()
                    meta.healthy = False
                    self.logger.error(f"{model_name} failed (attempt {attempt+1}): {str(e)}")
                    last_exception = e
                    if self.observability_hook:
                        self.observability_hook(
                            model=model_name,
                            latency=None,
                            cost=meta.cost,
                            success=False,
                            context_type=context_type,
                            error=str(e),
                        )
                    await asyncio.sleep(2 ** attempt)  # Exponential backoff

        raise RuntimeError(f"All models failed: {last_exception}")

# ------------------------------
# Example Usage
# ------------------------------

# Example LLM clients (replace with real ones)
class GPT4Client(BaseLLM):
    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.1)
        return f"GPT4: {prompt}"

    async def health_check(self) -> bool:
        return True

class MistralClient(BaseLLM):
    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.2)
        return f"Mistral: {prompt}"

    async def health_check(self) -> bool:
        return True

class ClaudeClient(BaseLLM):
    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.15)
        return f"Claude: {prompt}"

    async def health_check(self) -> bool:
        return True

async def main():
    models = {
        "gpt4": GPT4Client(),
        "mistral": MistralClient(),
        "claude": ClaudeClient()
    }

    model_prefs = {
        "gpt4": {"cost": 0.05, "rate_limit_per_minute": 30, "specialization": ["general", "code"]},
        "mistral": {"cost": 0.01, "rate_limit_per_minute": 60, "specialization": ["general"]},
        "claude": {"cost": 0.03, "rate_limit_per_minute": 40, "specialization": ["code"]},
    }

    def observability_hook(**data):
        # Send to Prometheus, DataDog, etc.
        print("OBSERVABILITY:", data)

    switchboard = DynamicModelSwitchboard(
        models=models,
        model_preferences=model_prefs,
        health_check_interval=15,
        max_retries=2,
        observability_hook=observability_hook,
    )

    prompt = "Write a Python function to reverse a string."
    response = await switchboard.route_request(prompt, context_type="code")
    print(response)

if __name__ == "__main__":
    asyncio.run(main())