import logging
import asyncio
from switchboard import BaseLLM, DynamicModelSwitchboard, GPT4Client, ClaudeClient

# Example GeminiClient definition
class GeminiClient(BaseLLM):
    async def generate(self, prompt: str, **kwargs) -> str:
        await asyncio.sleep(0.12)
        return f"Gemini: {prompt}"

    async def health_check(self) -> bool:
        return True

async def main():
    # Setup logging for the main function
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s %(message)s',
        handlers=[logging.StreamHandler()]
    )

    # Define model clients
    models = {
        "gpt4": GPT4Client(),
        "claude": ClaudeClient(),
        "gemini": GeminiClient(),
    }

    # Define model preferences with robust specialization
    model_prefs = {
        "gpt4": {"cost": 0.05, "rate_limit_per_minute": 30, "specialization": ["summarization", "general"]},
        "claude": {"cost": 0.03, "rate_limit_per_minute": 40, "specialization": ["code"]},
        "gemini": {"cost": 0.02, "rate_limit_per_minute": 50, "specialization": ["math", "vision"]},
    }

    # Observability hook for metrics/monitoring
    def observability_hook(**data):
        # Integrate with real monitoring here (Prometheus, DataDog, etc.)
        logging.info(f"OBSERVABILITY: {data}")

    # Initialize the switchboard
    switchboard = DynamicModelSwitchboard(
        models=models,
        model_preferences=model_prefs,
        health_check_interval=15,
        max_retries=2,
        observability_hook=observability_hook,
    )

    # Example prompts for different specializations
    prompts = [
        ("Summarize this article about climate change.", "summarization"),
        ("Write a Python function to reverse a string.", "code"),
        ("Solve this equation: x^2 + 2x + 1 = 0", "math"),
    ]

    for prompt, context_type in prompts:
        try:
            response = await switchboard.route_request(prompt, context_type=context_type)
            print(f"Response for {context_type}: {response}")
        except Exception as e:
            logging.error(f"Failed to get response for {context_type}: {e}")

if __name__ == "__main__":
    asyncio.run(main())
