"""
Quick end-to-end test:
1. Routes your prompt with XGBoost
2. Calls GitHub Models API to get real AI response
3. Prints everything clearly

Usage: py test_prompt.py "Your question here"
"""
import sys
import asyncio
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

PROMPT = sys.argv[1] if len(sys.argv) > 1 else "What is the capital of France?"

async def main():
    # Step 1: Route with XGBoost
    print("=" * 60)
    print(f"  PROMPT: {PROMPT}")
    print("=" * 60)

    from router.infer import RouterInference
    router = RouterInference()
    result = router.route(PROMPT)

    tier = result["selected_model"]
    confidence = result["confidence"] * 100
    print(f"\n  [ROUTER]  → {tier}  ({confidence:.1f}% confidence)")

    # Pick model based on tier
    model_map = {
        "small_model":  "gpt-4o-mini",
        "medium_model": "gpt-4o-mini",
        "large_model":  "gpt-4o",
    }
    model = model_map.get(tier, "gpt-4o-mini")
    print(f"  [MODEL]   → {model}")

    # Step 2: Call GitHub Models API
    try:
        from openai import AsyncOpenAI
        from dotenv import load_dotenv
        import os
        load_dotenv(Path(__file__).parent / ".env")

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL", "https://models.inference.ai.azure.com")

        if not api_key or api_key.startswith("ghp_your"):
            print("\n  [ERROR] No API key in .env — add your GitHub token to OPENAI_API_KEY")
            return

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        print(f"\n  [CALLING] {model} via GitHub Models...")

        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=500,
        )

        answer = response.choices[0].message.content
        tokens = response.usage.total_tokens

        print(f"\n  [RESPONSE]\n")
        print(f"  {answer}\n")
        print(f"  [TOKENS USED] {tokens}")
        print(f"  [COST SAVED]  Routed to {tier} instead of always using gpt-4o ✓")

    except Exception as e:
        print(f"\n  [API ERROR] {e}")

asyncio.run(main())
