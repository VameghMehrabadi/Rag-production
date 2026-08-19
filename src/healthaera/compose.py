"""CLI: inspect the composed prompt for a given role/intent.

    python -m healthaera.compose --role patient --intent general
"""

import argparse

from healthaera.prompt_engine import Composer, CompositionRequest, load_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose a HealthAera system prompt")
    parser.add_argument("--role", required=True, choices=["clinician", "patient"])
    parser.add_argument("--intent", default="general")
    parser.add_argument("--context", nargs="*", default=[], help="context keys present")
    args = parser.parse_args()

    registry = load_registry()
    result = Composer(registry).compose(
        CompositionRequest(
            role=args.role, intent=args.intent, context_keys=frozenset(args.context)
        )
    )

    print(result.prompt)
    print("--- composition manifest ---")
    for cid, version in result.component_versions.items():
        print(f"{cid} v{version}")
    print(f"sha256: {result.prompt_sha256}")


if __name__ == "__main__":
    main()
