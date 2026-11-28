"""CLI script to seed the Highlands Coffee Knowledge Graph from raw CSV data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to sys.path so mas_fnb can be imported without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mas_fnb.config import FAQ_CSV, MENU_CSV
from mas_fnb.graph import (
    GraphSeeder,
    InMemoryGraphRepository,
    Neo4jGraphRepository,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Highlands Coffee Knowledge Graph")
    parser.add_argument(
        "--backend",
        choices=["neo4j", "memory"],
        default="neo4j",
        help="Graph backend to target (default: neo4j)",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing graph data before seeding",
    )
    args = parser.parse_args()

    print(f"==> Initializing Knowledge Graph using backend: [{args.backend.upper()}]...")

    if args.backend == "memory":
        repo = InMemoryGraphRepository()
    else:
        try:
            repo = Neo4jGraphRepository()
            print("Connected to Neo4j successfully.")
        except Exception as err:
            print(f"Error connecting to Neo4j: {err}")
            print("Tip: Make sure Neo4j is running (docker compose up -d neo4j), or use --backend memory")
            sys.exit(1)

    if args.clear:
        print("Clearing existing graph data...")
        repo.clear()

    seeder = GraphSeeder(repo)
    print(f"Seeding Menu from: {MENU_CSV}")
    print(f"Seeding FAQ from: {FAQ_CSV}")

    stats = seeder.seed_all(MENU_CSV, FAQ_CSV)

    print("\n" + "=" * 45)
    print(" Knowledge Graph Seeding Summary ")
    print("=" * 45)
    print(f" - Categories Created  : {stats['categories']}")
    print(f" - MenuItems Created   : {stats['menu_items']}")
    print(f" - Chunks Created      : {stats['chunks']}")
    print(f" - NEXT Links (Chains) : {stats['next_links']}")
    print(f" - MENTIONS Links      : {stats['mentions_links']}")
    print("=" * 45)
    print("Seeding completed successfully!")


if __name__ == "__main__":
    main()
