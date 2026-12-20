# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Personae Contributors
"""Personae CLI entrypoint."""
import asyncio
import sys
from pathlib import Path

import click
import httpx
import yaml

# Ensure packages/ is importable when running CLI directly
sys.path.insert(0, str(Path(__file__).parents[4]))


@click.group()
def cli():
    """Personae — synthetic survey simulation CLI."""


@cli.command()
@click.option(
    "--config", "-c", required=True, type=click.Path(exists=True), help="YAML run config file"
)
@click.option("--api-url", default="http://localhost:8000", help="Personae API base URL")
def run(config, api_url):
    """Trigger a simulation run from a YAML config file."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    click.echo("Creating survey…")
    resp = httpx.post(f"{api_url}/surveys", json=cfg["survey"], timeout=30)
    resp.raise_for_status()
    survey_id = resp.json()["id"]
    click.echo(f"  Survey created: {survey_id}")

    click.echo("Creating cohort…")
    resp = httpx.post(f"{api_url}/cohorts", json=cfg["cohort"], timeout=30)
    resp.raise_for_status()
    cohort_id = resp.json()["id"]
    click.echo(f"  Cohort created: {cohort_id}")

    click.echo("Triggering simulation run…")
    run_payload = {
        "survey_id": survey_id,
        "cohort_id": cohort_id,
        "llm_config": cfg.get("llm_config", {"model": "gpt-4o-mini", "temperature": 0.7, "max_tokens": 256}),
        "input_mode": cfg.get("input_mode", "guided"),
    }
    resp = httpx.post(f"{api_url}/runs", json=run_payload, timeout=30)
    resp.raise_for_status()
    run_id = resp.json()["id"]
    click.echo(f"  Run started: {run_id}")
    click.echo(f"\nPoll status:  GET {api_url}/runs/{run_id}")
    click.echo(f"Get results:  GET {api_url}/runs/{run_id}/results")


@cli.command("generate-profiles")
@click.option(
    "--country", "-c",
    multiple=True,
    required=True,
    help="Country ISO code(s) to generate profiles for, e.g. --country NG --country KE",
)
@click.option(
    "--model", "-m",
    default="gpt-4o",
    show_default=True,
    help="LLM model to use for generation (any litellm-supported model ID)",
)
@click.option(
    "--temperature", "-t",
    default=0.2,
    show_default=True,
    type=float,
    help="LLM temperature",
)
@click.option(
    "--force", is_flag=True, default=False,
    help="Regenerate even if a cached profile already exists",
)
@click.option(
    "--concurrency", default=3, show_default=True, type=int,
    help="Max concurrent segment generations",
)
@click.option(
    "--segment",
    multiple=True,
    help=(
        "Optional: generate only specific segment key(s), e.g. --segment urban_18_34. "
        "If omitted, all 6 standard segments are generated."
    ),
)
def generate_profiles(country, model, temperature, force, concurrency, segment):
    """
    Pre-generate SegmentLifeProfiles for one or more countries.

    Profiles are cached to packages/life_sim/profiles/{ISO}_{segment}.json
    and reused by the simulation engine automatically.

    Example:
        personae generate-profiles --country NG --country KE --model gpt-4o
    """
    from packages.life_sim.generator import generate_and_cache_profile, PROFILES_DIR
    from packages.wss.fetchers.llm_synthesis import STANDARD_SEGMENTS, build_segment_key

    # Country name lookup (best-effort; falls back to ISO code)
    _COUNTRY_NAMES = {
        "NG": "Nigeria", "KE": "Kenya", "ZA": "South Africa",
        "GH": "Ghana", "ET": "Ethiopia", "EG": "Egypt",
        "US": "United States", "GB": "United Kingdom",
        "DE": "Germany", "FR": "France", "IN": "India",
        "BR": "Brazil", "MX": "Mexico", "ID": "Indonesia",
    }

    llm_config = {"model": model, "temperature": temperature}

    # Build list of (iso, name, segment_key, segment_desc) tuples to generate
    targets = []
    for iso in country:
        iso = iso.upper()
        name = _COUNTRY_NAMES.get(iso, iso)
        for residence, age_band, description in STANDARD_SEGMENTS:
            key = build_segment_key(residence, age_band)
            if segment and key not in segment:
                continue
            targets.append((iso, name, key, description))

    if not targets:
        click.echo("No matching segments found. Check --segment values.", err=True)
        raise SystemExit(1)

    click.echo(
        f"Generating {len(targets)} life profile(s) "
        f"using {model} (concurrency={concurrency})"
    )
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)

    async def _run():
        sem = asyncio.Semaphore(concurrency)

        async def _one(iso, name, key, desc):
            async with sem:
                cache_path = PROFILES_DIR / f"{iso.lower()}_{key}.json"
                if cache_path.exists() and not force:
                    click.echo(f"  ↩  {iso}/{key}: cached (use --force to regenerate)")
                    return
                click.echo(f"  ⚙  {iso}/{key}: generating…")
                try:
                    await generate_and_cache_profile(
                        country_iso=iso,
                        country_name=name,
                        segment_key=key,
                        segment_description=desc,
                        llm_config=llm_config,
                        force_regenerate=force,
                    )
                    click.echo(f"  ✓  {iso}/{key}: saved to {cache_path.name}")
                except Exception as exc:
                    click.echo(f"  ✗  {iso}/{key}: failed — {exc}", err=True)

        await asyncio.gather(*[_one(*t) for t in targets])

    asyncio.run(_run())
    click.echo("Done.")


@cli.command("list-profiles")
def list_profiles():
    """List all cached SegmentLifeProfiles."""
    from packages.life_sim.generator import PROFILES_DIR
    import json

    profiles = sorted(PROFILES_DIR.glob("*.json"))
    if not profiles:
        click.echo("No cached profiles found.")
        return

    click.echo(f"{'File':<35} {'Archetype':<40} {'Generated'}")
    click.echo("-" * 95)
    for p in profiles:
        try:
            data = json.loads(p.read_text())
            archetype = data.get("persona_archetype", "—")[:38]
            generated = data.get("generated_at", "—")[:19]
        except Exception:
            archetype = "parse error"
            generated = "—"
        click.echo(f"{p.name:<35} {archetype:<40} {generated}")


if __name__ == "__main__":
    cli()
