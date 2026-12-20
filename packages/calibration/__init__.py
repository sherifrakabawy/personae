# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Calibration pipeline — measures real engagement patterns from public Facebook
data and writes empirically-grounded values into CulturalRegister JSON files.

Two data sources are supported:

  1. Facebook Graph API  — live collection from public pages (requires app token)
  2. Manual JSON export  — load from a file matching the PostSample schema
                           (works offline, no credentials needed)

Usage:
    from packages.calibration.pipeline import run_calibration
    run_calibration(country="eg", source="export", export_path="data/eg_posts.json")
"""
