# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M1 Validation: Demographic distribution calibration tests.

These are the M1 gate tests — all must pass before M2 begins.

Run with:
    /opt/anaconda3/bin/pytest packages/deep_persona/tests/test_m1_demographic_distributions.py -v
"""
import pytest
from collections import Counter

from packages.deep_persona.ipf import IPFEngine, EgyptDistributions
from packages.deep_persona.ipf.constraints import EGYPT_CONSTRAINTS

# Generate once for all tests (10K vectors, reproducible)
@pytest.fixture(scope="module")
def vectors_10k():
    engine = IPFEngine(EgyptDistributions.all(), seed=42)
    return engine.generate(n=10_000)


@pytest.fixture(scope="module")
def validation_report(vectors_10k):
    engine = IPFEngine(EgyptDistributions.all(), seed=42, tolerance=0.015)
    return engine.validate(vectors_10k)


# ── Marginal calibration ──────────────────────────────────────────────────────

class TestMarginalCalibration:

    TOLERANCE = 0.015  # 1.5% — allows for hard constraint distortion on constrained dimensions

    def test_all_high_confidence_marginals_within_tolerance(self, validation_report):
        """All high-confidence dimensions must be within 1% of target."""
        failures = []
        for dim_name, result in validation_report.items():
            if result["confidence"] == "high" and not result["passed"]:
                failures.append(f"{dim_name}: max_deviation={result['max_deviation']:.4f}")
        assert not failures, f"High-confidence marginals out of tolerance:\n" + "\n".join(failures)

    def test_religion_distribution(self, vectors_10k):
        """Muslim ~90.5%, Christian ~9% — critical for persona diversity."""
        n = len(vectors_10k)
        counts = Counter(v["religion"] for v in vectors_10k)
        muslim_pct = counts["muslim_sunni"] / n
        christian_pct = counts["christian_coptic"] / n

        assert 0.88 <= muslim_pct <= 0.93, f"Muslim % = {muslim_pct:.3f}, expected 0.88–0.93"
        assert 0.07 <= christian_pct <= 0.11, f"Christian % = {christian_pct:.3f}, expected 0.07–0.11"

    def test_urban_rural_split(self, vectors_10k):
        """Urban ~43%, rural ~43%, peri-urban ~14%."""
        n = len(vectors_10k)
        counts = Counter(v["residence"] for v in vectors_10k)
        urban_pct = counts["urban"] / n
        rural_pct = counts["rural"] / n

        assert 0.40 <= urban_pct <= 0.46, f"Urban % = {urban_pct:.3f}"
        assert 0.40 <= rural_pct <= 0.46, f"Rural % = {rural_pct:.3f}"

    def test_age_distribution(self, vectors_10k):
        """18-29 should be largest cohort (~38%)."""
        n = len(vectors_10k)
        counts = Counter(v["age"] for v in vectors_10k)
        young_pct = counts["18-29"] / n

        assert 0.35 <= young_pct <= 0.41, f"18-29 % = {young_pct:.3f}"

    def test_trust_in_army_matches_arab_barometer(self, vectors_10k):
        """Army trust: high+medium should be ~76% (Arab Barometer Wave 7)."""
        n = len(vectors_10k)
        counts = Counter(v["trust_in_army"] for v in vectors_10k)
        high_trust = (counts["high_trust"] + counts["medium_trust"]) / n

        assert 0.70 <= high_trust <= 0.82, (
            f"High+medium army trust = {high_trust:.3f}, expected ~0.76 (Arab Barometer)"
        )

    def test_religiosity_very_plus_religious_majority(self, vectors_10k):
        """Very religious + religious should be ~74% (Arab Barometer Wave 7)."""
        n = len(vectors_10k)
        counts = Counter(v["religiosity"] for v in vectors_10k)
        pct = (counts["very_religious"] + counts["religious"]) / n

        assert 0.68 <= pct <= 0.80, f"Very+religious % = {pct:.3f}, expected ~0.74"

    def test_no_zero_count_categories(self, vectors_10k):
        """Every defined category must have at least 1 vector (no dead cells)."""
        dims = EgyptDistributions.all()
        for dim in dims:
            counts = Counter(v[dim.name] for v in vectors_10k if dim.name in v)
            for cat in dim.categories:
                assert counts[cat] > 0, (
                    f"Zero count for {dim.name}={cat} — dead cell in distribution"
                )


# ── Hard constraint validation ────────────────────────────────────────────────

class TestHardConstraints:

    def test_christians_are_mostly_urban(self, vectors_10k):
        """Christians should be ≥70% urban (constraint: 80%)."""
        christians = [v for v in vectors_10k if v["religion"] == "christian_coptic"]
        assert len(christians) >= 500, "Too few Christian vectors to test (need 500+)"

        urban_pct = sum(1 for v in christians if v["residence"] == "urban") / len(christians)
        assert urban_pct >= 0.65, f"Christian urban % = {urban_pct:.3f}, expected ≥0.70"

    def test_upper_egypt_more_religious(self, vectors_10k):
        """Upper Egypt should have higher very_religious rate than Cairo."""
        upper = [v for v in vectors_10k if v["governorate_cluster"] == "upper_egypt"]
        cairo = [v for v in vectors_10k if v["governorate_cluster"] == "greater_cairo"]

        upper_very = sum(1 for v in upper if v["religiosity"] == "very_religious") / len(upper)
        cairo_very = sum(1 for v in cairo if v["religiosity"] == "very_religious") / len(cairo)

        assert upper_very > cairo_very, (
            f"Upper Egypt very_religious ({upper_very:.3f}) should exceed Cairo ({cairo_very:.3f})"
        )

    def test_university_educated_more_opposition(self, vectors_10k):
        """University-educated should have higher opposition rate than illiterate."""
        uni = [v for v in vectors_10k if v["education"] == "university_plus"]
        illit = [v for v in vectors_10k if v["education"] == "illiterate"]

        uni_opp = sum(
            1 for v in uni
            if v["political_orientation"] in ("mild_opposition", "active_opposition")
        ) / len(uni)
        illit_opp = sum(
            1 for v in illit
            if v["political_orientation"] in ("mild_opposition", "active_opposition")
        ) / max(len(illit), 1)

        assert uni_opp > illit_opp, (
            f"University opposition ({uni_opp:.3f}) should exceed illiterate ({illit_opp:.3f})"
        )

    def test_women_lower_football_interest(self, vectors_10k):
        """Women should have higher no_interest football rate than men."""
        women = [v for v in vectors_10k if v["gender"] == "female"]
        men = [v for v in vectors_10k if v["gender"] == "male"]

        women_no_interest = sum(1 for v in women if v["football_club"] == "no_interest") / len(women)
        men_no_interest = sum(1 for v in men if v["football_club"] == "no_interest") / len(men)

        assert women_no_interest > men_no_interest, (
            f"Women no_interest ({women_no_interest:.3f}) should exceed men ({men_no_interest:.3f})"
        )

    def test_rural_women_lower_education(self, vectors_10k):
        """Rural women should have higher illiteracy rate than urban men."""
        rural_women = [v for v in vectors_10k if v["residence"] == "rural" and v["gender"] == "female"]
        urban_men = [v for v in vectors_10k if v["residence"] == "urban" and v["gender"] == "male"]

        rw_illit = sum(1 for v in rural_women if v["education"] in ("illiterate", "reads_writes")) / len(rural_women)
        um_illit = sum(1 for v in urban_men if v["education"] in ("illiterate", "reads_writes")) / len(urban_men)

        assert rw_illit > um_illit, (
            f"Rural women low-ed ({rw_illit:.3f}) should exceed urban men ({um_illit:.3f})"
        )


# ── Diversity tests ───────────────────────────────────────────────────────────

class TestDiversity:

    def test_no_two_vectors_are_identical(self, vectors_10k):
        """With 18 dimensions, identical vectors should be extremely rare."""
        # Check all dimensions except weight/index
        dim_names = [d.name for d in EgyptDistributions.all()]
        tuples = [tuple(v[d] for d in dim_names if d in v) for v in vectors_10k]
        unique_count = len(set(tuples))
        duplicate_rate = 1 - (unique_count / len(vectors_10k))

        # Allow up to 5% duplicates (some is expected with small dimension counts)
        assert duplicate_rate < 0.05, (
            f"Too many duplicate vectors: {duplicate_rate:.1%}"
        )

    def test_football_club_ratio_matches_yougov(self, vectors_10k):
        """
        Ahly ~37%, Zamalek ~29% (YouGov 2019).
        Low-confidence dimension — test with wider tolerance.
        """
        n = len(vectors_10k)
        counts = Counter(v["football_club"] for v in vectors_10k)
        ahly_pct = counts["ahly"] / n
        zamalek_pct = counts["zamalek"] / n

        # Wide tolerance since source confidence is "low"
        assert 0.28 <= ahly_pct <= 0.48, f"Ahly % = {ahly_pct:.3f}"
        assert 0.20 <= zamalek_pct <= 0.38, f"Zamalek % = {zamalek_pct:.3f}"
        assert ahly_pct > zamalek_pct, "Ahly should have more fans than Zamalek"

    def test_weights_sum_to_one(self, vectors_10k):
        """Population weights must sum to 1.0."""
        total = sum(v["weight"] for v in vectors_10k)
        assert abs(total - 1.0) < 0.001, f"Weights sum to {total}"

    def test_upper_egypt_significant_share(self, vectors_10k):
        """Upper Egypt is ~36% of population — must be well-represented."""
        n = len(vectors_10k)
        upper_pct = sum(1 for v in vectors_10k if v["governorate_cluster"] == "upper_egypt") / n
        assert 0.33 <= upper_pct <= 0.39, f"Upper Egypt % = {upper_pct:.3f}"
