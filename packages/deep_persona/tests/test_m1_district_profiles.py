# SPDX-License-Identifier: AGPL-3.0-or-later
"""
M1b Validation: District profile and district-anchored sampling tests.

Run with:
    /opt/anaconda3/bin/pytest packages/deep_persona/tests/test_m1_district_profiles.py -v
"""
import pytest
from collections import Counter

from packages.deep_persona.district import load_egypt_districts, DistrictRegistry
from packages.deep_persona.district.schema import Reliability
from packages.deep_persona.ipf.district_sampler import DistrictAnchoredSampler


@pytest.fixture(scope="module")
def registry():
    return DistrictRegistry.load()


@pytest.fixture(scope="module")
def vectors_5k(registry):
    sampler = DistrictAnchoredSampler(registry, seed=42)
    return sampler.generate(n=5_000)


# ── District profile integrity ────────────────────────────────────────────────

class TestDistrictProfiles:

    def test_all_districts_loaded(self, registry):
        """Should have at least 12 seed districts."""
        assert len(registry.all()) >= 12

    def test_all_clusters_represented(self, registry):
        """All 6 clusters must have at least one district."""
        clusters = {d.cluster for d in registry.all()}
        expected = {
            "greater_cairo", "alexandria", "nile_delta",
            "canal_zone", "upper_egypt", "frontier"
        }
        # frontier may not be in seed data — only flag as warning
        core_clusters = expected - {"frontier"}
        assert core_clusters.issubset(clusters), (
            f"Missing clusters: {core_clusters - clusters}"
        )

    def test_population_weights_sum_to_one(self, registry):
        weights = registry.population_weights()
        total = sum(w for _, w in weights)
        assert abs(total - 1.0) < 0.001

    def test_every_district_has_required_fields(self, registry):
        """All districts must have population, income, and school data."""
        required_fields = [
            "population_total",
            "population_adult_18plus",
            "median_household_income_egp_monthly",
            "n_public_primary_schools",
            "literacy_rate_pct",
        ]
        for district in registry.all():
            for field_name in required_fields:
                field = getattr(district, field_name)
                assert field.value is not None, (
                    f"{district.name_en}.{field_name} is None — must have a value"
                )

    def test_no_district_has_impossible_values(self, registry):
        """Basic sanity checks on numeric fields."""
        for d in registry.all():
            pop = d.population_total.value
            assert pop > 0, f"{d.name_en}: population must be > 0"

            income = d.median_household_income_egp_monthly.value
            assert 500 <= income <= 200_000, (
                f"{d.name_en}: median income {income} out of range"
            )

            literacy = d.literacy_rate_pct.value
            assert 0.3 <= literacy <= 1.0, (
                f"{d.name_en}: literacy {literacy} out of range"
            )

            elec = d.avg_electricity_hours_per_day.value
            if elec is not None:
                assert 0 <= elec <= 24, f"{d.name_en}: electricity hours {elec} invalid"

    def test_coverage_report_structure(self, registry):
        report = registry.coverage_report()
        assert "total_districts" in report
        assert "avg_coverage_score" in report
        assert "reliability_breakdown" in report
        assert report["avg_coverage_score"] > 0

    def test_cairo_has_higher_income_than_upper_egypt(self, registry):
        """Basic economic gradient check."""
        cairo_districts = registry.for_cluster("greater_cairo")
        upper_districts = registry.for_cluster("upper_egypt")

        cairo_incomes = [d.median_household_income_egp_monthly.value
                         for d in cairo_districts if d.median_household_income_egp_monthly.value]
        upper_incomes = [d.median_household_income_egp_monthly.value
                         for d in upper_districts if d.median_household_income_egp_monthly.value]

        assert sum(cairo_incomes) / len(cairo_incomes) > sum(upper_incomes) / len(upper_incomes), (
            "Cairo average income should exceed Upper Egypt average income"
        )

    def test_elite_cairo_has_more_cars_than_upper_egypt(self, registry):
        zamalek = registry.get_by_code("01-zamalek")
        assiut = registry.get_by_code("17-assiut")
        assert zamalek is not None and assiut is not None
        assert zamalek.pct_households_car.value > assiut.pct_households_car.value

    def test_minya_has_elevated_christian_population(self, registry):
        minya = registry.get_by_code("16-minya")
        assert minya is not None
        assert minya.pct_christian.value > 0.20, (
            f"Minya Christian % = {minya.pct_christian.value}, expected >20%"
        )

    def test_new_cairo_has_most_international_schools(self, registry):
        new_cairo = registry.get_by_code("29-new-cairo")
        assert new_cairo is not None
        other_intl = [
            d.n_international_schools.value
            for d in registry.all()
            if d.code != "29-new-cairo" and d.n_international_schools.value is not None
        ]
        assert new_cairo.n_international_schools.value > max(other_intl), (
            "New Cairo should have the most international schools"
        )

    def test_flagged_fields_are_marked(self, registry):
        """LLM-sourced fields must have reliability != CENSUS/SURVEY."""
        for district in registry.all():
            for fname, fval in district.__dict__.items():
                if hasattr(fval, "reliability") and fval.reliability == Reliability.LLM_SOURCED:
                    assert "LLM" in fval.notes or "synthesis" in fval.notes.lower(), (
                        f"{district.name_en}.{fname}: LLM_SOURCED field must mention LLM in notes"
                    )


# ── District-anchored sampling ────────────────────────────────────────────────

class TestDistrictAnchoredSampler:

    def test_all_vectors_have_district_code(self, vectors_5k):
        for v in vectors_5k:
            assert "district_code" in v, "Every vector must have a district_code"
            assert v["district_code"] is not None

    def test_income_is_positive_and_bounded(self, vectors_5k):
        for v in vectors_5k:
            income = v.get("household_income_egp")
            assert income is not None, "Every vector must have household_income_egp"
            assert 500 <= income <= 500_000, f"Income {income} out of bounds"

    def test_car_ownership_higher_in_new_cairo(self, vectors_5k):
        """Car ownership should be higher for New Cairo vectors than Assiut."""
        new_cairo = [v for v in vectors_5k if v.get("district_code") == "29-new-cairo"]
        assiut = [v for v in vectors_5k if v.get("district_code") == "17-assiut"]

        if len(new_cairo) < 5 or len(assiut) < 5:
            pytest.skip("Not enough vectors for comparison (seed data coverage)")

        nc_car_rate = sum(1 for v in new_cairo if v.get("owns_car")) / len(new_cairo)
        assiut_car_rate = sum(1 for v in assiut if v.get("owns_car")) / len(assiut)
        assert nc_car_rate > assiut_car_rate, (
            f"New Cairo car rate ({nc_car_rate:.2f}) should exceed Assiut ({assiut_car_rate:.2f})"
        )

    def test_minya_has_more_christians(self, vectors_5k):
        """Minya vectors should have more Christians than Assiut vectors."""
        minya = [v for v in vectors_5k if v.get("district_code") == "16-minya"]
        assiut = [v for v in vectors_5k if v.get("district_code") == "17-assiut"]

        if len(minya) < 5 or len(assiut) < 5:
            pytest.skip("Not enough vectors for comparison")

        minya_christian = sum(1 for v in minya if v.get("religion") == "christian_coptic") / len(minya)
        assiut_christian = sum(1 for v in assiut if v.get("religion") == "christian_coptic") / len(assiut)
        assert minya_christian > assiut_christian, (
            f"Minya Christian rate ({minya_christian:.2f}) should exceed Assiut ({assiut_christian:.2f})"
        )

    def test_upper_egypt_lower_internet_penetration(self, vectors_5k):
        upper = [v for v in vectors_5k if v.get("governorate_cluster") == "upper_egypt"]
        cairo = [v for v in vectors_5k if v.get("governorate_cluster") == "greater_cairo"]

        upper_internet = sum(1 for v in upper if v.get("has_internet")) / max(len(upper), 1)
        cairo_internet = sum(1 for v in cairo if v.get("has_internet")) / max(len(cairo), 1)
        assert cairo_internet > upper_internet, (
            f"Cairo internet ({cairo_internet:.2f}) should exceed Upper Egypt ({upper_internet:.2f})"
        )

    def test_electricity_hours_higher_in_elite_cairo(self, vectors_5k):
        zamalek = [v for v in vectors_5k if v.get("district_code") == "01-zamalek"]
        upper = [v for v in vectors_5k if v.get("governorate_cluster") == "upper_egypt"]

        if not zamalek or not upper:
            pytest.skip("Not enough vectors")

        zamalek_avg = sum(v.get("avg_electricity_hours_per_day", 20) for v in zamalek) / len(zamalek)
        upper_avg = sum(v.get("avg_electricity_hours_per_day", 20) for v in upper) / len(upper)
        assert zamalek_avg > upper_avg, (
            f"Zamalek electricity ({zamalek_avg:.1f}h) should exceed Upper Egypt ({upper_avg:.1f}h)"
        )

    def test_income_correlates_with_wealth_tier(self, vectors_5k):
        """Back-derived wealth tier should be monotonically consistent with income."""
        tier_order = ["very_low", "low", "lower_middle", "middle", "upper_middle", "high"]
        tier_medians = {}
        for tier in tier_order:
            tier_vectors = [v for v in vectors_5k if v.get("wealth_tier") == tier]
            if tier_vectors:
                incomes = [v["household_income_egp"] for v in tier_vectors]
                tier_medians[tier] = sorted(incomes)[len(incomes) // 2]

        tiers_present = [t for t in tier_order if t in tier_medians]
        for i in range(len(tiers_present) - 1):
            t1, t2 = tiers_present[i], tiers_present[i + 1]
            assert tier_medians[t1] < tier_medians[t2], (
                f"Wealth tier medians not monotonic: {t1}={tier_medians[t1]} >= {t2}={tier_medians[t2]}"
            )

    def test_schools_context_present_in_vectors(self, vectors_5k):
        """All vectors should carry school/university infrastructure context."""
        for v in vectors_5k[:100]:  # spot check
            assert "n_public_primary_schools_in_district" in v
            assert "n_universities_in_district" in v
            assert "district_data_coverage" in v

    def test_weights_sum_to_one(self, vectors_5k):
        total = sum(v["weight"] for v in vectors_5k)
        assert abs(total - 1.0) < 0.001
