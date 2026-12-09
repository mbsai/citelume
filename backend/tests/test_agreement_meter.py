"""The agreement meter's heading comes from the study counts, so it cannot contradict its own bar, and its
percentages always sum to 100 with 0% for a direction no study took."""
import unittest

from models import ConsensusBreakdown, ExportRequest
from services.export_service import agreement_lines
from services.synthesis_engine import _percentages, agreement_direction, agreement_meter


class TestPercentages(unittest.TestCase):
    def test_sum_to_100(self):
        for counts in ([1, 5, 2], [1, 1, 1], [2, 5, 0], [7, 0, 0], [1, 2, 4], [3, 3, 1]):
            self.assertEqual(sum(_percentages(counts)), 100, counts)

    def test_zero_count_is_zero_percent(self):
        # The old remainder rule (contradicting = 100 - supporting - mixed) could show 1% for no study
        for counts in ([2, 1, 0], [1, 2, 0], [5, 2, 0], [1, 6, 0]):
            self.assertEqual(_percentages(counts)[2], 0, counts)

    def test_no_studies(self):
        self.assertEqual(_percentages([0, 0, 0]), [0, 0, 0])


class TestDirection(unittest.TestCase):
    def test_all_supporting_is_not_mixed(self):
        # The case seen on 9 Dec 2026: 20 of 20 studies supporting, while the model's verdict said "Mixed"
        self.assertEqual(agreement_direction(20, 0, 0), "Mostly supporting")

    def test_thresholds(self):
        self.assertEqual(agreement_direction(15, 4, 1), "Mostly supporting")  # 75% supporting, 5% contradicting
        self.assertEqual(agreement_direction(14, 5, 1), "Mixed")  # under three quarters
        self.assertEqual(agreement_direction(15, 2, 3), "Mixed")  # too many contradicting
        self.assertEqual(agreement_direction(1, 2, 17), "Mostly contradicting")
        self.assertEqual(agreement_direction(5, 5, 5), "Mixed")
        self.assertEqual(agreement_direction(0, 0, 0), "No study rated for direction")


class TestMeter(unittest.TestCase):
    def test_counts_and_unrated_studies(self):
        m = agreement_meter(["supporting"] * 18 + ["contradicting"] + [None, "unrelated"])
        self.assertEqual((m["supporting_n"], m["mixed_n"], m["contradicting_n"]), (18, 0, 1))
        self.assertEqual(m["total_evaluated"], 19)
        self.assertEqual(m["supporting_pct"] + m["mixed_pct"] + m["contradicting_pct"], 100)
        self.assertEqual(m["direction"], "Mostly supporting")
        ConsensusBreakdown(**m, consensus_verdict="Mixed")  # the fields match the model


class TestExportLines(unittest.TestCase):
    def test_direction_then_reading(self):
        c = ConsensusBreakdown(**agreement_meter(["supporting"] * 20), consensus_verdict="Mixed")
        lines = agreement_lines(c, markdown=True)
        self.assertIn("Mostly supporting", lines[0])
        self.assertIn("supporting 20 (100%)", lines[0])
        self.assertEqual(lines[1], "- **Overall reading:** Mixed")

    def test_reading_left_out_when_it_repeats_the_direction(self):
        c = ConsensusBreakdown(**agreement_meter(["supporting", "mixed", "contradicting"]), consensus_verdict="mixed")
        self.assertEqual(len(agreement_lines(c, markdown=False)), 1)

    def test_results_saved_before_the_direction_existed(self):
        c = ConsensusBreakdown(supporting_pct=60, mixed_pct=25, contradicting_pct=15, consensus_verdict="Moderate")
        self.assertIn("Agreement Verdict:** Moderate", agreement_lines(c, markdown=True)[0])
        ExportRequest(query="q", executive_answer="a", consensus=c)  # an export request still accepts it


if __name__ == "__main__":
    unittest.main()
