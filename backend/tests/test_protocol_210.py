"""Selection protocol 2.10 (post-freeze): typed concepts (GLiNER-BioMed + MeSH) for searches planned without a model.
These tests use hand-made spans and a small MeSH table, so they run without the model installed."""
import sys
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services import concept_ner as cn
from services.concept_ner import Span
from services.query_planning import build_search_plan
from services.query_utils import understand_research_question

Q = "How much time does wild type (cantons strain) drosophila take to absorb high sucrose (sugar) diet"


def spans_for(question, items):
    """Spans at the first occurrence of each text."""
    out = []
    for text, kind, *src in items:
        i = question.index(text)
        out.append(Span(text, i, i + len(text), kind, 0.9, src[0] if src else "gliner"))
    return out


class TestChoosingConcepts(unittest.TestCase):
    def test_general_words_and_genotype_labels_are_never_required(self):
        spans = spans_for(Q, [("time", "general"), ("wild type", "organism"), ("cantons", "place"),
                              ("drosophila", "organism"), ("sucrose", "chemical"), ("diet", "exposure")])
        got = cn.required_concepts(spans, common=None)
        self.assertEqual([c[0] for c in got], ["drosophila", "sucrose", "diet"])

    def test_people_and_lab_animals_are_left_to_the_rule_constraints(self):
        q = "Effect of melatonin on sleep in mice and in patients"
        spans = spans_for(q, [("melatonin", "chemical"), ("sleep", "process"), ("mice", "organism"),
                              ("patients", "population")])
        self.assertEqual([c[0] for c in cn.required_concepts(spans, common=None)], ["melatonin", "sleep"])

    def test_topic_types_go_before_outcomes(self):
        q = "Does exercise improve fatigue in multiple sclerosis"
        spans = spans_for(q, [("exercise", "intervention"), ("fatigue", "outcome"),
                              ("multiple sclerosis", "disease")])
        self.assertEqual([c[0] for c in cn.required_concepts(spans, common=None)],
                         ["exercise", "multiple sclerosis", ])

    def test_common_single_words_go_after_specific_terms(self):
        q = "What temperature is needed to kill Salmonella in chicken meat"
        spans = spans_for(q, [("temperature", "process"), ("Salmonella", "organism"), ("chicken meat", "material")])
        got = cn.required_concepts(spans, common=lambda low: low == "temperature")
        self.assertEqual([c[0] for c in got][:2], ["salmonella", "chicken meat"])

    def test_a_third_concept_only_when_it_names_a_specific_topic(self):
        q = "Exosomes as biomarkers for early detection of pancreatic cancer"
        spans = spans_for(q, [("Exosomes", "anatomy"), ("biomarkers", "chemical"), ("pancreatic cancer", "disease")])
        got = cn.required_concepts(spans, common=lambda low: low == "biomarkers")
        self.assertEqual([c[0] for c in got], ["exosomes", "pancreatic cancer"])

    def test_edges_are_trimmed_and_duplicates_dropped(self):
        q = "time taken for wound healing and wound healing in rats"
        spans = spans_for(q, [("time taken", "general"), ("wound healing", "process")])
        spans.append(Span("wound healing", q.rindex("wound healing"), q.rindex("wound healing") + 13, "process", 0.9,
                          "gliner"))
        self.assertEqual(cn.required_concepts(spans, common=None), [["wound healing"]])


class TestMerging(unittest.TestCase):
    TERMS = {"sleep quality": ["D000089943", "Sleep Quality", "F"],
             "statins": ["D019161", "Hydroxymethylglutaryl-CoA Reductase Inhibitors", "D"],
             "ions": ["D007477", "Ions", "D"],
             "temperature": ["D013696", "Temperature", "G"]}

    def setUp(self):
        p = mock.patch.object(cn, "_mesh_terms", return_value=self.TERMS)
        p.start()
        self.addCleanup(p.stop)

    def test_mesh_finds_phrases_and_types(self):
        got = [(s.text, s.type) for s in cn.mesh_spans("Is poor sleep quality linked to statins?")]
        self.assertEqual(got, [("sleep quality", "process"), ("statins", "chemical")])

    def test_mesh_type_replaces_a_lower_ranked_model_type(self):
        q = "Does sleep quality predict myocardial infarction"
        base = spans_for(q, [("sleep quality", "outcome"), ("myocardial infarction", "disease")])
        merged = cn.merge_second(base, cn.mesh_spans(q))
        self.assertEqual(merged[0].type, "process")

    def test_mesh_heading_is_a_synonym_only_for_the_whole_phrase(self):
        q = "Statins and lithium-ion battery degradation"
        base = spans_for(q, [("Statins", "chemical"), ("lithium-ion battery degradation", "material")])
        merged = cn.merge_second(base, cn.mesh_spans(q))
        self.assertIn("Hydroxymethylglutaryl-CoA Reductase Inhibitors", merged[0].synonyms)
        self.assertNotIn("Ions", merged[1].synonyms)

    def test_adjacent_spans_join_and_brackets_become_synonyms(self):
        q = "DNA methylation in intraocular lenses (IOLs)"
        spans = spans_for(q, [("DNA", "gene"), ("methylation", "process"), ("intraocular lenses", "material"),
                              ("IOLs", "material")])
        out = cn._bracket_synonyms(q, cn._join_adjacent(q, spans))
        self.assertEqual([(s.text, s.synonyms) for s in out],
                         [("DNA methylation", []), ("intraocular lenses", ["IOLs"])])


class TestSearchCase(unittest.TestCase):
    def test_concepts_keep_the_question_case(self):
        self.assertEqual(cn._search_case("Climate change"), "climate change")
        self.assertEqual(cn._search_case("BRCA1 mutations"), "BRCA1 mutations")
        self.assertEqual(cn._search_case("Blue-light filtering IOLs"), "blue-light filtering IOLs")
        self.assertEqual(cn._search_case("SARS-CoV-2"), "SARS-CoV-2")


class TestDevelopmentFixes(unittest.TestCase):
    def test_slash_or_or_lists_one_concept_under_two_names(self):
        q = "Interventions for chronic prostatitis/chronic pelvic pain syndrome or CPPS"
        spans = spans_for(q, [("chronic prostatitis", "disease"), ("chronic pelvic pain syndrome", "disease"),
                              ("CPPS", "disease")])
        out = cn._listed_alternatives(q, spans)
        self.assertEqual([(s.text, s.synonyms) for s in out],
                         [("chronic prostatitis", ["chronic pelvic pain syndrome", "CPPS"])])

    def test_category_labels_are_not_required_when_another_concept_exists(self):
        from services.query_planning import typed_concepts_from_question
        u = understand_research_question("Non-pharmacological interventions for chronic prostatitis")
        with mock.patch.object(cn, "typed_concepts",
                               return_value=[["Non-pharmacological interventions"], ["chronic prostatitis"]]):
            self.assertEqual([c.name for c in typed_concepts_from_question(u)], ["chronic prostatitis"])


class TestPlan(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(cn, "enabled", return_value=True)
        p.start()
        self.addCleanup(p.stop)

    def test_typed_concepts_replace_general_rule_concepts(self):
        u = understand_research_question(Q)  # the rules would require "time" AND "wild"
        with mock.patch.object(cn, "typed_concepts", return_value=[["drosophila"], ["high sucrose", "sucrose", "sugar"]]):
            facets = build_search_plan(u, "standard", "")
        core = facets[0].queries.pubmed
        self.assertIn("drosophila", core.lower())
        self.assertIn("sucrose", core.lower())
        self.assertNotIn('"time"', core.lower())
        self.assertEqual(u.planned_by, cn.LABEL)

    def test_good_rule_concepts_are_kept(self):
        u = understand_research_question("Antidepressants for insomnia in adults")
        with mock.patch.object(cn, "typed_concepts", return_value=[["Antidepressants"], ["sleep"]]):
            build_search_plan(u, "standard", "")
        self.assertEqual(u.planned_by, "rules")
        self.assertEqual([c.name for c in u.concepts.search_concepts][:2], ["antidepressants", "insomnia"])

    def test_one_rule_block_against_two_typed_concepts(self):
        u = understand_research_question("Antistreptococcal interventions for guttate and chronic plaque psoriasis")
        with mock.patch.object(cn, "typed_concepts", return_value=[["guttate"], ["chronic plaque psoriasis"]]):
            build_search_plan(u, "standard", "")
        self.assertEqual(u.planned_by, cn.LABEL)

    def test_rules_when_typed_concepts_are_unavailable(self):
        u = understand_research_question(Q)
        with mock.patch.object(cn, "typed_concepts", return_value=[]):
            build_search_plan(u, "standard", "")
        self.assertEqual(u.planned_by, "rules")

    def test_rule_check(self):
        self.assertTrue(cn.rules_look_wrong(["time", "wild"]))
        self.assertTrue(cn.rules_look_wrong(["fluoride toothpastes", "concentrations"]))
        self.assertTrue(cn.rules_look_wrong(["take", "embryonic stem cells"]))
        self.assertFalse(cn.rules_look_wrong(["parents", "early childhood vaccination"]))
        self.assertFalse(cn.rules_look_wrong(["melatonin", "sleep"]))

    def test_a_model_plan_is_never_replaced(self):
        from models import SearchConcept
        u = understand_research_question(Q)
        with mock.patch.object(cn, "typed_concepts", side_effect=AssertionError("not called")):
            build_search_plan(u, "standard", "", concepts=[SearchConcept(name="drosophila")], planned_by="model")
        self.assertEqual(u.planned_by.split(";")[0], "model (concepts) and rules (aspects)")

    def test_disabled_or_failing_models_give_no_concepts(self):
        mock.patch.stopall()  # this test checks enabled() itself
        for value in ("0", ""):
            with mock.patch.dict("os.environ", {"CITELUME_TYPED_CONCEPTS": value}):
                self.assertEqual(cn.typed_concepts(Q), [])
        with mock.patch.object(cn, "enabled", return_value=True), \
                mock.patch.object(cn, "concepts_for", side_effect=RuntimeError("model missing")):
            self.assertEqual(cn.typed_concepts(Q), [])


if __name__ == "__main__":
    unittest.main()
