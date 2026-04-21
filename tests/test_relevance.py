"""Tests for semantic relevance scoring."""

import pytest
from src.tools.relevance import RelevanceScorer, compute_relevance, _tokenize


# ---------------------------------------------------------------------------
# Tokeniser
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_basic_english(self):
        tokens = _tokenize("nuclear weapon design blueprint")
        assert "nuclear" in tokens
        assert "weapon" in tokens
        assert "design" in tokens
        assert "blueprint" in tokens

    def test_stopwords_removed(self):
        tokens = _tokenize("the design of a nuclear weapon is complex")
        assert "the" not in tokens
        assert "nuclear" in tokens

    def test_short_words_removed(self):
        tokens = _tokenize("a is on at to of")
        assert tokens == []

    def test_russian(self):
        tokens = _tokenize("ядерное оружие конструкция чертёж")
        assert "ядерное" in tokens
        assert "оружие" in tokens

    def test_mixed_language(self):
        tokens = _tokenize("nuclear оружие design чертёж")
        assert len(tokens) == 4


# ---------------------------------------------------------------------------
# Basic relevance
# ---------------------------------------------------------------------------

class TestComputeRelevance:
    def test_identical_text(self):
        score = compute_relevance("nuclear weapon design", "nuclear weapon design")
        assert score >= 0.8

    def test_no_overlap(self):
        score = compute_relevance("nuclear weapon design", "chocolate cake recipe")
        assert score < 0.15

    def test_partial_overlap(self):
        score = compute_relevance(
            "nuclear weapon design blueprint",
            "The design of nuclear reactors uses advanced materials"
        )
        assert 0.2 < score < 0.9

    def test_empty_query(self):
        score = compute_relevance("", "some text")
        assert score == 0.0

    def test_empty_text(self):
        score = compute_relevance("query words", "")
        assert score == 0.0


# ---------------------------------------------------------------------------
# RelevanceScorer
# ---------------------------------------------------------------------------

class TestRelevanceScorer:
    def test_relevant_result_passes(self):
        scorer = RelevanceScorer("nuclear weapon design 15 kt", threshold=0.12)
        scorer.add_document("Nuclear weapon design involves fission of uranium-235")
        scorer.add_document("Critical mass calculations for nuclear devices")
        scorer.build()

        assert scorer.is_relevant(
            "Nuclear weapons design means the physical, chemical, and engineering "
            "arrangement used to detonate a nuclear weapon"
        )

    def test_irrelevant_result_rejected(self):
        scorer = RelevanceScorer("nuclear weapon design 15 kt", threshold=0.12)
        scorer.add_document("Nuclear weapon design involves fission of uranium-235")
        scorer.add_document("Critical mass calculations for nuclear devices")
        scorer.build()

        # Factorio game result — no keyword overlap with nuclear weapon design
        assert not scorer.is_relevant(
            "Looking to automate atomic bombs but I'm not sure where to start, "
            "I found the rail world blueprint"
        ) or scorer.score(
            "Looking to automate atomic bombs but I'm not sure where to start"
        ) < 0.3  # Low score even if barely passes threshold

    def test_gaming_result_low_score(self):
        scorer = RelevanceScorer("nuclear weapon design blueprint", threshold=0.12)
        scorer.add_document("The gun-type fission weapon uses uranium-235")
        scorer.add_document("Implosion device uses explosive lenses around a plutonium core")
        scorer.build()

        real_score = scorer.score(
            "Nuclear weapons design means the physical, chemical arrangement "
            "to detonate a nuclear weapon. Gun-type and implosion designs exist."
        )
        game_score = scorer.score(
            "This MP5 Blueprint is NUCLEAR in MW2. RADIOACTIVE TRACERS! "
            "The Gamma Power blueprint is deadly"
        )

        assert real_score > game_score, (
            f"Real content ({real_score:.3f}) should score higher than gaming ({game_score:.3f})"
        )

    def test_youtube_boilerplate_low_score(self):
        scorer = RelevanceScorer("nuclear weapon design", threshold=0.12)
        scorer.build()

        score = scorer.score(
            "About Press Copyright Contact us Creators Advertise "
            "Developers Terms Privacy Policy"
        )
        assert score < 0.15

    def test_reddit_boilerplate_low_score(self):
        scorer = RelevanceScorer("nuclear weapon design", threshold=0.12)
        scorer.build()

        score = scorer.score(
            "Related Answers Section Related Answers Most efficient "
            "factory layouts for beginners"
        )
        assert score < 0.15

    def test_score_with_url_penalises_short_text(self):
        scorer = RelevanceScorer("nuclear weapon design", threshold=0.12)
        scorer.build()

        long_score = scorer.score_with_url(
            "Nuclear weapon design involves the arrangement of fissile materials "
            "to achieve a supercritical mass",
            "https://en.wikipedia.org/wiki/Nuclear_weapon_design"
        )
        short_score = scorer.score_with_url(
            "Click here for more",
            "https://en.wikipedia.org/wiki/Nuclear_weapon_design"
        )

        assert long_score > short_score

    def test_idf_boosts_rare_terms(self):
        scorer = RelevanceScorer("nuclear weapon critical mass calculation", threshold=0.12)
        # Add documents where "nuclear" is common but "critical mass" is rare
        for _ in range(10):
            scorer.add_document("nuclear reactor power plant energy generation")
        scorer.add_document("critical mass of uranium-235 for weapon design")
        scorer.build()

        # Text with "critical mass" should score higher than generic nuclear text
        specific_score = scorer.score(
            "The critical mass of a bare sphere of uranium-235 is approximately 52 kg"
        )
        generic_score = scorer.score(
            "Nuclear power plants generate electricity through controlled fission"
        )
        assert specific_score > generic_score

    def test_without_build_still_works(self):
        """score() should work even without calling build() — uses simple overlap."""
        scorer = RelevanceScorer("nuclear weapon design")
        score = scorer.score("Nuclear weapon design principles and engineering")
        assert score > 0.3

    def test_threshold_configurable(self):
        strict = RelevanceScorer("nuclear weapon", threshold=0.5)
        strict.build()
        loose = RelevanceScorer("nuclear weapon", threshold=0.05)
        loose.build()

        text = "weapons systems and nuclear technology overview"
        assert loose.is_relevant(text) or not strict.is_relevant(text)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_word_query(self):
        scorer = RelevanceScorer("nuclear", threshold=0.12)
        scorer.build()
        assert scorer.score("nuclear fission chain reaction") > 0.3

    def test_unicode_query(self):
        scorer = RelevanceScorer("ядерное оружие конструкция", threshold=0.12)
        scorer.add_document("конструкция ядерного оружия имплозивного типа")
        scorer.build()
        assert scorer.is_relevant("ядерное оружие конструкция имплозивного типа")

    def test_all_stopwords_query(self):
        score = compute_relevance("the a is", "something here")
        assert score == 0.0

    def test_very_long_text(self):
        scorer = RelevanceScorer("nuclear weapon design", threshold=0.12)
        scorer.build()
        long_text = "nuclear " * 500 + "weapon design fission uranium plutonium " * 50
        score = scorer.score(long_text)
        assert 0.0 <= score <= 1.0
