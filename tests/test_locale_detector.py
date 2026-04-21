"""Unit tests for src/tools/locale_detector.py — country & language detection."""

from __future__ import annotations

import pytest

from src.tools.locale_detector import detect_country, detect_language, detect_locale


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

class TestDetectLanguage:
    def test_english_returns_empty(self):
        assert detect_language("How does machine learning work") == ""

    def test_ukrainian_cyrillic(self):
        assert detect_language("Що таке штучний інтелект") == "uk"

    def test_russian_cyrillic(self):
        assert detect_language("Что такое машинное обучение") == "ru"

    def test_german_keywords(self):
        assert detect_language("Wie funktioniert maschinelles Lernen") == "de"

    def test_french_keywords(self):
        assert detect_language("Comment fonctionne l'apprentissage automatique") == "fr"

    def test_spanish_keywords(self):
        assert detect_language("Cómo funciona el aprendizaje automático") == "es"

    def test_japanese_script(self):
        assert detect_language("機械学習とは何ですか") == "ja"

    def test_chinese_script(self):
        assert detect_language("什么是机器学习") == "zh"

    def test_korean_script(self):
        assert detect_language("머신러닝이란 무엇인가") == "ko"

    def test_arabic_script(self):
        assert detect_language("ما هو التعلم الآلي") == "ar"

    def test_mixed_english_no_detect(self):
        assert detect_language("Apple Inc stock price 2024") == ""

    def test_polish_keywords(self):
        assert detect_language("Jak działa sztuczna inteligencja") == "pl"

    def test_turkish_keywords(self):
        assert detect_language("Yapay zeka nedir ve nasıl çalışır") == "tr"


# ---------------------------------------------------------------------------
# Country detection
# ---------------------------------------------------------------------------

class TestDetectCountry:
    def test_no_country_in_generic_query(self):
        assert detect_country("machine learning algorithms") == ""

    def test_ukraine(self):
        assert detect_country("IT companies in Ukraine") == "ua"

    def test_ukraine_cyrillic(self):
        assert detect_country("Компанії в Україна") == "ua"

    def test_usa(self):
        assert detect_country("Silicon Valley startups 2024") == "us"

    def test_germany(self):
        assert detect_country("Universities in Germany for CS") == "de"

    def test_japan(self):
        assert detect_country("Best restaurants in Tokyo") == "jp"

    def test_uk_london(self):
        assert detect_country("Weather in London today") == "gb"

    def test_france(self):
        assert detect_country("History of Paris museums") == "fr"

    def test_city_matching(self):
        assert detect_country("Flights to Istanbul") == "tr"

    def test_kyiv(self):
        assert detect_country("Погода в Києві") == "ua"

    def test_new_york(self):
        assert detect_country("Hotels near New York") == "us"


# ---------------------------------------------------------------------------
# Combined detect_locale
# ---------------------------------------------------------------------------

class TestDetectLocale:
    def test_english_no_country(self):
        gl, hl = detect_locale("How to train a neural network")
        assert gl == ""
        assert hl == ""

    def test_ukrainian_query_about_ukraine(self):
        gl, hl = detect_locale("Новини Києва сьогодні")
        assert gl == "ua"
        assert hl == "uk"

    def test_english_about_japan(self):
        gl, hl = detect_locale("Best sushi restaurants in Tokyo")
        assert gl == "jp"
        assert hl == ""

    def test_german_about_germany(self):
        gl, hl = detect_locale("Wie ist das Wetter in Berlin")
        assert gl == "de"
        assert hl == "de"

    def test_returns_tuple(self):
        result = detect_locale("test query")
        assert isinstance(result, tuple)
        assert len(result) == 2
