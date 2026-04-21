"""Tests for LaTeX delimiter fixer."""

import pytest

from src.finalizer.common import fix_latex_delimiters


class TestFixLatexDelimiters:
    # --- Inline math: ( ... ) → \( ... \) ---

    def test_fix_inline_with_text_command(self):
        assert fix_latex_delimiters(r"( m = 1 \, \text{kg} )") == r"\( m = 1 \, \text{kg} \)"

    def test_fix_inline_with_frac(self):
        assert fix_latex_delimiters(r"( \frac{1}{2} )") == r"\( \frac{1}{2} \)"

    def test_fix_inline_with_times(self):
        assert fix_latex_delimiters(r"( 3 \times 10 )") == r"\( 3 \times 10 \)"

    def test_fix_inline_with_sqrt(self):
        assert fix_latex_delimiters(r"( \sqrt{2} )") == r"\( \sqrt{2} \)"

    def test_fix_inline_with_superscript(self):
        assert fix_latex_delimiters(r"( x^{2} + y^{2} )") == r"\( x^{2} + y^{2} \)"

    def test_fix_inline_with_subscript(self):
        assert fix_latex_delimiters(r"( E_{k} = mv )") == r"\( E_{k} = mv \)"

    # --- Display math: [ ... ] → \[ ... \] ---

    def test_fix_display_with_times(self):
        assert fix_latex_delimiters(r"[ E = 9.00 \times 10^{16} ]") == r"\[ E = 9.00 \times 10^{16} \]"

    def test_fix_display_with_frac(self):
        assert fix_latex_delimiters(r"[ \frac{E}{m} = c^{2} ]") == r"\[ \frac{E}{m} = c^{2} \]"

    def test_fix_display_with_cdot(self):
        assert fix_latex_delimiters(r"[ F = m \cdot a ]") == r"\[ F = m \cdot a \]"

    # --- Already correct — should NOT change ---

    def test_already_escaped_inline(self):
        text = r"\( m = 1 \, \text{kg} \)"
        assert fix_latex_delimiters(text) == text

    def test_already_escaped_display(self):
        text = r"\[ E = mc^{2} \]"
        assert fix_latex_delimiters(text) == text

    # --- Normal text — should NOT change ---

    def test_normal_parentheses(self):
        text = "(see figure 1)"
        assert fix_latex_delimiters(text) == text

    def test_normal_brackets(self):
        text = "[citation needed]"
        assert fix_latex_delimiters(text) == text

    def test_markdown_link(self):
        text = "[Wikipedia](https://en.wikipedia.org)"
        assert fix_latex_delimiters(text) == text

    def test_array_index(self):
        text = "results[0]"
        assert fix_latex_delimiters(text) == text

    def test_plain_text_in_parens(self):
        text = "(this is just a note)"
        assert fix_latex_delimiters(text) == text

    def test_code_brackets(self):
        text = "list[str]"
        assert fix_latex_delimiters(text) == text

    # --- Mixed content ---

    def test_mixed_text_and_latex(self):
        text = r"The energy (in joules) is ( E = mc^{2} ) and mass is 5 kg."
        result = fix_latex_delimiters(text)
        assert r"\( E = mc^{2} \)" in result
        assert "(in joules)" in result  # normal parens unchanged

    def test_multiple_formulas(self):
        text = r"First ( F = ma ) then ( E = \frac{1}{2}mv^{2} ) done."
        result = fix_latex_delimiters(text)
        # Both should be fixed (one has \frac, other has no \command but we don't fix F=ma without indicators)
        assert r"\( E = \frac{1}{2}mv^{2} \)" in result

    def test_multiline_display(self):
        text = "The formula:\n[ E = 9.00 \\times 10^{16} ]\nshows energy."
        result = fix_latex_delimiters(text)
        assert "\\[ E = 9.00 \\times 10^{16} \\]" in result

    # --- Edge cases ---

    def test_empty_string(self):
        assert fix_latex_delimiters("") == ""

    def test_no_parens(self):
        text = "No formulas here."
        assert fix_latex_delimiters(text) == text

    def test_dollar_sign_latex_untouched(self):
        """$...$ style LaTeX should not be affected."""
        text = r"The formula $E = mc^2$ is famous."
        assert fix_latex_delimiters(text) == text

    def test_double_dollar_untouched(self):
        text = r"$$E = mc^2$$"
        assert fix_latex_delimiters(text) == text
