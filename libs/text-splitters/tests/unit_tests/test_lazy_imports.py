"""Tests that heavy optional dependencies are not imported eagerly.

Regression test for https://github.com/langchain-ai/langchain/issues/35437.
Importing ``langchain_text_splitters`` used to pull in spacy / nltk /
sentence-transformers (and transitively torch) at module level, adding ~700 MiB
of RSS even when only lightweight splitters were needed.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

import pytest

_HEAVY_MODULES = ("nltk", "spacy", "sentence_transformers")


@pytest.fixture(autouse=True)
def langchain_text_splitters() -> ModuleType:
    """Force-reimport langchain_text_splitters from scratch."""
    to_remove = [
        key
        for key in list(sys.modules)
        if key == "langchain_text_splitters"
        or key.startswith("langchain_text_splitters.")
    ]
    for key in to_remove:
        sys.modules.pop(key, None)
    return importlib.import_module("langchain_text_splitters")


def test_heavy_deps_not_imported_eagerly(
    langchain_text_splitters: ModuleType,
) -> None:
    """Importing package must not eagerly import heavy optional deps."""
    newly_loaded = {m for m in _HEAVY_MODULES if m in sys.modules}
    assert newly_loaded == set(), (
        "Heavy modules were imported eagerly by langchain_text_splitters: "
        f"{newly_loaded}. They should be imported lazily only when needed."
    )


_LAZY_CLASS_TO_HEAVY_MODULE = {
    "NLTKTextSplitter": "nltk",
    "SpacyTextSplitter": "spacy",
    "SentenceTransformersTokenTextSplitter": "sentence_transformers",
}


@pytest.mark.parametrize(
    "class_name",
    list(_LAZY_CLASS_TO_HEAVY_MODULE),
)
def test_lazy_getattr_resolves(
    langchain_text_splitters: ModuleType, class_name: str
) -> None:
    cls = getattr(langchain_text_splitters, class_name)
    assert issubclass(cls, langchain_text_splitters.TextSplitter)
    submod = _LAZY_CLASS_TO_HEAVY_MODULE[class_name]
    # The langchain submodule must have been loaded by the lazy getattr
    assert f"langchain_text_splitters.{submod}" in sys.modules


def test_getattr_raises_for_unknown(langchain_text_splitters: ModuleType) -> None:
    with pytest.raises(AttributeError, match="no_such_thing"):
        _ = langchain_text_splitters.no_such_thing


def test_eager_imports_still_accessible(langchain_text_splitters: ModuleType) -> None:
    assert issubclass(
        langchain_text_splitters.RecursiveCharacterTextSplitter,
        langchain_text_splitters.TextSplitter,
    )
    assert issubclass(
        langchain_text_splitters.CharacterTextSplitter,
        langchain_text_splitters.TextSplitter,
    )


def test_e2e_lightweight_splitter_no_heavy_deps(
    langchain_text_splitters: ModuleType,
) -> None:
    splitter = langchain_text_splitters.RecursiveCharacterTextSplitter(
        chunk_size=100, chunk_overlap=10
    )
    result = splitter.split_text("Hello world. " * 50)
    assert len(result) >= 1

    newly_loaded = {m for m in _HEAVY_MODULES if m in sys.modules}
    assert newly_loaded == set(), (
        f"Using RecursiveCharacterTextSplitter imported heavy modules: {newly_loaded}"
    )
