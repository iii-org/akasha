"""Verify image labels at the vision model boundary."""

import base64

import pytest
from langchain_core.messages import AIMessage

import akasha
from tests.support.fakes import FakeChatModel

pytestmark = [pytest.mark.unit, pytest.mark.contract]


@pytest.fixture
def captured(monkeypatch):
    messages = []

    class CaptureModel(FakeChatModel):
        def invoke(self, input, **kwargs):
            messages.extend(input)
            return AIMessage(content="ok")

    model = CaptureModel(chunks=[])
    monkeypatch.setattr("akasha.utils.atman.handle_model", lambda *a, **k: model)
    return messages


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_vision_pairs_each_filename_with_its_image(captured, tmp_path, provider):
    paths = [tmp_path / "基準.png", tmp_path / "after.png"]
    paths[0].write_bytes(b"first")
    paths[1].write_bytes(b"second")
    qa = akasha.ask(model=f"{provider}:test")
    assert qa.vision("Compare", [str(p) for p in paths]) == "ok"
    blocks = captured[0]["content"]
    prompt = {"type": "text", "text": "Compare"}
    assert blocks.pop(-1 if provider == "anthropic" else 0) == prompt
    assert blocks[::2] == [
        {"type": "text", "text": "Image 1 (基準.png):"},
        {"type": "text", "text": "Image 2 (after.png):"},
    ]
    for block, expected in zip(blocks[1::2], [b"first", b"second"], strict=True):
        if provider == "openai":
            assert base64.b64decode(block["image_url"]["url"].split(",")[1]) == expected
        elif provider == "gemini":
            assert block["data"] == expected
        else:
            assert base64.b64decode(block["source"]["data"]) == expected


def test_vision_url_labels_omit_directories_and_query_strings(captured):
    urls = [
        "https://example.com/private/before%20shot.png?signature=secret#part",
        "https://example.com/?token=secret",
    ]
    akasha.ask(model="openai:test").vision("Compare", urls)
    blocks = captured[0]["content"]
    assert [b["text"] for b in blocks if b["type"] == "text"] == [
        "Compare", "Image 1 (before shot.png):", "Image 2:",
    ]
    assert [b["image_url"]["url"] for b in blocks if b["type"] == "image_url"] == urls


@pytest.mark.parametrize("as_list", [False, True])
def test_single_image_has_no_filename_label(captured, tmp_path, as_list):
    path = tmp_path / "one.png"
    path.write_bytes(b"one")
    qa = akasha.ask(model="openai:test")
    qa.vision("Describe", [str(path)] if as_list else str(path))
    assert [b["type"] for b in captured[0]["content"]] == ["text", "image_url"]
