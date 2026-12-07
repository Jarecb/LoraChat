import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import chatbotGUI
from chatbotGUI import ChatbotGUI


class FakeVariable:
    def __init__(self, value=None):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeModel:
    device = "cpu"

    def __init__(self, output=None):
        self.output = output if output is not None else torch.tensor([[1, 2, 3]])
        self.generate_args = None

    def generate(self, **kwargs):
        self.generate_args = kwargs
        return self.output


class FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"

    def __init__(self):
        self.prompt = None

    def __call__(self, prompt, **kwargs):
        self.prompt = prompt
        return {"input_ids": torch.tensor([[1, 2]])}

    def decode(self, tokens, skip_special_tokens=True):
        return "  generated answer  "


def make_gui(**attributes):
    gui = ChatbotGUI.__new__(ChatbotGUI)
    for name, value in attributes.items():
        setattr(gui, name, value)
    return gui


def test_generate_with_personality_applies_context_and_decodes_only_new_tokens():
    model = FakeModel()
    tokenizer = FakeTokenizer()
    config = {
        "adapter_name": "vlogger_pro",
        "context_prompts": ["Be upbeat", "Ask a follow-up"],
    }

    response = ChatbotGUI.generate_with_personality(model, tokenizer, "Hello", config)

    assert tokenizer.prompt == "Be upbeat\nAsk a follow-up\n\nHello"
    assert response == "generated answer"
    assert model.generate_args["temperature"] == 0.7
    assert model.generate_args["max_new_tokens"] == 200


def test_generate_with_personality_works_without_context_prompts():
    model = FakeModel()
    tokenizer = FakeTokenizer()

    ChatbotGUI.generate_with_personality(model, tokenizer, "Hello", {})

    assert tokenizer.prompt == "Hello"


def test_generate_response_requires_a_loaded_model():
    gui = make_gui(current_model=None, tokenizer=None)

    assert gui.generate_response("Hello") == "Please load a model first"


def test_generate_response_uses_active_lora_and_personality_context():
    base_model = FakeModel()
    lora_model = FakeModel()
    tokenizer = FakeTokenizer()
    gui = make_gui(
        current_model=base_model,
        lora_model=lora_model,
        is_lora_active=True,
        tokenizer=tokenizer,
        device="cpu",
        personality_var=FakeVariable("vlogger"),
        personalities={"vlogger": {"context_prompts": ["Be upbeat"]}},
    )

    response = gui.generate_response("Hello")

    assert response == "generated answer"
    assert tokenizer.prompt == "Be upbeat\n\nHello"
    assert lora_model.generate_args is not None
    assert base_model.generate_args is None


def test_generate_response_returns_generation_errors():
    class BrokenTokenizer:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("tokenization failed")

    gui = make_gui(
        current_model=FakeModel(),
        is_lora_active=False,
        lora_model=None,
        tokenizer=BrokenTokenizer(),
        device="cpu",
        personality_var=FakeVariable("none"),
        personalities={},
    )

    assert gui.generate_response("Hello") == "Error generating response: tokenization failed"


@pytest.mark.parametrize(
    ("personality", "expected_text", "frame_method"),
    [
        ("custom", "Configure your own custom personality", "grid"),
        ("none", "No personality or LoRA adapter", "grid_remove"),
        ("writer", "Writer: Descriptive", "grid_remove"),
    ],
)
def test_update_personality_description(personality, expected_text, frame_method):
    frame = SimpleNamespace(grid=lambda: None, grid_remove=lambda: None)
    calls = []
    setattr(frame, "grid", lambda: calls.append("grid"))
    setattr(frame, "grid_remove", lambda: calls.append("grid_remove"))
    label = SimpleNamespace(config=lambda **kwargs: calls.append(kwargs["text"]))
    gui = make_gui(
        personality_var=FakeVariable(personality),
        personalities={"writer": {"description": "Descriptive"}},
        lora_frame=frame,
        personality_desc_label=label,
    )

    gui.update_personality_description()

    assert expected_text in calls
    assert frame_method in calls


def test_update_status_schedules_tk_update_on_ui_loop():
    scheduled = []
    status = FakeVariable()
    root = SimpleNamespace(after=lambda delay, callback: scheduled.append((delay, callback)))
    root.update_idletasks = lambda: scheduled.append("updated")
    gui = make_gui(root=root, status_var=status)

    gui.update_status("Ready")

    assert status.get() is None
    delay, callback = scheduled[0]
    assert delay == 0
    callback()
    assert status.get() == "Ready"
    assert scheduled[-1] == "updated"


def test_load_personality_config_reports_missing_peft():
    gui = make_gui(
        is_lora_active=True,
        update_status=lambda message: setattr(gui, "status", message),
    )

    with patch.object(chatbotGUI, "get_peft_model", None), patch.object(chatbotGUI, "LoraConfig", None):
        gui.load_personality_config("custom")

    assert gui.is_lora_active is False
    assert gui.status == "PEFT is not installed; LoRA personalities are unavailable"


def test_load_personality_reads_and_registers_valid_json(tmp_path):
    config = {
        "description": "Friendly",
        "lora_config": {"r": 4},
        "initial_message": "Hello",
    }
    personality_file = tmp_path / "friendly_personality.json"
    personality_file.write_text(json.dumps(config), encoding="utf-8")
    gui = make_gui(
        personalities={},
        personality_dropdown={},
        personality_var=FakeVariable(),
        update_personality_description=lambda: None,
        update_status=lambda message: setattr(gui, "status", message),
    )

    with patch.object(chatbotGUI.filedialog, "askopenfilename", return_value=str(personality_file)):
        gui.load_personality()

    assert gui.personalities["friendly"] == config
    assert gui.personality_var.get() == "friendly"
    assert gui.status == "Loaded friendly personality"
    assert "friendly" in gui.personality_dropdown["values"]


def test_load_personality_reports_invalid_config(tmp_path):
    personality_file = tmp_path / "invalid.json"
    personality_file.write_text("{}", encoding="utf-8")
    gui = make_gui(
        personalities={},
        personality_dropdown={},
        personality_var=FakeVariable(),
        update_personality_description=lambda: None,
        update_status=lambda message: setattr(gui, "status", message),
    )

    with patch.object(chatbotGUI.filedialog, "askopenfilename", return_value=str(personality_file)):
        gui.load_personality()

    assert gui.personalities == {}
    assert gui.status.startswith("Error loading personality: Missing fields:")
