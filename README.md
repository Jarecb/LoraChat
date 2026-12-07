# LoraChat

LoraChat is a desktop chat interface for loading a causal language model from
Hugging Face Transformers and generating responses with optional personality
prompts and PEFT/LoRA configuration. The interface is built with Python's
Tkinter.

## Requirements

- Python with Tkinter available (on Windows, use a Python installation that
  includes Tcl/Tk).
- PyTorch.
- `transformers`.
- `peft` for LoRA personalities.
- `bitsandbytes` for optional 4-bit quantization on a supported setup.
- `pytest` to run the unit tests.

Install the Python packages in your environment:

```powershell
python -m pip install torch transformers peft pytest
```

Install `bitsandbytes` separately if you intend to use 4-bit quantization.
Its hardware and platform requirements depend on the PyTorch/CUDA environment.
Tkinter is part of many Python distributions and is not normally installed
with pip.

## Run

From the project directory, start the GUI with:

```powershell
python chatbotGUI.py
```

The first time a model is loaded, Transformers may need to download from
Hugging Face. Choose a model in **Base Model**, choose a personality, then
click **Load Model**. Once loading finishes, enter a message and press Enter or
click **Send**. Model loading and response generation run in background
threads; progress and errors appear in the status bar.

Run the unit tests from the project directory with:

```powershell
python -m pytest -q
```

## GUI options

### Base Model

Select a model identifier to load from Hugging Face. The provided choices are
`gpt2`, `facebook/opt-1.3b`, `EleutherAI/gpt-neo-1.3B`, and
`microsoft/phi-2`. Model memory needs vary; larger models may require a GPU or
quantization. LoRA target layers must be supported by the selected model, so
not every personality configuration is compatible with every listed model.

### Personality

- **none** loads the base model without an adapter or personality context.
- **vlogger**, **computer_nerd**, and **creative_writer** select built-in
  descriptions, context prompts, and LoRA configuration values.
- **custom** shows the Rank, Alpha, and Dropout inputs and builds a LoRA
  configuration targeting `q_proj` and `v_proj`.

The built-in and custom LoRA configurations are created when the model is
loaded. The application does not currently load trained adapter weights, and
the **Fine-tune Personality** menu item is a placeholder rather than a
training implementation. Personality context prompts are prepended to the
input for built-in personalities.

### Custom LoRA Configuration

These controls are shown when **custom** is selected:

- **Rank** (`r`) sets the dimension of the low-rank adapter matrices. A higher
  rank can represent a more expressive adapter, at the cost of more
  parameters and memory. Default: `8`.
- **Alpha** (`lora_alpha`) scales the adapter contribution relative to its
  rank. Default: `16`.
- **Dropout** (`lora_dropout`) randomly drops adapter activations during
  training to help regularize learning. It has no training effect during this
  app's normal chat generation. Default: `0.05`.

### 4-bit Quantization

When enabled, the model is loaded with 4-bit NF4 quantization and double
quantization to reduce memory use. This requires a compatible
`bitsandbytes`/PyTorch setup. It can affect model quality and may not be
available on every platform or device.

### File menu

- **Save Personality** writes a JSON configuration for the selected built-in
  personality.
- **Load Personality** imports a JSON personality configuration. The expected
  fields are `description`, `lora_config`, and `initial_message`; an optional
  `context_prompts` list can provide prompt guidance.
- **Exit** closes the application.

## Project files

- `chatbotGUI.py` contains the GUI and current model/chat implementation.
- `tests/test_chatbot_gui.py` contains headless unit tests that use test
  doubles rather than downloading a model or opening a GUI window.
- `loadModels.py` and `loadPersonality.py` contain separate implementation
  fragments and are not imported by the GUI entry point.
