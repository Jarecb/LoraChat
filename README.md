# LoraChat
Chatbot using Lora

# Tech Stack
* Python

## Libraries
> pip install torch transformers peft bitsandbytes tkinter

# Features:

* GUI interface using Tkinter
* Support for multiple LLMs (Hugging Face transformers)
* LoRA fine-tuning capability
* Configurable model parameters
* Chat history display

# Key Components
* GUI Interface: Built with Tkinter for model configuration and chat interaction
* Model Loading: Supports multiple Hugging Face transformer models
* LoRA Integration: Uses PEFT (Parameter-Efficient Fine-Tuning) library for LoRA
* Quantization: Optional 4-bit quantization for memory efficiency
* Configuration: Save and load model configurations
* Chat Interface: Interactive chat with message history

# How to Use
Select a model from the dropdown \
Click "Load Model" to initialize it \
Configure LoRA parameters if desired and enable it \
Type messages in the input field and press Enter/Send \
Use the File menu to save/load configurations

# Key Enhancements:
Pre-defined Personalities:
* Vlogger: Upbeat, enthusiastic personality with social media lingo
* Computer Nerd: Technical, precise personality that loves explaining tech concepts

# Personality System:
* Each personality has its own LoRA configuration
* Unique initial messages for each personality
* Descriptions to help users understand each personality

# Improved UI:
* Personality selection dropdown
* Description display for each personality
* Dynamic showing/hiding of custom LoRA config
* Save/load personality configurations
* 
# How to Use the Personality System:
* Select a base model (e.g., GPT-2)
* Choose a personality from the dropdown:
* "vlogger" for a social media personality
* "computer_nerd" for a technical personality
* "custom" to configure your own LoRA settings
* Click "Load Model" to initialize with the selected personality
* Chat with the bot and observe the different personalities

# Saving/Loading Personalities:
* Use the File menu to save custom personalities
* Load previously saved personalities
* The system maintains a library of available personalities
Key Enhancements for Depth and Context:
Higher Rank Configurations:

Increased LoRA ranks (16-32) for more nuanced adaptation

Larger alpha values for stronger personality expression

Extended Target Modules:

Targeting more layers (including feed-forward networks)

Personality-specific module selections

Contextual Training Parameters:

Custom learning rates and batch sizes per personality

Domain-specific training durations

Specialized optimizer configurations

Rich Context Prompts:

Detailed behavioral guidelines

Style and tone specifications

Domain knowledge boundaries

Special Tokens:

Personality-specific special tokens

Markers for different content types

Formatting indicators

Training Data Specifications:

Curated data sources for each personality

Example outputs demonstrating desired style

Domain knowledge cutoffs