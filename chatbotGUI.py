import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import torch
from threading import Thread
import json
import os

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:
    AutoModelForCausalLM = None
    AutoTokenizer = None
    BitsAndBytesConfig = None

try:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
except ImportError:
    LoraConfig = None
    get_peft_model = None
    prepare_model_for_kbit_training = None


class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("LoRA Chatbot with Personality Profiles")
        self.root.geometry("900x700")

        # Model variables
        self.current_model = None
        self.tokenizer = None
        self.lora_model = None
        self.is_lora_active = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_generating = False

        self.personalities = {
            "vlogger": {
                "description": "Upbeat social media influencer with expertise in lifestyle, fashion, and pop culture.",
                "lora_config": {
                    "r": 16,
                    "lora_alpha": 32,
                    "target_modules": ["q_proj", "v_proj", "k_proj", "out_proj"],
                    "lora_dropout": 0.1,
                    "bias": "lora_only",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "vlogger_pro",
                },
                "initial_message": "Heyyy besties! What's the tea?",
                "context_prompts": [
                    "Respond like a popular YouTuber",
                    "Use engaging language and ask follow-up questions",
                ],
            },
            "computer_nerd": {
                "description": "A precise technical expert with deep computer science knowledge.",
                "lora_config": {
                    "r": 32,
                    "lora_alpha": 64,
                    "target_modules": ["q_proj", "v_proj", "k_proj", "fc1", "fc2"],
                    "lora_dropout": 0.05,
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "tech_expert",
                },
                "initial_message": "Greetings. How may I assist with your technical inquiry?",
                "context_prompts": [
                    "Respond with technical accuracy",
                    "Explain concepts clearly and provide relevant examples",
                ],
            },
            "creative_writer": {
                "description": "An imaginative storyteller with rich vocabulary and emotional depth.",
                "lora_config": {
                    "r": 24,
                    "lora_alpha": 48,
                    "target_modules": ["q_proj", "v_proj", "out_proj", "fc1"],
                    "lora_dropout": 0.15,
                    "bias": "all",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "storyteller",
                },
                "initial_message": "The cursor blinks expectantly. Where shall our story begin?",
                "context_prompts": [
                    "Respond with vivid descriptions",
                    "Maintain consistent narrative voice",
                ],
            },
        }

        # Initialize UI
        self.setup_ui()

        # Load default config
        self.load_default_config()

    @staticmethod
    def generate_with_personality(model, tokenizer, prompt, personality_config):
        # Personality-specific generation parameters
        context = "\n".join(personality_config.get("context_prompts", []))
        if context:
            prompt = f"{context}\n\n{prompt}"

        generation_config = {
            "max_new_tokens": 200,
            "temperature": 0.7 if personality_config.get("adapter_name") == "vlogger_pro" else 0.5,
            "top_p": 0.9,
            "repetition_penalty": 1.2,
            "do_sample": True,
            "typical_p": 0.95 if personality_config.get("adapter_name") == "tech_expert" else 0.9,
        }

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        outputs = model.generate(
            **inputs,
            **generation_config
        )
        return tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    def setup_ui(self):
        # Create main frames
        self.config_frame = ttk.LabelFrame(self.root, text="Model Configuration", padding=10)
        self.config_frame.pack(fill=tk.X, padx=5, pady=5)

        self.chat_frame = ttk.LabelFrame(self.root, text="Chat", padding=10)
        self.chat_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Configuration widgets
        ttk.Label(self.config_frame, text="Base Model:").grid(row=0, column=0, sticky=tk.W)
        self.model_var = tk.StringVar()
        self.model_dropdown = ttk.Combobox(self.config_frame, textvariable=self.model_var, width=40)
        self.model_dropdown.grid(row=0, column=1, padx=5, pady=2)
        self.model_dropdown['values'] = [
            "gpt2",
            "facebook/opt-1.3b",
            "EleutherAI/gpt-neo-1.3B",
            "microsoft/phi-2"
        ]
        self.model_dropdown.current(0)

        ttk.Button(self.config_frame, text="Load Model", command=self.load_model).grid(row=0, column=2, padx=5)

        # Personality selection
        ttk.Label(self.config_frame, text="Personality:").grid(row=1, column=0, sticky=tk.W)
        self.personality_var = tk.StringVar()
        self.personality_dropdown = ttk.Combobox(self.config_frame, textvariable=self.personality_var, width=40)
        self.personality_dropdown.grid(row=1, column=1, padx=5, pady=2)
        self.personality_dropdown['values'] = ["none"] + list(self.personalities.keys()) + ["custom"]
        self.personality_dropdown.current(0)
        self.personality_dropdown.bind("<<ComboboxSelected>>", self.update_personality_description)

        self.personality_desc_label = ttk.Label(self.config_frame, text="", wraplength=400)
        self.personality_desc_label.grid(row=2, column=0, columnspan=3, sticky=tk.W, padx=5, pady=2)

        # LoRA configuration (visible when custom is selected)
        self.lora_frame = ttk.LabelFrame(self.config_frame, text="Custom LoRA Configuration", padding=5)
        self.lora_frame.grid(row=3, column=0, columnspan=3, sticky=tk.W, padx=5, pady=5)

        ttk.Label(self.lora_frame, text="Rank:").grid(row=0, column=0, sticky=tk.W)
        self.lora_rank_var = tk.IntVar(value=8)
        ttk.Entry(self.lora_frame, textvariable=self.lora_rank_var, width=10).grid(row=0, column=1, sticky=tk.W, padx=5,
                                                                                   pady=2)

        ttk.Label(self.lora_frame, text="Alpha:").grid(row=0, column=2, sticky=tk.W)
        self.lora_alpha_var = tk.IntVar(value=16)
        ttk.Entry(self.lora_frame, textvariable=self.lora_alpha_var, width=10).grid(row=0, column=3, sticky=tk.W,
                                                                                    padx=5, pady=2)

        ttk.Label(self.lora_frame, text="Dropout:").grid(row=0, column=4, sticky=tk.W)
        self.lora_dropout_var = tk.DoubleVar(value=0.05)
        ttk.Entry(self.lora_frame, textvariable=self.lora_dropout_var, width=10).grid(row=0, column=5, sticky=tk.W,
                                                                                      padx=5, pady=2)

        # Show/hide custom LoRA config based on personality selection
        self.lora_frame.grid_remove()

        # Quantization options
        self.quant_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.config_frame, text="4-bit Quantization", variable=self.quant_var).grid(row=4, column=0,
                                                                                                    columnspan=2,
                                                                                                    sticky=tk.W, pady=2)

        # Chat widgets
        self.chat_history = scrolledtext.ScrolledText(self.chat_frame, wrap=tk.WORD, width=80, height=20)
        self.chat_history.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.input_frame = ttk.Frame(self.chat_frame)
        self.input_frame.pack(fill=tk.X, padx=5, pady=5)

        self.user_input = ttk.Entry(self.input_frame)
        self.user_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.user_input.bind("<Return>", lambda e: self.send_message())

        ttk.Button(self.input_frame, text="Send", command=self.send_message).pack(side=tk.RIGHT, padx=5)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN).pack(fill=tk.X, padx=5, pady=5)

        # Menu
        self.menubar = tk.Menu(self.root)
        self.file_menu = tk.Menu(self.menubar, tearoff=0)
        self.file_menu.add_command(label="Save Personality", command=self.save_personality)
        self.file_menu.add_command(label="Load Personality", command=self.load_personality)
        self.file_menu.add_separator()
        self.file_menu.add_command(label="Exit", command=self.root.quit)
        self.menubar.add_cascade(label="File", menu=self.file_menu)

        self.training_menu = tk.Menu(self.menubar, tearoff=0)
        self.training_menu.add_command(label="Fine-tune Personality", command=self.start_finetuning)
        self.menubar.add_cascade(label="Training", menu=self.training_menu)

        self.root.config(menu=self.menubar)

        # Update personality description
        self.update_personality_description()

    def load_default_config(self):
        """Load default configuration values"""
        self.model_var.set("gpt2")
        self.personality_var.set("vlogger")
        self.lora_rank_var.set(8)
        self.lora_alpha_var.set(16)
        self.lora_dropout_var.set(0.05)
        self.quant_var.set(False)
        self.update_personality_description()

    def update_personality_description(self, event=None):
        """Update the personality description based on selection."""
        personality = self.personality_var.get()

        if personality == "custom":
            self.lora_frame.grid()
            self.personality_desc_label.config(text="Configure your own custom personality")
        elif personality == "none":
            self.lora_frame.grid_remove()
            self.personality_desc_label.config(text="No personality or LoRA adapter")
        elif personality in self.personalities:
            self.lora_frame.grid_remove()
            description = self.personalities[personality]["description"]
            self.personality_desc_label.config(text=f"{personality.capitalize()}: {description}")
        else:
            self.personality_desc_label.config(text="")

    def load_personality_config(self, personality):
        """Load the LoRA configuration for the selected personality."""
        if not get_peft_model or not LoraConfig:
            self.is_lora_active = False
            self.update_status("PEFT is not installed; LoRA personalities are unavailable")
            return

        if personality == "custom":
            lora_config = LoraConfig(
                r=self.lora_rank_var.get(),
                lora_alpha=self.lora_alpha_var.get(),
                target_modules=["q_proj", "v_proj"],
                lora_dropout=self.lora_dropout_var.get(),
                bias="none",
                task_type="CAUSAL_LM",
            )
        elif personality in self.personalities:
            lora_config = LoraConfig(**self.personalities[personality]["lora_config"])
        else:
            self.is_lora_active = False
            self.lora_model = None
            return

        try:
            self.lora_model = get_peft_model(self.current_model, lora_config)
            self.is_lora_active = True
            self.update_status(f"Loaded {personality} personality adapter")
        except Exception as e:
            self.is_lora_active = False
            self.lora_model = None
            self.update_status(f"Error loading personality adapter: {e}")

    def load_model(self):
        """Load the selected model and optional personality."""
        model_name = self.model_var.get()
        personality = self.personality_var.get()

        if not model_name:
            self.update_status("Please select a model")
            return
        if not AutoTokenizer or not AutoModelForCausalLM:
            self.update_status("Transformers is not installed")
            return

        self.update_status(f"Loading {model_name}...")

        def load():
            try:
                if self.current_model is not None:
                    del self.current_model
                    del self.tokenizer
                    if self.lora_model is not None:
                        del self.lora_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                bnb_config = None
                if self.quant_var.get():
                    if not BitsAndBytesConfig:
                        raise RuntimeError("BitsAndBytesConfig is unavailable")
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )

                tokenizer = AutoTokenizer.from_pretrained(model_name)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=torch.bfloat16 if not bnb_config else None,
                )

                if bnb_config and prepare_model_for_kbit_training:
                    model = prepare_model_for_kbit_training(model)

                self.tokenizer = tokenizer
                self.current_model = model
                self.lora_model = None
                self.is_lora_active = False

                if personality != "none":
                    self.load_personality_config(personality)

                initial_message = None
                if personality in self.personalities:
                    initial_message = self.personalities[personality]["initial_message"]

                def finish_load():
                    self.update_status(f"Loaded {model_name} with {personality} personality")
                    if initial_message:
                        self.log_to_chat(initial_message)

                self.root.after(0, finish_load)

            except Exception as e:
                error_message = str(e)
                self.root.after(0, lambda: self.update_status(f"Error loading model: {error_message}"))

        Thread(target=load, daemon=True).start()

    def start_finetuning(self):
        """Show a fine-tuning placeholder until training is implemented."""
        personality = self.personality_var.get()
        if personality in self.personalities:
            response = messagebox.askyesno(
                "Confirm",
                f"This would overwrite the existing {personality} personality. Continue?",
            )
            if not response:
                return

        messagebox.showinfo(
            "Fine-tuning",
            f"Would fine-tune a new {personality} personality here.\n"
            "In a real implementation, this would train the LoRA adapter.",
        )

    def save_personality(self):
        """Save the current personality configuration."""
        personality = self.personality_var.get()
        if personality in ["none", "custom"]:
            messagebox.showerror("Error", "Cannot save 'none' or 'custom' personalities")
            return

        personality_config = {
            "description": self.personality_desc_label.cget("text").split(":", 1)[-1].strip(),
            "lora_config": {
                "r": self.lora_rank_var.get(),
                "lora_alpha": self.lora_alpha_var.get(),
                "target_modules": ["q_proj", "v_proj"],
                "lora_dropout": self.lora_dropout_var.get(),
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "adapter_name": personality,
            },
            "initial_message": f"Hello! I'm your {personality} AI assistant.",
            "training_data": f"{personality}_training_data.json",
        }

        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            initialfile=f"{personality}_personality.json",
        )
        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as file:
                json.dump(personality_config, file, indent=4)
            self.personalities[personality] = personality_config
            self.personality_dropdown["values"] = ["none"] + list(self.personalities.keys()) + ["custom"]
            self.update_status(f"Personality saved to {file_path}")
        except Exception as e:
            self.update_status(f"Error saving personality: {e}")

    def load_personality(self):
        """Load a personality configuration from a JSON file."""
        file_path = filedialog.askopenfilename(filetypes=[("JSON files", "*.json")])
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                personality_config = json.load(file)

            personality_name = os.path.splitext(os.path.basename(file_path))[0]
            if personality_name.endswith("_personality"):
                personality_name = personality_name[:-len("_personality")]
            if not personality_name:
                raise ValueError("Personality name cannot be empty")

            required_fields = {"description", "lora_config", "initial_message"}
            missing_fields = required_fields.difference(personality_config)
            if missing_fields:
                raise ValueError(f"Missing fields: {', '.join(sorted(missing_fields))}")

            self.personalities[personality_name] = personality_config
            self.personality_dropdown["values"] = ["none"] + list(self.personalities.keys()) + ["custom"]
            self.personality_var.set(personality_name)
            self.update_personality_description()
            self.update_status(f"Loaded {personality_name} personality")
        except Exception as e:
            self.update_status(f"Error loading personality: {e}")

    def update_status(self, message):
        """Update the status bar"""
        def update():
            self.status_var.set(message)
            self.root.update_idletasks()

        self.root.after(0, update)

    def log_to_chat(self, message, is_user=False):
        """Add a message to the chat history"""
        tag = "user" if is_user else "bot"
        self.chat_history.configure(state='normal')
        self.chat_history.insert(tk.END, f"{'You' if is_user else 'Bot'}: {message}\n\n", tag)
        self.chat_history.configure(state='disabled')
        self.chat_history.see(tk.END)
        self.chat_history.tag_config('user', foreground='blue')
        self.chat_history.tag_config('bot', foreground='green')

    def generate_response(self, prompt):
        """Generate a response from the model"""
        if not self.current_model or not self.tokenizer:
            return "Please load a model first"

        try:
            model = self.lora_model if self.is_lora_active else self.current_model

            personality = self.personality_var.get()
            if personality in self.personalities:
                context = "\n".join(self.personalities[personality].get("context_prompts", []))
                if context:
                    prompt = f"{context}\n\n{prompt}"

            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
                do_sample=True
            )

            input_length = inputs["input_ids"].shape[-1]
            return self.tokenizer.decode(
                outputs[0][input_length:],
                skip_special_tokens=True,
            ).strip()

        except Exception as e:
            return f"Error generating response: {e}"

    def send_message(self):
        """Handle sending a message and getting a response"""
        user_message = self.user_input.get()
        if not user_message.strip() or self.is_generating:
            return

        self.log_to_chat(user_message, is_user=True)
        self.user_input.delete(0, tk.END)
        self.is_generating = True

        # Run generation in a separate thread to keep GUI responsive
        def generate_and_display():
            self.update_status("Generating response...")
            response = self.generate_response(user_message)
            self.root.after(0, lambda: self.log_to_chat(response))
            self.root.after(0, self.finish_generation)

        Thread(target=generate_and_display, daemon=True).start()

    def finish_generation(self):
        """Re-enable generation after a worker completes."""
        self.is_generating = False
        self.update_status("Ready")


if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()
