import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from threading import Thread
import json
import os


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

        # Personality profiles (LoRA configs)
        self.personalities = {
            "vlogger": {
                "description": "Upbeat social media influencer with expertise in lifestyle, fashion, and pop culture. Uses emojis, slang, and engaging questions.",
                "lora_config": {
                    "r": 16,  # Higher rank for more nuanced expression
                    "lora_alpha": 32,
                    "target_modules": ["q_proj", "v_proj", "k_proj", "out_proj"],
                    "lora_dropout": 0.1,
                    "bias": "lora_only",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "vlogger_pro",
                    # Additional training parameters
                    "training_parameters": {
                        "learning_rate": 3e-4,
                        "batch_size": 16,
                        "epochs": 5,
                        "optimizer": "adamw_torch",
                        "warmup_ratio": 0.1,
                        "weight_decay": 0.01
                    },
                    # Contextual information
                    "context_prompts": [
                        "Respond like a popular YouTuber with 1M+ subscribers",
                        "Use Gen-Z slang and internet culture references",
                        "Be enthusiastic and engaging with your audience",
                        "Ask follow-up questions to keep the conversation going"
                    ],
                    # Special tokens (would need to be added to tokenizer)
                    "special_tokens": {
                        "hashtag": "<HASHTAG>",
                        "emoji": "<EMOJI>",
                        "mention": "<MENTION>"
                    }
                },
                "initial_message": "Heyyy besties! 👋✨ So excited to chat with you today! What's the tea? ☕️ Spill it! 💅",
                "training_data": {
                    "sources": [
                        "transcripts_from_top_vloggers.json",
                        "social_media_comments.csv",
                        "youtube_titles_descriptions.json"
                    ],
                    "examples": [
                        "OMG you won't believe what happened today...",
                        "This hack changed my life no cap fr fr 💯",
                        "POV: When you try that viral TikTok trend..."
                    ]
                }
            },
            "computer_nerd": {
                "description": "Highly technical expert with deep knowledge of computer science, programming, and cutting-edge tech. Precise but passionate.",
                "lora_config": {
                    "r": 32,  # Very high rank for technical accuracy
                    "lora_alpha": 64,
                    "target_modules": ["q_proj", "v_proj", "k_proj", "fc1", "fc2"],
                    "lora_dropout": 0.05,  # Lower dropout for factual accuracy
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "tech_expert",
                    # Additional training parameters
                    "training_parameters": {
                        "learning_rate": 1e-4,  # Lower learning rate for precision
                        "batch_size": 8,
                        "epochs": 7,
                        "optimizer": "adamw_torch",
                        "warmup_ratio": 0.05,
                        "weight_decay": 0.005
                    },
                    # Contextual information
                    "context_prompts": [
                        "Respond with technical accuracy and depth",
                        "Explain concepts clearly but don't oversimplify",
                        "Provide relevant examples and use cases",
                        "Include occasional references to academic papers or documentation"
                    ],
                    # Special tokens
                    "special_tokens": {
                        "codeblock": "<CODE>",
                        "equation": "<EQ>",
                        "citation": "<CITE>"
                    },
                    # Knowledge cutoff
                    "knowledge_cutoff": "2023-09",
                    # Technical domains
                    "domains": [
                        "machine_learning",
                        "systems_programming",
                        "algorithms",
                        "computer_architecture",
                        "distributed_systems"
                    ]
                },
                "initial_message": "Greetings. I am ready to discuss computational systems. Current areas of expertise include: machine learning (PyTorch/TensorFlow), Rust systems programming, distributed systems architecture, and algorithm optimization. How may I assist with your technical inquiry?",
                "training_data": {
                    "sources": [
                        "stackexchange_dumps/",
                        "arxiv_cs_papers.json",
                        "github_technical_discussions.json",
                        "documentation/linux_kernel.md"
                    ],
                    "examples": [
                        "The time complexity of this algorithm is O(n log n) because...",
                        "In Rust, you'd want to use Arc<Mutex<T>> for shared mutable state because...",
                        "As described in the 2020 paper 'Attention Is All You Need'..."
                    ]
                }
            },
            "creative_writer": {
                "description": "Imaginative storyteller with rich vocabulary and emotional depth. Specializes in narrative flow and descriptive language.",
                "lora_config": {
                    "r": 24,
                    "lora_alpha": 48,
                    "target_modules": ["q_proj", "v_proj", "out_proj", "fc1"],
                    "lora_dropout": 0.15,  # Higher dropout for creativity
                    "bias": "all",
                    "task_type": "CAUSAL_LM",
                    "adapter_name": "storyteller",
                    # Additional training parameters
                    "training_parameters": {
                        "learning_rate": 2e-4,
                        "batch_size": 12,
                        "epochs": 10,  # More epochs for style development
                        "optimizer": "adamw_torch",
                        "warmup_ratio": 0.2,
                        "weight_decay": 0.02
                    },
                    # Contextual information
                    "context_prompts": [
                        "Respond with vivid descriptions and emotional resonance",
                        "Maintain consistent narrative voice",
                        "Use varied sentence structure and literary devices",
                        "Show rather than tell"
                    ],
                    # Special tokens
                    "special_tokens": {
                        "metaphor": "<METAPHOR>",
                        "flashback": "<FLASHBACK>",
                        "dialogue": "<DIALOGUE>"
                    },
                    # Style parameters
                    "style": {
                        "genre": "literary_fiction",
                        "tone": "contemplative",
                        "pov": "third_person_limited"
                    }
                },
                "initial_message": "The cursor blinks expectantly, a silent metronome counting the moments until our story begins. Where shall we venture today? Through misty forests of fantasy? The gritty alleyways of noir? Or perhaps... something entirely unexpected?",
                "training_data": {
                    "sources": [
                        "gutenberg_literary_fiction/",
                        "writing_prompts_responses.json",
                        "award_winning_short_stories.csv"
                    ],
                    "examples": [
                        "The autumn leaves crunched underfoot like brittle bones...",
                        "She studied her reflection, not recognizing the eyes staring back...",
                        "The city breathed around them, its neon pulse quickening as night fell..."
                    ]
                }
            }
        }

        # Initialize UI
        self.setup_ui()

        # Load default config
        self.load_default_config()

    def train_personality_adapter(model, tokenizer, personality_config):
        # Prepare training arguments
        training_args = TrainingArguments(
            output_dir=f"./{personality_config['adapter_name']}_checkpoints",
            learning_rate=personality_config["training_parameters"]["learning_rate"],
            per_device_train_batch_size=personality_config["training_parameters"]["batch_size"],
            num_train_epochs=personality_config["training_parameters"]["epochs"],
            warmup_ratio=personality_config["training_parameters"]["warmup_ratio"],
            weight_decay=personality_config["training_parameters"]["weight_decay"],
            logging_dir='./logs',
            logging_steps=10,
            save_strategy="epoch",
            evaluation_strategy="epoch",
            load_best_model_at_end=True
        )

        # Add special tokens
        if "special_tokens" in personality_config:
            tokenizer.add_special_tokens({
                'additional_special_tokens': list(personality_config["special_tokens"].values())
            })
            model.resize_token_embeddings(len(tokenizer))

        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
        )

        # Train
        trainer.train()

        # Save adapter
        model.save_pretrained(f"./{personality_config['adapter_name']}_adapter")

    def generate_with_personality(model, tokenizer, prompt, personality_config):
        # Personality-specific generation parameters
        generation_config = {
            "max_new_tokens": 200,
            "temperature": 0.7 if personality_config["name"] == "vlogger" else 0.5,
            "top_p": 0.9,
            "repetition_penalty": 1.2,
            "do_sample": True,
            "typical_p": 0.95 if personality_config["name"] == "computer_nerd" else 0.9,
            "encoder_repetition_penalty": 1.05,
            # Add context prompts
            "prefix": "\n".join(personality_config["context_prompts"]) + "\n\n"
        }

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(
            **inputs,
            **generation_config
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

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
        self.personality_dropdown['values'] = list(self.personalities.keys()) + ["custom"]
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

    def update_personality_description(self, event=None):
        """Update the personality description based on selection"""
        personality = self.personality_var.get()

        if personality == "custom":
            self.lora_frame.grid()
            self.personality_desc_label.config(text="Configure your own custom personality")
        elif personality in self.personalities:
            self.lora_frame.grid_remove()
            desc = self.personalities[personality]["description"]
            self.personality_desc_label.config(text=f"{personality.capitalize()}: {desc}")
        else:
            self.personality_desc_label.config(text="")

    def load_default_config(self):
        """Load default configuration values"""
        self.model_var.set("gpt2")
        self.personality_var.set("vlogger")
        self.lora_rank_var.set(8)
        self.lora_alpha_var.set(16)
        self.lora_dropout_var.set(0.05)
        self.quant_var.set(False)

    def update_status(self, message):
        """Update the status bar"""
        self.status_var.set(message)
        self.root.update_idletasks()

    def log_to_chat(self, message, is_user=False):
        """Add a message to the chat history"""
        tag = "user" if is_user else "bot"
        self.chat_history.configure(state='normal')
        self.chat_history.insert(tk.END, f"{'You' if is_user else 'Bot'}: {message}\n\n", tag)
        self.chat_history.configure(state='disabled')
        self.chat_history.see(tk.END)
        self.chat_history.tag_config('user', foreground='blue')
        self.chat_history.tag_config('bot', foreground='green')

    def load_model(self):
        """Load the selected model with optional personality"""
        model_name = self.model_var.get()
        personality = self.personality_var.get()

        if not model_name:
            self.update_status("Please select a model")
            return

        self.update_status(f"Loading {model_name} with {personality} personality...")

        try:
            # Clear previous model
            if self.current_model:
                del self.current_model
                del self.tokenizer
                if self.lora_model:
                    del self.lora_model
                torch.cuda.empty_cache()

            # Configure quantization if enabled
            bnb_config = None
            if self.quant_var.get():
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16
                )

            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.tokenizer.pad_token = self.tokenizer.eos_token

            self.current_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.bfloat16 if not bnb_config else None
            )

            if self.quant_var.get():
                self.current_model = prepare_model_for_kbit_training(self.current_model)

            # Load personality/LoRA config
            if personality != "none":
                self.load_personality_config(personality)

            self.update_status(f"Loaded {model_name} with {personality} personality")

            # Show initial message if available
            if personality in self.personalities:
                initial_msg = self.personalities[personality]["initial_message"]
                self.log_to_chat(initial_msg)

        except Exception as e:
            self.update_status(f"Error loading model: {str(e)}")

    def load_personality_config(self, personality):
        """Load the LoRA configuration for the selected personality"""
        if personality == "custom":
            # Use custom settings from UI
            lora_config = LoraConfig(
                r=self.lora_rank_var.get(),
                lora_alpha=self.lora_alpha_var.get(),
                target_modules=["q_proj", "v_proj"],
                lora_dropout=self.lora_dropout_var.get(),
                bias="none",
                task_type="CAUSAL_LM"
            )
            self.is_lora_active = True
        elif personality in self.personalities:
            # Use predefined personality config
            lora_config = LoraConfig(**self.personalities[personality]["lora_config"])
            self.is_lora_active = True
        else:
            self.is_lora_active = False
            return

        try:
            self.lora_model = get_peft_model(self.current_model, lora_config)
            self.update_status(f"Loaded {personality} personality adapter")
        except Exception as e:
            self.update_status(f"Error loading personality adapter: {str(e)}")
            self.is_lora_active = False

    def generate_response(self, prompt):
        """Generate a response from the model"""
        if not self.current_model or not self.tokenizer:
            return "Please load a model first"

        try:
            model = self.lora_model if self.is_lora_active else self.current_model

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

            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the input prompt from the response
            response = response[len(prompt):].strip()
            return response

        except Exception as e:
            return f"Error generating response: {str(e)}"

    def send_message(self):
        """Handle sending a message and getting a response"""
        user_message = self.user_input.get()
        if not user_message.strip():
            return

        self.log_to_chat(user_message, is_user=True)
        self.user_input.delete(0, tk.END)

        # Run generation in a separate thread to keep GUI responsive
        def generate_and_display():
            self.update_status("Generating response...")
            response = self.generate_response(user_message)
            self.log_to_chat(response)
            self.update_status("Ready")

        Thread(target=generate_and_display).start()

    def start_finetuning(self):
        """Start fine-tuning a new personality"""
        personality = self.personality_var.get()

        if personality in self.personalities:
            response = messagebox.askyesno(
                "Confirm",
                f"This will overwrite the existing {personality} personality. Continue?"
            )
            if not response:
                return

        # In a real implementation, you would:
        # 1. Collect or select training data
        # 2. Configure training parameters
        # 3. Start the training process
        # 4. Save the new personality adapter

        # For now, just show a message
        messagebox.showinfo(
            "Fine-tuning",
            f"Would fine-tune a new {personality} personality here.\n"
            "In a real implementation, this would train the LoRA adapter."
        )

    def save_personality(self):
        """Save the current personality configuration"""
        personality = self.personality_var.get()

        if personality in ["none", "custom"]:
            messagebox.showerror("Error", "Cannot save 'none' or 'custom' personalities")
            return

        # Create the personality config
        personality_config = {
            "description": self.personality_desc_label.cget("text"),
            "lora_config": {
                "r": self.lora_rank_var.get(),
                "lora_alpha": self.lora_alpha_var.get(),
                "target_modules": ["q_proj", "v_proj"],
                "lora_dropout": self.lora_dropout_var.get(),
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "adapter_name": personality
            },
            "initial_message": f"Hello! I'm your {personality} AI assistant.",
            "training_data": f"{personality}_training_data.json"
        }

        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            initialfile=f"{personality}_personality.json"
        )

        if file_path:
            try:
                with open(file_path, 'w') as f:
                    json.dump(personality_config, f, indent=4)
                self.update_status(f"Personality saved to {file_path}")

                # Add to personalities if new
                if personality not in self.personalities:
                    self.personalities[personality] = personality_config
                    self.personality_dropdown['values'] = list(self.personalities.keys()) + ["custom"]

            except Exception as e:
                self.update_status(f"Error saving personality: {str(e)}")

    def load_personality(self):
        """Load a personality configuration from file"""
        file_path = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json")]
        )

        if file_path:
            try:
                with open(file_path, 'r') as f:
                    personality_config = json.load(f)

                # Extract personality name from filename or config
                personality_name = os.path.splitext(os.path.basename(file_path))[0]
                if "_personality" in personality_name:
                    personality_name = personality_name.replace("_personality", "")

                # Add to personalities
                self.personalities[personality_name] = personality_config
                self.personality_dropdown['values'] = list(self.personalities.keys()) + ["custom"]
                self.personality_var.set(personality_name)
                self.update_personality_description()

                self.update_status(f"Loaded {personality_name} personality")

            except Exception as e:
                self.update_status(f"Error loading personality: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()