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