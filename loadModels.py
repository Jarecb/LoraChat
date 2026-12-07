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
