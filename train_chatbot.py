import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)

# 1. Initialize the tokenizer globally so all processes can see it
tokenizer = AutoTokenizer.from_pretrained('gpt2')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2. Updated function to handle ShareGPT format
def tokenize_function(examples):
    text_list = []
    # Loop through each row's conversation list
    for conversation in examples["conversations"]:
        # Combine all the messages in a single conversation into one long string
        full_text = ""
        for message in conversation:
            sender = message.get("from", "user")
            value = message.get("value", "")
            full_text += f"{sender}: {value}\n"
        text_list.append(full_text)
        
    return tokenizer(text_list, padding="max_length", truncation=True, max_length=128)

if __name__ == '__main__':
    # 3. Load your dataset
    dataset = load_dataset('json', data_files={'train': 'C:/Users/ranji/Downloads/project folder/chatgpt4o-writing-prompts-sharegpt.jsonl'})

    # 4. Tokenize on a single process to avoid variable errors
    tokenized_dataset = dataset.map(tokenize_function, batched=True, num_proc=1)

    # 5. Prepare data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False,
    )

    # 6. Initialize the model
    model = AutoModelForCausalLM.from_pretrained('gpt2')

    # 7. Set training settings
    training_args = TrainingArguments(
        output_dir="./chatbot_model",
       
        num_train_epochs=1,
        per_device_train_batch_size=4,
        save_steps=10_000,
        save_total_limit=2,
    )

    # 8. Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        data_collator=data_collator,
    )

    # 9. Start training
    trainer.train()

    # 10. Save the final results
    model.save_pretrained("./final_chatbot_model")
    tokenizer.save_pretrained("./final_chatbot_model")