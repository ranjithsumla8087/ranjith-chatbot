from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./final_chatbot_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

while True:
    text = input("You: ")

    inputs = tokenizer(text, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=100,
        do_sample=True,
        temperature=0.7
    )

    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("Bot:", reply)