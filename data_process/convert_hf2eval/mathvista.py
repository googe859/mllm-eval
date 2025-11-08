import datasets
from tqdm import tqdm
import json
mathvista_hf = datasets.load_dataset('/data_train/mm_intern/duyifan/dataset/MathVista')['testmini']
print(mathvista_hf)
mathvista = []
# prompt = "<image>Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
prompt = "<image>Please first think deeply about the question, and then put the final answer in \boxed{}."
for data in tqdm(mathvista_hf):
    # if data['problem_version'] != "Text Dominant":
    #     continue
    data_id = data['pid']
    question = data['question']
    answer = data['answer']
    instruction = "<image>"+data['query']           # 普通版本
    instruction = f"{prompt}\nQuestion: {question}"     # thought版本
    options = data['choices']
    if options:
        text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(options)])
        instruction = f"{instruction}\nOptions:\n{text_options}"
    images = "/data_train/mm_intern/duyifan/dataset/MathVista/"+data['image']
    pil_image = data['decoded_image'].convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(data['pid'])
        pil_image.save(f"/data_train/mm_intern/duyifan/dataset/MathVista/{data['image']}")
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['pid'])
        pil_image.save(f"/data_train/mm_intern/duyifan/dataset/MathVista/{data['image']}")
    messages = [
        {
            "content": instruction,
            "role": "user"
        },
        {
            "content": answer,
            "role": "assistant"
        }
    ]
    new_dict = {
        "id": data_id,
        "messages": messages,
        "images": [images],
        "question": data['question'],
        "choices": data['choices'],
        "unit": data['unit'],
        "precision": data['precision'],
        "answer": answer,
        "question_type": data['question_type'],
        "answer_type": data['answer_type'],
        "query": data['query'],
        "metadata": data['metadata'],
    }
    mathvista.append(new_dict)
with open("data/MathVista_thought.json", "w") as f:
    json.dump(mathvista, f, indent=4)