import datasets
from tqdm import tqdm
import json
mathvision_hf = datasets.load_dataset('/mnt/bn/ic-vlm/personal/duyifan/data/MathVision')['testmini']
print(mathvision_hf)
mathvision = []
# prompt = "<image>Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "<image>Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
prompt = "<image>"
for data in tqdm(mathvision_hf):
    data_id = data['id']
    question = data['question']
    answer = data['answer']
    if len(data['options']) != 0:
        text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['options'])])
        instruction = f"{prompt}\nQuestion: {question}\nOptions:\n{text_options}"
    else:
        instruction = f"{prompt}\nQuestion: {question}"
    images = []
    # pil_image = data['image'].convert("RGB")
    # pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/mathvision_images/{data["sample_index"]}_image.jpg')
    assert type(data["image"]) == str
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/MathVision/{data["image"]}')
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
        "images": images,
    }
    for key in data.keys():
        if key == "decoded_image":
            continue
        if key not in new_dict.keys():
            new_dict[key] = data[key]
    mathvision.append(new_dict)
with open("data/mathvision_testmini.json", "w") as f:
    json.dump(mathvision, f, indent=4)