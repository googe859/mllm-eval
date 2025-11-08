import datasets
from tqdm import tqdm
import json
mmmu_hf = datasets.load_dataset('/mnt/bn/ic-vlm/personal/duyifan/data/MMMU')['validation']
# import ipdb
# ipdb.set_trace()
mmmu = []
# thought_prompt = "Please first think deeply about the question, and then put the final answer in \boxed{}."
# cot_prompt = "Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
# direct_prompt = "Answer directly with the option letter from the given choices."
for data in tqdm(mmmu_hf):
    data_id = data['id']
    question = data['question']
    options = eval(data['options'])
    answer = data['answer']
    text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(options)])
    instruction = f"Question: {question}\nOptions:\n{text_options}"
    images = []
    parts = instruction.split('<image ')
    new_instruction = parts[0]
    for part in parts[1:]:
        number, rest = part.split('>', 1)  # Extract the number and the rest of the string
        pil_image = data[f"image_{number}"].convert("RGB")
        # 如果宽或高不到28，就pad到28
        width, height = pil_image.size
        if width < 28:
            pil_image = pil_image.resize((28, height))
        if height < 28:
            pil_image = pil_image.resize((width, 28))
        pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/MMMU_images/{data["id"]}_image_{number}.jpg')
        images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/MMMU_images/{data["id"]}_image_{number}.jpg')
        image_tag = f'<image {number}>'
        new_instruction += image_tag + '<image>' + rest  # Add the processed part to the new instruction
    # 确保instruction中image的数量和images的列表长度相等
    if new_instruction.count("<image>") != len(images):
        import ipdb
        ipdb.set_trace()
    if len(images) > 10:
        print(data_id)
    messages = [
        {
            "content": new_instruction,
            "role": "user"
        },
        {
            "content": answer,
            "role": "assistant"
        }
    ]
    new_dict = {
        "id": data_id,
        "question": question,
        "messages": messages,
        "images": images,
        "options": options,
        "answer": answer,
        "img_type": data['img_type'],
        "topic_difficulty": data['topic_difficulty'],
        "question_type": data['question_type'],
        "subfield": data['subfield'],
    }
    mmmu.append(new_dict)
with open("data/MMMU.json", "w") as f:
    json.dump(mmmu, f, indent=4)