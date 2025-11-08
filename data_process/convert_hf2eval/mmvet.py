import datasets
from tqdm import tqdm
import json
mmvet_hf = datasets.load_dataset('/data_train/mm_intern/duyifan/dataset/lmms-lab/MMVet')['test']
# import ipdb
# ipdb.set_trace()
print(mmvet_hf)
mmvet = []
# prompt = "<image>Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "<image>Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
prompt = "<image>Please first think deeply about the question, and then put the final answer in \boxed{}."
prompt = "<image>"
for data in tqdm(mmvet_hf):
    data_id = data['question_id']
    question = data['question']
    answer = data['answer']
    instruction = f"{prompt}\nQuestion: {question}"
    # instruction = prompt
    images = []
    pil_image = data['image'].convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(data['question_id'])
        pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvet_images/{data["question_id"]}_image.jpg')
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['question_id'])
        pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvet_images/{data["question_id"]}_image.jpg')
    pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvet_images/{data["question_id"]}_image.jpg')
    images.append(f'/data_train/mm_intern/duyifan/dataset/mmvet_images/{data["question_id"]}_image.jpg')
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
        "image_source": data['image_source'],
        "capability": data['capability'],
    }
    mmvet.append(new_dict)
with open("data/mmvet.json", "w") as f:
    json.dump(mmvet, f, indent=4)