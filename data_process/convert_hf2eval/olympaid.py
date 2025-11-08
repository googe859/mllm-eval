import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import datasets
from tqdm import tqdm
import json

oly1 = datasets.load_dataset('Hothan/OlympiadBench', "OE_MM_maths_en_COMP")['train']
oly2 = datasets.load_dataset('Hothan/OlympiadBench', "OE_MM_maths_zh_CEE")['train']
oly3 = datasets.load_dataset('Hothan/OlympiadBench', "OE_MM_maths_zh_COMP")['train']
oly4 = datasets.load_dataset('Hothan/OlympiadBench', "OE_MM_physics_en_COMP")['train']
oly5 = datasets.load_dataset('Hothan/OlympiadBench', "OE_MM_physics_zh_CEE")['train']
oly6 = datasets.load_dataset('Hothan/OlympiadBench', "TP_MM_maths_en_COMP")['train']
oly7 = datasets.load_dataset('Hothan/OlympiadBench', "TP_MM_maths_zh_CEE")['train']
oly8 = datasets.load_dataset('Hothan/OlympiadBench', "TP_MM_maths_zh_COMP")['train']
oly9 = datasets.load_dataset('Hothan/OlympiadBench', "TP_MM_physics_en_COMP")['train']
datasets_list = [
    oly1, oly2, oly3, oly4, oly5, oly6, oly7, oly8, oly9
]
olympiadbench_hf = datasets.concatenate_datasets(datasets_list)
print(olympiadbench_hf)
olympiadbench = []
olympiadbench = []
prompt = ""
prompt = "Please first think deeply about the question, and then put the final answer in \boxed{}.\n"

for data in tqdm(olympiadbench_hf):
    data_id = data['id']
    question = data['question']
    answer = data['final_answer']
    # if data['context']:
    #     question = data['context'] + '\n' + question
    instruction = f"{prompt}{question}"
    # instruction = f"{prompt}\nQuestion: {question}"
    images = []
    # pil_image = data['image'].convert("RGB")
    # pil_image.save(f'/data_train/mm_intern/duyifan/dataset/olympiadbench_images/{data["sample_index"]}_image.jpg')
    parts = instruction.split('<image_')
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
        # pil_image.save(f'/data_train/mm_intern/duyifan/dataset/olympiadbench_images/{data["id"]}_image_{number}.jpg')
        images.append(f'/data_train/mm_intern/duyifan/dataset/olympiadbench_images/{data["id"]}_image_{number}.jpg')
        image_tag = f'<image_{number}>'
        new_instruction += image_tag + '<image>' + rest  # Add the processed part to the new instruction
        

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
    new_dict = data.copy()
    new_dict['messages'] = messages
    if len(images) > 0:
        new_dict['images'] = images
    
    for number in range(1, 6):
        del new_dict[f'image_{number}']
    
    # new_dict = {
    #     "id": data_id,
    #     "messages": messages,
    #     "images": images,
    #     "problem_version": data['problem_version'],
    #     "question": data['question'],
    #     "question_type": data['question_type'],
    #     "metadata": data['metadata'],
    # }
    olympiadbench.append(new_dict)

json.dump(olympiadbench, open('olympiadbench_slow_thinking.json', 'w'), indent=4)
import random
idx = random.randint(0, 4000)
import pprint as pp
pp.pprint(olympiadbench_hf[idx])
import random
idx = random.randint(0, 4000)
olympiadbench[idx]